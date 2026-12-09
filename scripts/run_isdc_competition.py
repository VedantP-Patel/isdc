#!/usr/bin/env python3
"""
ISDC 2027 Competition Mode Runner (Manual Pilot + Advisory Assistant).
Integrates:
- Dual cameras (Cam 0: USB Nadir detection + Cam 1: optional Caddx VRX capture)
- Strictly read-only ArduCopter Pixhawk 6C Mini MAVLink telemetry
- Strictly read-only ESP LoRa atmospheric & kill-switch status bridge
- Pilot Advisory HUD (constant surface elevation <= 25ft, 30cm drop reticle, chips)
- Science/Tech frame bookmarks & 15-min post-mission Mars presentation exporter
"""

import argparse
import os
import sys
import time
import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdc_core.hardware import (
    DualCameraCapture,
    ESPSensorBridge,
    MAVLinkTelemetryReader,
    MockTelemetryProvider,
)
from isdc_core.perception.baselines.anomaly import AnomalyCueDetector
from isdc_core.perception.runtime.interfaces import FrameMetadata
from isdc_core.perception.runtime.tiler import ImageTiler
from isdc_competition.hud_streamer import LocalHUDStreamer
from isdc_competition.mission_exporter import run_post_flight_highres_rescan
from isdc_competition.pipeline import AdvisoryPerceptionPipeline


def load_yaml(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ISDC 2027 Competition Mode (Manual + Advisory HUD).")
    parser.add_argument("--hw-config", default="configs/hardware.yaml")
    parser.add_argument("--comp-config", default="configs/competition_advisory.yaml")
    parser.add_argument("--mock-telemetry", action="store_true", help="Use offline mock telemetry for bench testing")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window (for RPi onboard)")
    parser.add_argument("--layout", default=None, choices=["pip", "split", "nadir_only", "fpv_only"])
    parser.add_argument("--mission-profile", default="science", choices=["science", "tech"])
    parser.add_argument("--stream-hud", action="store_true", help="Broadcast off-grid MJPEG + /telemetry.json over LAN")
    parser.add_argument("--stream-port", type=int, default=None)
    parser.add_argument("--post-flight-rescan", action="store_true", help="Run tiled high-res re-scan on saved bookmarks at exit")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional auto-stop seconds (0 = run until quit)")
    parser.add_argument("--output-dir", default="results/isdc_competition_run")
    args = parser.parse_args()

    hw_cfg = load_yaml(args.hw_config)
    comp_cfg = load_yaml(args.comp_config)
    hud_cfg = comp_cfg.get("hud", {})
    stream_cfg = comp_cfg.get("hud_stream", {})
    prof_cfg = comp_cfg.get("mission_profiles", {}).get(args.mission_profile, {})
    layout = args.layout or hud_cfg.get("layout", "pip")
    show_reticle = bool(prof_cfg.get("default_reticle", hud_cfg.get("show_drop_reticle", True)))

    os.makedirs(args.output_dir, exist_ok=True)
    cam_mgr = DualCameraCapture.from_hardware_dict(hw_cfg)

    if args.mock_telemetry:
        cells = hw_cfg.get("power", {}).get("battery_cells", "auto")
        telem_mgr = MockTelemetryProvider(initial_alt_ft=15.0, battery_cells=cells)
    else:
        px_cfg = hw_cfg.get("pixhawk_mavlink", {})
        telem_mgr = MAVLinkTelemetryReader(
            connection_string=px_cfg.get("connection_string", "auto"),
            baud=int(px_cfg.get("baud", 921600)),
            agl_source=px_cfg.get("agl_source", "auto"),
            stale_timeout_ms=float(px_cfg.get("stale_timeout_ms", 1500.0)),
        )

    esp_cfg = hw_cfg.get("esp_lora", {})
    esp_mgr = ESPSensorBridge(
        transport=esp_cfg.get("transport", "auto"),
        port=esp_cfg.get("port", "auto"),
        baud=int(esp_cfg.get("baud", 115200)),
        udp_port=int(esp_cfg.get("udp_port", 14560)),
        stale_timeout_ms=float(esp_cfg.get("stale_timeout_ms", 2000.0)),
        lora_band=esp_cfg.get("lora_band", "IN865_OR_433_TBD"),
    )

    detector = AnomalyCueDetector(min_area=40, min_contrast_delta=18.0)
    pipeline = AdvisoryPerceptionPipeline(
        detector=detector,
        altitude_ceiling_ft=float(hud_cfg.get("altitude_ceiling_ft", 25.0)),
        min_blur_score=15.0,
        enable_clahe=True,
        evidence_dir=args.output_dir,
    )

    print("[*] Starting Dual-Camera, Read-Only MAVLink, and ESP LoRa listeners...")
    cam_mgr.start()
    telem_mgr.start()
    if esp_cfg.get("enabled", True):
        esp_mgr.start()

    streamer = None
    if args.stream_hud or stream_cfg.get("enabled", False):
        port = args.stream_port or int(stream_cfg.get("port", 8080))
        streamer = LocalHUDStreamer(
            host=stream_cfg.get("host", "0.0.0.0"),
            port=port,
            jpeg_quality=int(stream_cfg.get("jpeg_quality", 75)),
        )
        bound_port = streamer.start()
        print(f"[*] Off-grid HUD streamer active at http://localhost:{bound_port}/")

    if not args.headless:
        cv2.namedWindow("ISDC 2027 - Pilot Advisory HUD", cv2.WINDOW_AUTOSIZE)
        print("Hotkeys: [1/2/3]=Science Zone | [b/a]=Solar Before/After | [d]=Reticle | [w/s]=Mock Alt | [q]=Quit")

    nadir_cfg = hw_cfg.get("cameras", {}).get("nadir", {})
    frame_id = 0
    start_ts = time.monotonic()

    try:
        while True:
            if args.duration > 0 and (time.monotonic() - start_ts) >= args.duration:
                break

            p_pkt, s_pkt = cam_mgr.read_latest()
            telem = telem_mgr.get_snapshot()
            esp = esp_mgr.get_snapshot()

            # Fallback black frame during bench tests if no physical camera attached yet
            raw_nadir = p_pkt.frame if p_pkt.frame is not None else np.zeros((480, 640, 3), dtype=np.uint8)
            raw_fpv = s_pkt.frame if (s_pkt is not None and s_pkt.frame is not None) else None
            frame_id += 1

            meta = FrameMetadata(
                frame_id=frame_id,
                timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                agl_altitude_ft=telem.agl_altitude_ft,
                pitch_deg=float(nadir_cfg.get("pitch_deg", -90.0)),
                roll_deg=telem.roll_deg,
                yaw_deg=telem.yaw_deg,
                gps_lat=telem.gps_lat,
                gps_lon=telem.gps_lon,
                source_type="camera_live" if p_pkt.frame is not None else "no_camera_fallback",
                camera_id=p_pkt.cam_id,
                camera_role=p_pkt.role,
                fov_h_deg=float(nadir_cfg.get("fov_h_deg", 66.0)),
                fov_v_deg=float(nadir_cfg.get("fov_v_deg", 41.0)),
                battery_voltage_v=telem.battery_voltage_v,
                battery_cells=telem.battery_cells,
                battery_remaining_pct=telem.battery_remaining_pct,
                telemetry_source=telem.telemetry_source,
                esp_sensors=esp.to_metadata_dict(),
            )

            hud_frame, candidates, _ = pipeline.process_dual_frames(
                primary_frame=raw_nadir,
                primary_meta=meta,
                secondary_frame=raw_fpv,
                hud_layout=layout,
                show_drop_reticle=show_reticle,
            )

            if streamer is not None:
                streamer.update(hud_frame, {
                    "frame_id": frame_id,
                    "agl_altitude_ft": telem.agl_altitude_ft,
                    "battery_voltage_v": telem.battery_voltage_v,
                    "candidates_count": len(candidates),
                    "esp_sensors": meta.esp_sensors,
                })

            if not args.headless:
                cv2.imshow("ISDC 2027 - Pilot Advisory HUD", hud_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                elif key == ord("w") and isinstance(telem_mgr, MockTelemetryProvider):
                    telem_mgr.adjust_altitude(1.0)
                elif key == ord("s") and isinstance(telem_mgr, MockTelemetryProvider):
                    telem_mgr.adjust_altitude(-1.0)
                elif key == ord("d"):
                    show_reticle = not show_reticle
                elif key in (ord("1"), ord("2"), ord("3")):
                    pipeline.bookmark_event(f"science_zone_{chr(key)}", raw_nadir, meta)
                    print(f"[BOOKMARK] Saved Science Zone {chr(key)}")
                elif key == ord("b"):
                    pipeline.bookmark_event("solar_before_clean", raw_nadir, meta)
                    print("[BOOKMARK] Saved solar_before_clean")
                elif key == ord("a"):
                    pipeline.bookmark_event("solar_after_clean", raw_nadir, meta)
                    print("[BOOKMARK] Saved solar_after_clean")
                elif key == ord("c") and candidates:
                    candidates[0].anomaly_cues["operator_status"] = "PILOT_CONFIRMED"
                elif key == ord("r") and candidates:
                    candidates[0].anomaly_cues["operator_status"] = "PILOT_REJECTED"
            else:
                time.sleep(0.05)

    finally:
        if streamer is not None:
            streamer.stop()
        cam_mgr.stop()
        telem_mgr.stop()
        esp_mgr.stop()
        if not args.headless:
            cv2.destroyAllWindows()
        rescan = None
        if args.post_flight_rescan and pipeline.bookmarks:
            rescan = run_post_flight_highres_rescan(pipeline.bookmarks, detector, ImageTiler())
        pipeline.export_post_flight_report(os.path.join(args.output_dir, "post_flight_evidence.json"))
        paths = pipeline.export_isdc_presentation_summary(
            args.output_dir, mission_name=f"ISDC_2027_{args.mission_profile}"
        )
        print(f"[OK] 15-min presentation pack saved: {paths['md_path']}")
        if rescan:
            print(f"[OK] Post-flight tiled rescan processed {len(rescan)} bookmark(s).")


if __name__ == "__main__":
    main()
