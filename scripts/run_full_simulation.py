#!/usr/bin/env python3
"""
Unified End-to-End Simulation & Stress Harness for ISDC 2027.
Tests and measures:
1. Steady-state RAM growth & p50/p95 latency over 400 continuous frames (after warmup)
2. ISDC Competition Science Mission (3 zones @ 10/15/20 ft, ESP sensors, Mars comparison, tiled rescan)
3. ISDC Competition Technology Mission (Before/After solar dust diffing + 50m vicinity map PNG)
4. Personal Autonomous Mode (Science + Tech dry-runs, RC-override yield, 6S low-battery RTL)
Outputs results/full_simulation_report.md and results/full_simulation_report.json.
"""

import json
import os
import sys
import time
import cv2
import numpy as np
import psutil

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdc_autonomous.arducopter_commander import (
    ArduCopterCommander,
    AutonomySafetyAbort,
    AutonomySafetyConfig,
)
from isdc_autonomous.science_mission import ScienceMissionRunner
from isdc_autonomous.tech_mission import TechMissionRunner
from isdc_competition.mission_exporter import run_post_flight_highres_rescan
from isdc_competition.pipeline import AdvisoryPerceptionPipeline
from isdc_core.hardware import ESPSensorBridge, MockTelemetryProvider, TelemetrySnapshot
from isdc_core.perception.baselines.anomaly import AnomalyCueDetector
from isdc_core.perception.runtime.interfaces import Candidate, FrameMetadata
from isdc_core.perception.runtime.tiler import ImageTiler


def _make_mars_scene(seed: int = 1, include_cone: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((480, 640, 3), 42, dtype=np.uint8)
    img[:, :, 2] = 138
    noise = rng.integers(-14, 15, (480, 640, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if include_cone:
        cv2.circle(img, (320, 240), 18, (15, 115, 245), -1)
    return img


def _make_solar_panel(dust_level: float = 0.7) -> np.ndarray:
    panel = np.full((360, 480, 3), (65, 42, 30), dtype=np.uint8)  # Dark blue-grey solar cell tone
    for gx in range(40, 480, 60):
        cv2.line(panel, (gx, 0), (gx, 360), (140, 140, 140), 1)
    for gy in range(40, 360, 60):
        cv2.line(panel, (0, gy), (480, gy), (140, 140, 140), 1)
    if dust_level > 0:
        w_dust = int(480 * min(1.0, dust_level))
        cv2.rectangle(panel, (0, 0), (w_dust, 360), (40, 75, 170), -1)  # Reddish Mars dust layer
    return panel


def run_memory_and_latency_stress(out_dir: str) -> dict:
    detector = AnomalyCueDetector(min_area=16)
    pipe = AdvisoryPerceptionPipeline(detector=detector, evidence_dir=os.path.join(out_dir, "stress"))
    scene = _make_mars_scene(seed=7)
    proc = psutil.Process()

    latencies = []
    mem_after_warmup = None
    for i in range(400):
        meta = FrameMetadata(
            frame_id=i + 1,
            timestamp_utc=f"2026-12-09T12:00:{i%60:02d}Z",
            agl_altitude_ft=15.0,
            gps_lat=12.8901,
            gps_lon=77.5623,
        )
        t0 = time.perf_counter()
        pipe.process_frame(scene, meta)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if i == 49:
            mem_after_warmup = proc.memory_info().rss / (1024 * 1024)

    mem_end = proc.memory_info().rss / (1024 * 1024)
    steady_growth_mb = round(mem_end - (mem_after_warmup or mem_end), 3)
    lats_sorted = sorted(latencies)
    return {
        "frames": 400,
        "steady_state_ram_growth_mb": steady_growth_mb,
        "ring_buffer_len": len(pipe.flight_log),
        "ndjson_exists": os.path.exists(os.path.join(out_dir, "stress", "flight_log.ndjson")),
        "p50_ms": round(lats_sorted[int(len(lats_sorted) * 0.50)], 2),
        "p95_ms": round(lats_sorted[int(len(lats_sorted) * 0.95)], 2),
    }


def run_competition_science_sim(out_dir: str) -> dict:
    sci_dir = os.path.join(out_dir, "science_sim")
    detector = AnomalyCueDetector(min_area=12)
    pipe = AdvisoryPerceptionPipeline(detector=detector, evidence_dir=sci_dir)
    esp = ESPSensorBridge()
    telem = MockTelemetryProvider(initial_alt_ft=10.0, battery_voltage_v=15.2)

    for z_idx, alt_ft in enumerate((10.0, 15.0, 20.0), start=1):
        telem.alt_ft = alt_ft
        esp.inject_json_line(
            f'{{"temp_c": {29.0 + z_idx * 0.3}, "humidity_pct": {42.0 - z_idx}, '
            f'"pressure_hpa": {912.0 - z_idx * 0.1}, "kill_switch_state": "ARMED_OK"}}'
        )
        snap = telem.get_snapshot()
        scene = _make_mars_scene(seed=10 + z_idx)
        meta = FrameMetadata(
            frame_id=z_idx,
            timestamp_utc=f"2026-12-09T12:01:0{z_idx}Z",
            agl_altitude_ft=snap.agl_altitude_ft,
            gps_lat=12.8901 + z_idx * 0.0001,
            gps_lon=77.5623 + z_idx * 0.0001,
            battery_voltage_v=snap.battery_voltage_v,
            battery_cells=snap.battery_cells,
            esp_sensors=esp.get_snapshot().to_metadata_dict(),
        )
        pipe.process_dual_frames(scene, meta, secondary_frame=scene, hud_layout="pip", show_drop_reticle=True)
        pipe.bookmark_event(f"science_zone_{z_idx}", scene, meta)

    rescan = run_post_flight_highres_rescan(pipe.bookmarks, detector, ImageTiler())
    exports = pipe.export_isdc_presentation_summary(sci_dir, mission_name="SIM_Science", rescan_results=rescan)
    return {
        "zones_bookmarked": len(pipe.bookmarks),
        "rescan_bookmarks": len(rescan),
        "md_report": exports["md_path"],
        "json_report": exports["json_path"],
    }


def run_competition_tech_sim(out_dir: str) -> dict:
    tech_dir = os.path.join(out_dir, "tech_sim")
    detector = AnomalyCueDetector(min_area=16)
    pipe = AdvisoryPerceptionPipeline(detector=detector, evidence_dir=tech_dir)

    before_panel = _make_solar_panel(dust_level=0.80)
    after_panel = _make_solar_panel(dust_level=0.10)
    meta_b = FrameMetadata(frame_id=1, timestamp_utc="2026-12-09T12:05:00Z", agl_altitude_ft=6.0, gps_lat=12.8901, gps_lon=77.5623)
    pipe.bookmark_event("solar_before_clean", before_panel, meta_b)

    for idx in range(1, 5):
        scene = _make_mars_scene(seed=50 + idx)
        meta_s = FrameMetadata(
            frame_id=idx + 1,
            timestamp_utc=f"2026-12-09T12:06:0{idx}Z",
            agl_altitude_ft=15.0,
            yaw_deg=idx * 45.0,
            gps_lat=12.8901 + idx * 0.00015,
            gps_lon=77.5623 + (idx % 2) * 0.00015,
        )
        _, cands, _ = pipe.process_frame(scene, meta_s)
        if cands:
            cands[0].anomaly_cues["operator_status"] = "PILOT_CONFIRMED"

    meta_a = FrameMetadata(frame_id=10, timestamp_utc="2026-12-09T12:08:00Z", agl_altitude_ft=6.0, gps_lat=12.8901, gps_lon=77.5623)
    pipe.bookmark_event("solar_after_clean", after_panel, meta_a)
    exports = pipe.export_isdc_presentation_summary(tech_dir, mission_name="SIM_Tech")
    return {
        "solar_diff_exists": bool(exports["solar_diff_path"] and os.path.exists(exports["solar_diff_path"])),
        "vicinity_map_exists": bool(exports["vicinity_map_path"] and os.path.exists(exports["vicinity_map_path"])),
        "md_report": exports["md_path"],
    }


def run_autonomy_and_fault_drills() -> dict:
    telem = MockTelemetryProvider(initial_alt_ft=15.0, battery_voltage_v=15.2)
    esp = ESPSensorBridge()
    esp.inject_json_line('{"temp_c": 29.5, "humidity_pct": 43.0, "pressure_hpa": 912.0, "kill_switch_state": "ARMED_OK"}')
    cand = Candidate(box_xyxy=(350, 210, 390, 250), confidence=0.9, stage="identify")

    sci_res = ScienceMissionRunner(
        ArduCopterCommander(AutonomySafetyConfig(dry_run=True, max_altitude_ft=22.0)),
        {"takeoff_alt_ft": 15.0, "zone_waypoints_local_m": [[10, 0, 10], [20, 10, 15], [10, 20, 20]], "min_samples_per_zone": 2},
    ).run(telem.get_snapshot, esp.get_snapshot, lambda: [cand])

    tech_res = TechMissionRunner(
        ArduCopterCommander(AutonomySafetyConfig(dry_run=True, max_altitude_ft=22.0)),
        {"survey_radius_m": 50.0, "survey_grid_spacing_m": 15.0},
    ).run(telem.get_snapshot, lambda: [cand])

    # RC Override yield drill
    rc_yielded = False
    cmd_rc = ArduCopterCommander(AutonomySafetyConfig(dry_run=True, yield_on_rc_mode_change=True))
    cmd_rc.set_guided_mode()
    try:
        cmd_rc.check_safety_gates(TelemetrySnapshot(connected=True, telemetry_source="mavlink_live", flight_mode="LOITER", battery_voltage_v=15.3))
    except AutonomySafetyAbort:
        rc_yielded = True

    # 6S Low-battery RTL drill
    rtl_6s = False
    cmd_6s = ArduCopterCommander(AutonomySafetyConfig(dry_run=True, battery_cells="auto", battery_rtl_per_cell_v=3.45))
    cmd_6s.check_safety_gates(TelemetrySnapshot(connected=True, telemetry_source="mavlink_live", flight_mode="GUIDED", battery_voltage_v=23.6))
    try:
        cmd_6s.check_safety_gates(TelemetrySnapshot(connected=True, telemetry_source="mavlink_live", flight_mode="GUIDED", battery_voltage_v=20.4))
    except AutonomySafetyAbort:
        rtl_6s = any(c.get("mode") == "RTL" for c in cmd_6s.command_log)

    return {
        "science_status": sci_res["status"],
        "tech_status": tech_res["status"],
        "rc_override_yield_verified": rc_yielded,
        "battery_6s_rtl_verified": rtl_6s,
    }


def main() -> None:
    out_dir = "results/full_simulation"
    os.makedirs(out_dir, exist_ok=True)
    report = {
        "stress": run_memory_and_latency_stress(out_dir),
        "competition_science": run_competition_science_sim(out_dir),
        "competition_tech": run_competition_tech_sim(out_dir),
        "autonomy_and_fault_drills": run_autonomy_and_fault_drills(),
    }
    json_out = os.path.join("results", "full_simulation_report.json")
    md_out = os.path.join("results", "full_simulation_report.md")
    with open(json_out, "w", encoding="utf-8") as jf:
        json.dump(report, jf, indent=2)

    md = [
        "# ISDC 2027 Unified End-to-End Simulation Report",
        "",
        "## 1. Sustained Stress & Memory Stability (400 Frames)",
        f"- **Steady-State RAM Growth (Frames 50 -> 400):** `{report['stress']['steady_state_ram_growth_mb']} MB`",
        f"- **In-Memory Ring Buffer Cap:** `{report['stress']['ring_buffer_len']}` entries (NDJSON flushed: `{report['stress']['ndjson_exists']}`)",
        f"- **Latency (p50 / p95):** `{report['stress']['p50_ms']} ms` / `{report['stress']['p95_ms']} ms`",
        "",
        "## 2. Competition Mode Simulations (Science & Tech)",
        f"- **Science Mission:** `{report['competition_science']['zones_bookmarked']}` zones bookmarked, "
        f"`{report['competition_science']['rescan_bookmarks']}` post-flight tiled rescans (`{report['competition_science']['md_report']}`)",
        f"- **Tech Mission:** Solar cleaning diff PNG created: `{report['competition_tech']['solar_diff_exists']}`, "
        f"50m vicinity radar map PNG created: `{report['competition_tech']['vicinity_map_exists']}`",
        "",
        "## 3. Personal Autonomous & Fault Drills",
        f"- **Science Autonomous Dry-Run:** `{report['autonomy_and_fault_drills']['science_status']}`",
        f"- **Tech Autonomous Dry-Run:** `{report['autonomy_and_fault_drills']['tech_status']}`",
        f"- **RC Override Immediate Yield:** `{report['autonomy_and_fault_drills']['rc_override_yield_verified']}`",
        f"- **6S Low-Battery Auto-RTL:** `{report['autonomy_and_fault_drills']['battery_6s_rtl_verified']}`",
    ]
    with open(md_out, "w", encoding="utf-8") as mf:
        mf.write("\n".join(md) + "\n")
    print(f"[OK] Full simulation complete: {md_out}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
