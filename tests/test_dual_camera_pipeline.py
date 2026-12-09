"""
Integration tests for dual-camera Nadir + Caddx FPV HUD rendering, dynamic FOV/yaw WGS 84 GPS
estimation, Science/Tech event bookmarking, and 15-min Mars presentation export.
"""

import json
import os
import tempfile
import cv2
import numpy as np

from isdc_competition.pipeline import AdvisoryPerceptionPipeline
from isdc_core.perception.baselines.anomaly import AnomalyCueDetector
from isdc_core.perception.identify.identifier import CandidateIdentifier
from isdc_core.perception.runtime.interfaces import FrameMetadata


def test_dynamic_fov_and_yaw_gps_estimation():
    ident = CandidateIdentifier()
    # Target centered slightly right of optical axis at yaw=0 (North) -> East offset
    meta_north = FrameMetadata(
        frame_id=1,
        timestamp_utc="2026-12-09T10:00:00Z",
        agl_altitude_ft=20.0,
        yaw_deg=0.0,
        gps_lat=12.8901000,
        gps_lon=77.5623000,
        fov_h_deg=66.0,
        fov_v_deg=41.0,
    )
    lat_n, lon_n = ident.estimate_ground_gps((480, 220, 520, 260), (480, 640), meta_north)
    assert lon_n > meta_north.gps_lon

    # Same right-of-image pixel offset when facing East (yaw=90) -> South offset (lat < home_lat)
    meta_east = FrameMetadata(
        frame_id=2,
        timestamp_utc="2026-12-09T10:00:01Z",
        agl_altitude_ft=20.0,
        yaw_deg=90.0,
        gps_lat=12.8901000,
        gps_lon=77.5623000,
        fov_h_deg=66.0,
        fov_v_deg=41.0,
    )
    lat_e, _ = ident.estimate_ground_gps((480, 220, 520, 260), (480, 640), meta_east)
    assert lat_e < meta_east.gps_lat


def test_dual_camera_pipeline_bookmarks_and_mars_export():
    with tempfile.TemporaryDirectory() as tmp:
        detector = AnomalyCueDetector(min_area=30)
        pipeline = AdvisoryPerceptionPipeline(detector=detector, evidence_dir=tmp)

        rng = np.random.default_rng(42)
        nadir = np.full((480, 640, 3), 45, dtype=np.uint8)
        nadir[:, :, 2] = 140
        noise = rng.integers(-15, 16, (480, 640, 3), dtype=np.int16)
        nadir = np.clip(nadir.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.circle(nadir, (320, 240), 20, (15, 115, 245), -1)  # Bright orange cone target
        fpv = np.full((480, 640, 3), 80, dtype=np.uint8)

        meta = FrameMetadata(
            frame_id=10,
            timestamp_utc="2026-12-09T10:05:00Z",
            agl_altitude_ft=15.0,
            yaw_deg=45.0,
            gps_lat=12.8901000,
            gps_lon=77.5623000,
            battery_voltage_v=15.1,
            battery_cells=4,
            battery_remaining_pct=78,
            telemetry_source="mavlink_live",
            esp_sensors={"temp_c": 29.8, "humidity_pct": 43.0, "pressure_hpa": 912.0, "kill_switch_state": "ARMED_OK"},
        )

        hud_pip, cands, diag = pipeline.process_dual_frames(
            primary_frame=nadir,
            primary_meta=meta,
            secondary_frame=fpv,
            hud_layout="pip",
            show_drop_reticle=True,
        )
        assert hud_pip.shape == (480, 640, 3)
        assert diag["candidates_count"] >= 1

        hud_split, _, _ = pipeline.process_dual_frames(
            primary_frame=nadir,
            primary_meta=meta,
            secondary_frame=fpv,
            hud_layout="split",
        )
        assert hud_split.shape == (480, 1280, 3)

        pipeline.bookmark_event("science_zone_1", nadir, meta)
        pipeline.bookmark_event("solar_before_clean", nadir, meta)
        out = pipeline.export_isdc_presentation_summary(output_dir=tmp, mission_name="TEST_ISDC")

        assert os.path.exists(out["json_path"])
        assert os.path.exists(out["md_path"])
        with open(out["json_path"], "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["altitude_ceiling_compliant"] is True
        assert len(data["science_mars_comparison"]) == 2
        assert data["science_mars_comparison"][0]["mars_mean_pressure_hpa"] == 6.1
