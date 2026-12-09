"""
Tests for competition-advantage upgrades, bounded NDJSON log streaming,
solar dust diffing, 50m radar map rendering, derived atmospheric physics,
and off-grid HUD MJPEG/JSON streaming.
"""

import json
import os
import tempfile
import urllib.request
import cv2
import numpy as np

from isdc_competition.hud_streamer import LocalHUDStreamer
from isdc_competition.mission_exporter import (
    compute_air_density_kg_m3,
    compute_dew_point_c,
    run_post_flight_highres_rescan,
)
from isdc_competition.pipeline import AdvisoryPerceptionPipeline
from isdc_competition.solar_diff import analyze_solar_cleaning
from isdc_competition.vicinity_map import render_vicinity_map, wgs84_to_local_meters
from isdc_core.perception.baselines.anomaly import AnomalyCueDetector
from isdc_core.perception.runtime.interfaces import FrameMetadata
from isdc_core.perception.runtime.tiler import ImageTiler


def test_solar_cleaning_diff_quantification():
    before = np.full((240, 320, 3), (40, 75, 175), dtype=np.uint8)  # Dust covered
    after = np.full((240, 320, 3), (65, 42, 30), dtype=np.uint8)    # Cleaned dark panel
    after[:, :40] = (40, 75, 175)  # Small residual dust edge

    with tempfile.TemporaryDirectory() as tmp:
        out_png = os.path.join(tmp, "solar_diff.png")
        res = analyze_solar_cleaning(before, after, out_path=out_png)
        assert res["valid"] is True
        assert res["dust_before_pct"] > 90.0
        assert res["dust_after_pct"] < 20.0
        assert res["dust_cleared_relative_pct"] > 75.0
        assert os.path.exists(out_png)


def test_vicinity_map_rendering():
    east, north = wgs84_to_local_meters(12.8902, 77.5624, 12.8901, 77.5623)
    assert east > 5.0 and north > 5.0

    with tempfile.TemporaryDirectory() as tmp:
        out_png = os.path.join(tmp, "map.png")
        targets = [{"label": "cone", "gps_wgs84": [12.8902, 77.5624]}]
        saved = render_vicinity_map(targets, 12.8901, 77.5623, out_png)
        assert saved == out_png and os.path.exists(out_png)


def test_bounded_ndjson_log_and_post_flight_rescan():
    with tempfile.TemporaryDirectory() as tmp:
        detector = AnomalyCueDetector(min_area=12)
        pipe = AdvisoryPerceptionPipeline(detector=detector, evidence_dir=tmp, max_log_in_memory=10)

        rng = np.random.default_rng(3)
        scene = np.full((480, 640, 3), 42, dtype=np.uint8)
        scene[:, :, 2] = 138
        scene = np.clip(scene.astype(np.int16) + rng.integers(-12, 13, (480, 640, 3)), 0, 255).astype(np.uint8)
        cv2.circle(scene, (300, 240), 16, (15, 115, 245), -1)

        for i in range(25):
            meta = FrameMetadata(frame_id=i + 1, timestamp_utc="2026-12-09T12:00:00Z", agl_altitude_ft=15.0)
            pipe.process_frame(scene, meta)

        assert len(pipe.flight_log) == 10  # Ring buffer capped in RAM
        ndjson_file = os.path.join(tmp, "flight_log.ndjson")
        with open(ndjson_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) == 25  # All 25 frames persisted cleanly to disk

        bm = pipe.bookmark_event("zone_1", scene, FrameMetadata(frame_id=26, timestamp_utc="2026-12-09T12:00:01Z", agl_altitude_ft=15.0))
        rescan = run_post_flight_highres_rescan([bm], detector, ImageTiler())
        assert len(rescan) == 1 and rescan[0]["tiled_candidates_found"] >= 1


def test_derived_atmospheric_physics():
    rho = compute_air_density_kg_m3(25.0, 1013.25)
    assert 1.15 <= rho <= 1.22
    dp = compute_dew_point_c(30.0, 50.0)
    assert 17.0 <= dp <= 20.0


def test_local_hud_streamer_serves_html_and_telemetry():
    streamer = LocalHUDStreamer(host="127.0.0.1", port=0)
    port = streamer.start()
    try:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        streamer.update(frame, {"agl_altitude_ft": 14.2, "candidates_count": 2})

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/telemetry.json", timeout=2.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["agl_altitude_ft"] == 14.2
        assert payload["candidates_count"] == 2
    finally:
        streamer.stop()
