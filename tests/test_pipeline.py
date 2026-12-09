"""
Unit and Integration Tests for the End-to-End Perception Pipeline.
"""

import sys
import os
import json
import numpy as np
import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdc_competition.pipeline import AdvisoryPerceptionPipeline
from isdc_core.perception.baselines.anomaly import AnomalyCueDetector
from isdc_core.perception.runtime.interfaces import FrameMetadata

def test_pipeline_normal_execution():
    detector = AnomalyCueDetector(min_area=30)
    pipeline = AdvisoryPerceptionPipeline(
        detector=detector,
        altitude_ceiling_ft=25.0,
        min_blur_score=20.0,
        enable_clahe=True,
        evidence_dir="results/test_evidence"
    )

    # Synthetic sharp test frame with texture and an orange cone
    h, w = 480, 640
    frame = np.full((h, w, 3), 40, dtype=np.uint8)
    frame[:, :, 2] = 130 # Red soil tint
    # Add high-frequency texture
    noise = np.random.randint(-15, 15, (h, w, 3), dtype=np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.circle(frame, (320, 240), 25, (10, 140, 240), -1) # Orange target

    meta = FrameMetadata(
        frame_id=1,
        timestamp_utc="2026-10-25T12:00:00Z",
        agl_altitude_ft=15.0
    )

    hud_frame, candidates, diag = pipeline.process_frame(frame, meta)

    assert hud_frame.shape == frame.shape
    assert hud_frame.dtype == np.uint8
    assert diag["frame_id"] == 1
    assert diag["dropped_due_to_blur"] is False
    assert diag["pipeline_latency_ms"] > 0.0

    # Ensure all candidates are advisory
    for c in candidates:
        assert c.advisory_only is True

    # Test post flight export
    export_path = "results/test_evidence/test_flight_export.json"
    pipeline.export_post_flight_report(export_path)
    assert os.path.exists(export_path)
    with open(export_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        assert data["total_frames_processed"] == 1

def test_pipeline_motion_blur_rejection():
    detector = AnomalyCueDetector()
    pipeline = AdvisoryPerceptionPipeline(
        detector=detector,
        min_blur_score=80.0 # High threshold
    )

    # Heavily blurred frame
    blurred_frame = np.full((480, 640, 3), 100, dtype=np.uint8)
    blurred_frame = cv2.GaussianBlur(blurred_frame, (45, 45), 20.0)

    meta = FrameMetadata(frame_id=2, timestamp_utc="2026-10-25T12:00:01Z", agl_altitude_ft=18.0)
    hud_frame, candidates, diag = pipeline.process_frame(blurred_frame, meta)

    assert diag["dropped_due_to_blur"] is True
    assert len(candidates) == 0

if __name__ == "__main__":
    print("Running Pipeline unit and integration tests...")
    test_pipeline_normal_execution()
    test_pipeline_motion_blur_rejection()
    print("ALL PIPELINE INTEGRATION TESTS PASSED.")
