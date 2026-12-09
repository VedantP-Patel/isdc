"""
Smoke Test for Live Webcam Frame Ingestion.
Verifies that camera frames or synthetic webcam captures feed smoothly
through the live pipeline and produce annotated HUD frames.
"""

import sys
import os
import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdc_core.perception.runtime.interfaces import FrameMetadata
from isdc_competition.pipeline import AdvisoryPerceptionPipeline
from isdc_core.perception.baselines.anomaly import AnomalyCueDetector

def test_webcam_frame_pipeline_smoke():
    detector = AnomalyCueDetector(min_area=30)
    pipeline = AdvisoryPerceptionPipeline(detector=detector, enable_clahe=True)

    # Test camera index 0 if available, otherwise synthetic frame
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        cap.release()
    else:
        ret = False

    if not ret or frame is None:
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    meta = FrameMetadata(
        frame_id=1,
        timestamp_utc="2026-10-25T12:00:00Z",
        agl_altitude_ft=15.0,
        source_type="webcam_test"
    )

    hud_frame, candidates, diag = pipeline.process_frame(frame, meta)

    assert hud_frame is not None
    assert hud_frame.shape == frame.shape
    assert diag["frame_id"] == 1
    assert diag["pipeline_latency_ms"] > 0.0

if __name__ == "__main__":
    print("Running Webcam pipeline smoke test...")
    test_webcam_frame_pipeline_smoke()
    print("ALL WEBCAM SMOKE TESTS PASSED.")
