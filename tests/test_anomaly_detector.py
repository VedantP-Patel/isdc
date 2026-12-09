"""
Unit Tests for Stage 1 Anomaly Cue and Geometry Specialist Detector.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import cv2
from isdc_core.perception.baselines.anomaly import AnomalyCueDetector
from isdc_core.perception.runtime.interfaces import FrameMetadata

def test_anomaly_detection_on_synthetic_mars_scene():
    # 1. Create simulated reddish-brown Mars soil (640x640)
    # BGR format: Mars soil is typically low Blue (~35), moderate Green (~55), high Red (~140)
    h, w = 640, 640
    terrain = np.zeros((h, w, 3), dtype=np.uint8)
    terrain[:, :, 0] = 35 # Blue
    terrain[:, :, 1] = 55 # Green
    terrain[:, :, 2] = 140 # Red

    # Add Gaussian soil texture noise
    noise = np.random.normal(0, 10, (h, w, 3)).astype(np.int16)
    terrain = np.clip(terrain.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 2. Add an orange traffic cone (bright saturated orange, triangular shape)
    # Orange in BGR: B=10, G=120, R=240
    pts = np.array([[200, 200], [180, 250], [220, 250]], np.int32)
    cv2.fillPoly(terrain, [pts], (10, 120, 240))

    # 3. Add a metallic/gray rectangular instrument box at (400, 300)
    cv2.rectangle(terrain, (400, 300), (460, 350), (190, 190, 190), -1)

    # 4. Run detector
    detector = AnomalyCueDetector()
    metadata = FrameMetadata(frame_id=1, timestamp_utc="2026-10-25T12:00:00Z", agl_altitude_ft=15.0)
    candidates = detector.detect(terrain, metadata)

    assert len(candidates) >= 2, f"Expected at least 2 candidates (cone and box), found {len(candidates)}"

    # Check that candidates have advisory_only == True
    for c in candidates:
        assert c.advisory_only is True
        assert c.stage == "search"
        assert c.area > 0

    # Verify cone detection near (200, 225)
    cone_found = any(abs(c.box_xyxy[0] - 180) < 30 and abs(c.box_xyxy[1] - 200) < 30 for c in candidates)
    assert cone_found, "Orange cone candidate was not properly detected."

    # Verify rectangular box detection near (400, 300)
    box_found = any(abs(c.box_xyxy[0] - 400) < 30 and abs(c.box_xyxy[1] - 300) < 30 for c in candidates)
    assert box_found, "Rectangular box candidate was not properly detected."

if __name__ == "__main__":
    print("Running anomaly cue detector tests...")
    test_anomaly_detection_on_synthetic_mars_scene()
    print("ALL ANOMALY DETECTOR TESTS PASSED.")
