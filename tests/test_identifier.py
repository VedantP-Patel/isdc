"""
Unit Tests for Stage 2 Candidate Identifier and Human Confirmation Module.
"""

import sys
import os
import numpy as np
import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdc_core.perception.identify.identifier import CandidateIdentifier
from isdc_core.perception.runtime.interfaces import Candidate, FrameMetadata

def test_identify_traffic_cone():
    identifier = CandidateIdentifier()

    # Synthetic orange cone crop (BGR: 10, 110, 240)
    crop = np.zeros((60, 40, 3), dtype=np.uint8)
    crop[:, :] = (10, 110, 240)
    # Add white reflective band in middle
    crop[20:30, :] = (230, 230, 230)

    label, conf, info = identifier.verify_known_geometry(crop, "cone_candidate")
    assert label == "9_inch_traffic_cone"
    assert conf >= 0.85
    assert info["has_reflective_band"] is True

def test_gps_offset_estimation():
    identifier = CandidateIdentifier()
    meta = FrameMetadata(
        frame_id=10,
        timestamp_utc="2026-10-25T12:00:00Z",
        agl_altitude_ft=15.0,
        gps_lat=12.8901000,
        gps_lon=77.5623000
    )

    # Object at exact optical center (320, 240) in a 640x480 frame
    box_center = (310.0, 230.0, 330.0, 250.0)
    gps_center = identifier.estimate_ground_gps(box_center, (480, 640), meta)
    assert gps_center is not None
    # Offset from center is ~0, so GPS matches drone GPS
    assert abs(gps_center[0] - 12.8901000) < 1e-5
    assert abs(gps_center[1] - 77.5623000) < 1e-5

    # Object displaced North-East
    box_ne = (500.0, 50.0, 540.0, 90.0)
    gps_ne = identifier.estimate_ground_gps(box_ne, (480, 640), meta)
    assert gps_ne is not None
    assert gps_ne[0] > 12.8901000 # North offset
    assert gps_ne[1] > 77.5623000 # East offset

def test_operator_confirmation_workflow():
    identifier = CandidateIdentifier()
    frame = np.full((300, 300, 3), 100, dtype=np.uint8)
    meta = FrameMetadata(frame_id=1, timestamp_utc="2026-10-25T12:00:00Z", agl_altitude_ft=15.0)

    cands = [
        Candidate(box_xyxy=(50, 50, 100, 100), confidence=0.60, stage="search", class_label="tool", advisory_only=True),
        Candidate(box_xyxy=(150, 150, 200, 200), confidence=0.55, stage="search", class_label="rock", advisory_only=True)
    ]

    # Operator confirms candidate 0, rejects candidate 1
    operator_actions = {0: "CONFIRMED", 1: "REJECTED"}
    refined = identifier.identify_and_confirm(cands, frame, meta, operator_override=operator_actions)

    assert len(refined) == 1, "Rejected candidate must be filtered out"
    assert refined[0].confidence == 0.99
    assert refined[0].anomaly_cues["operator_status"] == "PILOT_CONFIRMED"
    assert refined[0].advisory_only is True

if __name__ == "__main__":
    print("Running Candidate Identifier unit tests...")
    test_identify_traffic_cone()
    test_gps_offset_estimation()
    test_operator_confirmation_workflow()
    print("ALL CANDIDATE IDENTIFIER TESTS PASSED.")
