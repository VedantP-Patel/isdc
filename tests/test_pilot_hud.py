"""
Unit Tests for Pilot Advisory HUD Overlay.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import cv2
from isdc_competition.pilot_hud import PilotHUD
from isdc_core.perception.runtime.interfaces import Candidate, FrameMetadata

def test_hud_rendering_normal():
    hud = PilotHUD(altitude_ceiling_ft=25.0, altitude_warning_ft=22.0)
    frame = np.full((480, 640, 3), 100, dtype=np.uint8)

    meta = FrameMetadata(
        frame_id=42,
        timestamp_utc="2026-10-25T12:00:00Z",
        agl_altitude_ft=15.0
    )

    candidates = [
        Candidate(
            box_xyxy=(100.0, 100.0, 160.0, 180.0),
            confidence=0.88,
            stage="search",
            class_label="tool_wrench",
            advisory_only=True
        )
    ]

    rendered = hud.render(frame, candidates, meta, inference_latency_ms=25.0, fps=28.5)
    assert rendered.shape == frame.shape
    assert rendered.dtype == np.uint8
    # Canvas should have modified pixels (HUD overlay elements added)
    assert not np.array_equal(rendered, frame)

def test_hud_altitude_ceiling_warning():
    hud = PilotHUD(altitude_ceiling_ft=25.0, altitude_warning_ft=22.0)
    frame = np.full((480, 640, 3), 100, dtype=np.uint8)

    # Test warning altitude at 23 ft
    meta_warn = FrameMetadata(frame_id=43, timestamp_utc="2026-10-25T12:00:01Z", agl_altitude_ft=23.5)
    rendered_warn = hud.render(frame, [], meta_warn)
    assert rendered_warn is not None

    # Test critical ceiling exceed at 25.5 ft
    meta_crit = FrameMetadata(frame_id=44, timestamp_utc="2026-10-25T12:00:02Z", agl_altitude_ft=25.5)
    rendered_crit = hud.render(frame, [], meta_crit)
    assert rendered_crit is not None

if __name__ == "__main__":
    print("Running Pilot HUD unit tests...")
    test_hud_rendering_normal()
    test_hud_altitude_ceiling_warning()
    print("ALL PILOT HUD TESTS PASSED.")
