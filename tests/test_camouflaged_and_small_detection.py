"""
Unit and Integration Tests for Camouflaged (Same-Color) and Small Hardware Detection.
Validates:
1. Detection of camouflaged objects having the EXACT same color as Mars soil via CFAR shadow pairing.
2. Detection of miniature hardware (tiny steel nails, bolts, screwdriver shafts: 4x16 px).
3. Detection of white chalk survey zones and landing circles.
"""

import sys
import os
import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdc_core.perception.baselines.anomaly import AnomalyCueDetector
from isdc_core.perception.runtime.interfaces import FrameMetadata

def test_camouflaged_same_color_3d_object_detection():
    detector = AnomalyCueDetector(sun_shadow_angle_deg=45.0, min_area=12)
    h, w = 640, 640

    # 1. Synthesize reddish-brown Mars soil
    soil_b, soil_g, soil_r = 38, 60, 145
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[:, :, 0] = soil_b
    bg[:, :, 1] = soil_g
    bg[:, :, 2] = soil_r
    noise = np.random.normal(0, 8, (h, w, 3)).astype(np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 2. Place a camouflaged box at (300, 300) with the EXACT same color as the soil!
    # Box size 30x22
    cx, cy = 300, 300
    bw, bh = 30, 22
    sun_dx, sun_dy = 8, -8 # Sun from SW, cast shadow to NE

    # Cast shadow in NE direction (significantly lower luminance)
    cv2.rectangle(bg, (cx - bw // 2 + sun_dx, cy - bh // 2 + sun_dy), (cx + bw // 2 + sun_dx, cy + bh // 2 + sun_dy), (18, 25, 45), -1)
    # Box body (exact same soil color!)
    cv2.rectangle(bg, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), (soil_b, soil_g, soil_r), -1)

    meta = FrameMetadata(frame_id=1, timestamp_utc="2026-10-25T12:00:00Z", agl_altitude_ft=15.0)
    candidates = detector.detect(bg, meta)

    # Verify that the camouflaged box is detected via shadow pairing
    camo_found = any(
        abs((c.box_xyxy[0] + c.box_xyxy[2]) / 2.0 - cx) < 35 and
        abs((c.box_xyxy[1] + c.box_xyxy[3]) / 2.0 - cy) < 35
        for c in candidates
    )
    assert camo_found, "Camouflaged 3D object sharing soil color was not detected via shadow pairing."

def test_tiny_nail_hardware_detection():
    detector = AnomalyCueDetector(sun_shadow_angle_deg=45.0, min_area=8)
    h, w = 640, 640

    # Mars soil
    bg = np.full((h, w, 3), (38, 60, 145), dtype=np.uint8)
    noise = np.random.normal(0, 6, (h, w, 3)).astype(np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Miniature steel nail: 4 px wide by 18 px high at (200, 400)
    nx, ny = 200, 400
    cv2.rectangle(bg, (nx + 6, ny - 9 - 6), (nx + 8, ny + 9 - 6), (20, 28, 50), -1) # Shadow
    cv2.rectangle(bg, (nx - 2, ny - 9), (nx + 2, ny + 9), (120, 125, 130), -1) # Steel body

    meta = FrameMetadata(frame_id=2, timestamp_utc="2026-10-25T12:00:01Z", agl_altitude_ft=15.0)
    candidates = detector.detect(bg, meta)

    nail_found = any(
        abs(c.box_xyxy[0] - (nx - 2)) < 25 and abs(c.box_xyxy[1] - (ny - 9)) < 25
        for c in candidates
    )
    assert nail_found, "Miniature 4x18px steel nail was not detected."

def test_chalk_survey_zone_detection():
    detector = AnomalyCueDetector()
    h, w = 640, 640

    bg = np.full((h, w, 3), (38, 60, 145), dtype=np.uint8)
    # White chalk circle radius 45 at (320, 320)
    cv2.circle(bg, (320, 320), 45, (220, 220, 220), 3)

    meta = FrameMetadata(frame_id=3, timestamp_utc="2026-10-25T12:00:02Z", agl_altitude_ft=15.0)
    candidates = detector.detect(bg, meta)

    zone_found = any(
        abs((c.box_xyxy[0] + c.box_xyxy[2]) / 2.0 - 320) < 50 and
        abs((c.box_xyxy[1] + c.box_xyxy[3]) / 2.0 - 320) < 50
        for c in candidates
    )
    assert zone_found, "Chalk survey zone was not detected."

if __name__ == "__main__":
    test_camouflaged_same_color_3d_object_detection()
    test_tiny_nail_hardware_detection()
    test_chalk_survey_zone_detection()
    print("ALL CAMOUFLAGED & SMALL TARGET TESTS PASSED.")

