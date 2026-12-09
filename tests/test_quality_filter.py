"""
Unit Tests for Image Quality and Weak-Camera Compensation Tools.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import cv2
from isdc_core.perception.runtime.quality import (
    compute_blur_score,
    compute_exposure_metrics,
    select_sharpest_frame_in_burst,
    apply_red_soil_clahe
)

def test_blur_score_sharp_vs_blurred():
    # Create sharp synthetic image with sharp edges
    sharp = np.zeros((200, 200, 3), dtype=np.uint8)
    sharp[50:150, 50:150] = 255
    cv2.circle(sharp, (100, 100), 30, (128, 128, 128), -1)

    # Artificially blur it heavily
    blurred = cv2.GaussianBlur(sharp, (25, 25), 10.0)

    score_sharp = compute_blur_score(sharp)
    score_blurred = compute_blur_score(blurred)

    assert score_sharp > score_blurred, f"Sharp image ({score_sharp}) must have higher score than blurred ({score_blurred})"
    assert score_sharp > 50.0

def test_exposure_metrics():
    # Pure dark image
    dark = np.zeros((100, 100, 3), dtype=np.uint8)
    mean_lum, under, over = compute_exposure_metrics(dark)
    assert mean_lum == 0.0
    assert under == 1.0
    assert over == 0.0

    # Normal simulated image
    norm = np.full((100, 100, 3), 128, dtype=np.uint8)
    mean_lum_n, under_n, over_n = compute_exposure_metrics(norm)
    assert 127.0 <= mean_lum_n <= 129.0
    assert under_n == 0.0
    assert over_n == 0.0

def test_burst_selection():
    base = np.zeros((100, 100, 3), dtype=np.uint8)
    base[40:60, 40:60] = 255

    f1 = cv2.GaussianBlur(base, (15, 15), 5.0)
    f2 = base.copy() # Sharpest
    f3 = cv2.GaussianBlur(base, (9, 9), 3.0)

    burst = [f1, f2, f3]
    best_idx, best_f, score = select_sharpest_frame_in_burst(burst)

    assert best_idx == 1, f"Expected best index 1, got {best_idx}"
    assert np.array_equal(best_f, f2)

def test_clahe_enhancement():
    img = np.full((100, 100, 3), 100, dtype=np.uint8)
    img[20:40, 20:40] = 120 # Subtle contrast difference
    enhanced = apply_red_soil_clahe(img)
    assert enhanced.shape == img.shape
    assert enhanced.dtype == np.uint8

if __name__ == "__main__":
    print("Running quality filter unit tests...")
    test_blur_score_sharp_vs_blurred()
    test_exposure_metrics()
    test_burst_selection()
    test_clahe_enhancement()
    print("ALL QUALITY TESTS PASSED.")
