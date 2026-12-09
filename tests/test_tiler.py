"""
Unit Tests for Overlapping Image Tiler and NMS Border Box Merging.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from isdc_core.perception.runtime.tiler import calculate_iou, non_max_suppression, ImageTiler
from isdc_core.perception.runtime.interfaces import Candidate

def test_iou_calculation():
    # Identical boxes
    box_a = (10.0, 10.0, 50.0, 50.0)
    box_b = (10.0, 10.0, 50.0, 50.0)
    assert abs(calculate_iou(box_a, box_b) - 1.0) < 1e-5

    # Non-overlapping boxes
    box_c = (100.0, 100.0, 150.0, 150.0)
    assert calculate_iou(box_a, box_c) == 0.0

    # 50% overlap case
    box_d = (10.0, 10.0, 30.0, 50.0) # 20x40 = 800
    box_e = (20.0, 10.0, 40.0, 50.0) # 20x40 = 800, intersection = 10x40 = 400, union = 1200
    assert abs(calculate_iou(box_d, box_e) - (400.0 / 1200.0)) < 1e-4

def test_tiler_split_coverage():
    # 1000x800 image with 400x400 tiles and 20% overlap (stride = 320)
    img = np.zeros((800, 1000, 3), dtype=np.uint8)
    tiler = ImageTiler(tile_size=(400, 400), overlap_ratio=0.20)

    tiles = list(tiler.split(img))
    assert len(tiles) > 1

    # Verify all corners and edges are reachable
    max_x = max(off[0] + off[2] for _, off in tiles)
    max_y = max(off[1] + off[3] for _, off in tiles)
    assert max_x == 1000, f"Expected coverage width 1000, got {max_x}"
    assert max_y == 800, f"Expected coverage height 800, got {max_y}"

def test_border_straddling_box_merge():
    # Imagine an object at x=310 to x=350 straddling two tiles (Tile 1: x=0..400, Tile 2: x=320..720)
    # In Tile 1 (offset x=0), box is (310, 100, 350, 140)
    # In Tile 2 (offset x=320), local box is (-10 is clipped to 0, or detected as 0..30)
    # In global coords, both should resolve to the same object ~ (310, 100, 350, 140)
    tiler = ImageTiler(tile_size=(400, 400), overlap_ratio=0.20)

    cand1 = Candidate(
        box_xyxy=(310.0, 100.0, 350.0, 140.0),
        confidence=0.85,
        stage="search",
        class_label="object",
        advisory_only=True
    )
    tile1_result = ([cand1], (0, 0, 400, 400))

    # Second tile shifted by 300px
    cand2 = Candidate(
        box_xyxy=(12.0, 102.0, 51.0, 139.0), # local to tile 2
        confidence=0.88,
        stage="search",
        class_label="object",
        advisory_only=True
    )
    tile2_result = ([cand2], (300, 0, 400, 400))

    merged = tiler.merge([tile1_result, tile2_result], iou_threshold=0.35)

    # After NMS, there should only be 1 merged candidate, keeping the higher confidence (0.88)
    assert len(merged) == 1, f"Expected 1 merged candidate, got {len(merged)}"
    assert merged[0].confidence == 0.88
    assert abs(merged[0].box_xyxy[0] - 312.0) < 5.0

if __name__ == "__main__":
    print("Running Image Tiler unit tests...")
    test_iou_calculation()
    test_tiler_split_coverage()
    test_border_straddling_box_merge()
    print("ALL TILER TESTS PASSED.")
