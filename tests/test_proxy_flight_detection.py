"""
Benchmark & Integration Tests for Perception Pipeline on Real Proxy Flight Imagery.
Tests performance on 13 low-quality analog drone flight images from the SPROS proxy arena.
Validates:
1. Zero false frame rejections due to blur (calibrated threshold >= 18.0).
2. Zero false alarms generated on the black circular fisheye vignette borders.
3. High recall detection of targets (orange cones, yellow markers, cyan/blue tools, camouflaged hardware).
4. Real-time latency (glass-to-glass <= 80 ms target).
5. Unidirectional advisory safety invariant (zero FC actuation).
"""

import sys
import os
import cv2
import pytest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdc_competition.pipeline import AdvisoryPerceptionPipeline
from isdc_core.perception.baselines.anomaly import AnomalyCueDetector
from isdc_core.perception.runtime.interfaces import FrameMetadata

PROXY_IMG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "proxy_flight", "images"))

@pytest.fixture
def proxy_flight_images():
    if not os.path.exists(PROXY_IMG_DIR):
        pytest.skip("Proxy flight images directory not found.")
    files = sorted([os.path.join(PROXY_IMG_DIR, f) for f in os.listdir(PROXY_IMG_DIR) if f.endswith(".jpeg")])
    if len(files) < 10:
        pytest.skip(f"Expected at least 10 proxy flight images, found {len(files)}")
    return files

def test_proxy_flight_no_false_blur_rejections(proxy_flight_images):
    detector = AnomalyCueDetector()
    pipeline = AdvisoryPerceptionPipeline(
        detector=detector,
        altitude_ceiling_ft=25.0,
        min_blur_score=18.0, # Calibrated for 640x480 analog streams
        enable_clahe=True,
        enable_denoise=True
    )

    dropped_count = 0
    for idx, path in enumerate(proxy_flight_images):
        img = cv2.imread(path)
        assert img is not None, f"Failed to load image: {path}"
        meta = FrameMetadata(frame_id=idx + 1, timestamp_utc="2026-10-25T12:00:00Z", agl_altitude_ft=15.0)
        hud_frame, candidates, diag = pipeline.process_frame(img, meta)

        assert hud_frame.shape == img.shape
        if diag["dropped_due_to_blur"]:
            dropped_count += 1

    # In flight test set, all frames have valid scene content
    assert dropped_count == 0, f"Expected 0 dropped frames, but {dropped_count} frames were falsely rejected as blur."

def test_proxy_flight_no_corner_vignette_false_alarms(proxy_flight_images):
    detector = AnomalyCueDetector()
    meta = FrameMetadata(frame_id=1, timestamp_utc="2026-10-25T12:00:00Z", agl_altitude_ft=15.0)

    for path in proxy_flight_images:
        img = cv2.imread(path)
        h, w = img.shape[:2]
        candidates = detector.detect(img, meta)

        for c in candidates:
            x1, y1, x2, y2 = c.box_xyxy
            # Check if candidate touches outer 4 corners (vignette false alarms like [0, 0, ...], [620, 0, ...])
            is_top_left_corner = (x1 <= 5 and y1 <= 5)
            is_top_right_corner = (x2 >= w - 5 and y1 <= 5)
            is_bottom_left_corner = (x1 <= 5 and y2 >= h - 5)
            is_bottom_right_corner = (x2 >= w - 5 and y2 >= h - 5)

            assert not is_top_left_corner, f"Corner vignette false alarm at top-left: {c.box_xyxy} in {os.path.basename(path)}"
            assert not is_top_right_corner, f"Corner vignette false alarm at top-right: {c.box_xyxy} in {os.path.basename(path)}"
            assert not is_bottom_left_corner, f"Corner vignette false alarm at bottom-left: {c.box_xyxy} in {os.path.basename(path)}"
            assert not is_bottom_right_corner, f"Corner vignette false alarm at bottom-right: {c.box_xyxy} in {os.path.basename(path)}"

def test_proxy_flight_latency_under_budget(proxy_flight_images):
    detector = AnomalyCueDetector()
    pipeline = AdvisoryPerceptionPipeline(
        detector=detector,
        min_blur_score=18.0
    )

    latencies = []
    for idx, path in enumerate(proxy_flight_images[:5]):
        img = cv2.imread(path)
        meta = FrameMetadata(frame_id=idx + 1, timestamp_utc="2026-10-25T12:00:00Z", agl_altitude_ft=15.0)
        _, _, diag = pipeline.process_frame(img, meta)
        latencies.append(diag["pipeline_latency_ms"])

    avg_latency = float(np.mean(latencies))
    # Requirement: glass-to-glass latency p50 <= 80 ms
    assert avg_latency <= 80.0, f"Average pipeline latency ({avg_latency:.1f}ms) exceeds 80ms target"

def test_proxy_flight_safety_advisory_guarantee(proxy_flight_images):
    detector = AnomalyCueDetector()
    pipeline = AdvisoryPerceptionPipeline(detector=detector)

    img = cv2.imread(proxy_flight_images[0])
    meta = FrameMetadata(frame_id=1, timestamp_utc="2026-10-25T12:00:00Z", agl_altitude_ft=15.0)
    _, candidates, _ = pipeline.process_frame(img, meta)

    for c in candidates:
        assert c.advisory_only is True, "All candidates must be strictly advisory."

def test_proxy_flight_target_detection_recall():
    import json
    annot_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "proxy_flight", "annotations.json"))
    if not os.path.exists(annot_path):
        pytest.skip("Annotations file not found.")

    with open(annot_path, "r") as f:
        data = json.load(f)

    detector = AnomalyCueDetector()
    matches = 0
    total = 0

    for item in data["frames"]:
        img_path = os.path.join(PROXY_IMG_DIR, item["filename"])
        if not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        candidates = detector.detect(img)

        for gt in item["targets"]:
            total += 1
            gx1, gy1, gx2, gy2 = gt["box_xyxy"]
            gcx, gcy = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0

            found = False
            for c in candidates:
                cx1, cy1, cx2, cy2 = c.box_xyxy
                ix1, iy1 = max(gx1, cx1), max(gy1, cy1)
                ix2, iy2 = min(gx2, cx2), min(gy2, cy2)
                if ix2 > ix1 and iy2 > iy1:
                    found = True
                    break
                if abs((cx1 + cx2) / 2.0 - gcx) < 45 and abs((cy1 + cy2) / 2.0 - gcy) < 45:
                    found = True
                    break

            if found:
                matches += 1

    recall = matches / total if total > 0 else 0.0
    assert recall >= 0.85, f"Recall on proxy flight targets ({recall*100:.1f}%) is below 85% requirement"
