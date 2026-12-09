#!/usr/bin/env python3
"""
Baseline Benchmark Suite for ISDC 2027 Perception Subsystem.
Evaluates baseline detectors (AnomalyCueDetector, Fusion) against synthetic/proxy Mars datasets,
computing recall by altitude, object size, soil-blending targets, and false alarm rates.
Outputs empirical markdown and JSON reports in results/.
"""

import os
import sys
import json
import glob
import cv2
from typing import List

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdc_core.perception.runtime.interfaces import FrameMetadata
from isdc_core.perception.baselines.anomaly import AnomalyCueDetector
from isdc_core.perception.evaluation.metrics import DetectionEvaluator, GroundTruthBox

def parse_yolo_label(label_path: str, img_w: int, img_h: int, meta: dict) -> List[GroundTruthBox]:
    gt_boxes = []
    if not os.path.exists(label_path):
        return gt_boxes

    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # CLASS_MAP from synthetic generator
    id_to_name = {
        0: "traffic_cone",
        1: "tool_hammer",
        2: "tool_wrench",
        3: "instrument_box",
        4: "sensor_cube",
        5: "solar_table",
        6: "aa_battery",
        7: "soil_blending_object"
    }

    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            cls_id = int(parts[0])
            xc = float(parts[1]) * img_w
            yc = float(parts[2]) * img_h
            bw = float(parts[3]) * img_w
            bh = float(parts[4]) * img_h

            x1 = xc - bw / 2.0
            y1 = yc - bh / 2.0
            x2 = xc + bw / 2.0
            y2 = yc + bh / 2.0

            name = id_to_name.get(cls_id, "unknown")
            is_soil_blending = (name == "soil_blending_object")
            # Novel or small parts treated as unseen test items
            is_unseen = (name in ["aa_battery", "tool_wrench"])

            gt = GroundTruthBox(
                box_xyxy=(x1, y1, x2, y2),
                class_label=name,
                is_unseen=is_unseen,
                is_soil_blending=is_soil_blending
            )
            gt_boxes.append(gt)

    return gt_boxes

def benchmark_anomaly_detector(dataset_dir: str = "data/synthetic") -> dict:
    images_pattern = os.path.join(dataset_dir, "images", "*.jpg")
    img_files = sorted(glob.glob(images_pattern))
    print(f"Found {len(img_files)} dataset samples in {dataset_dir} for evaluation.")

    evaluator = DetectionEvaluator(iou_threshold=0.35)
    detector = AnomalyCueDetector(min_area=12, min_contrast_delta=20.0)

    for idx, img_path in enumerate(img_files):
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(dataset_dir, "labels", f"{base_name}.txt")
        meta_path = os.path.join(dataset_dir, "metadata", f"{base_name}.json")

        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        # Load metadata
        alt = 15.0
        meta_data = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta_data = json.load(f)
                alt = meta_data.get("agl_altitude_ft", 15.0)

        gt_boxes = parse_yolo_label(lbl_path, w, h, meta_data)

        custom = {}
        if "sun_angle_deg" in meta_data:
            custom["sun_angle_deg"] = meta_data["sun_angle_deg"]

        meta = FrameMetadata(
            frame_id=idx + 1,
            timestamp_utc="2026-10-25T12:00:00Z",
            agl_altitude_ft=alt,
            custom=custom,
        )

        candidates = detector.detect(img, meta)

        evaluator.evaluate_frame(
            frame_id=idx + 1,
            altitude_ft=alt,
            predictions=candidates,
            ground_truths=gt_boxes
        )

    summary = evaluator.compute_summary(assumed_fps=20.0)
    report_md = evaluator.generate_markdown_report(title="Stage C: Anomaly Cue Detector Baseline Evaluation")

    os.makedirs("results", exist_ok=True)
    report_path = os.path.join("results", "baseline_anomaly_evaluation.md")
    json_path = os.path.join("results", "baseline_anomaly_evaluation.json")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Benchmark complete. Report saved to: {report_path}")
    return summary

if __name__ == "__main__":
    benchmark_anomaly_detector()
