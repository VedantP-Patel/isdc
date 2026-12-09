"""
Evaluation Metrics Suite for ISDC 2027 Perception Subsystem.
Computes:
1. Precision, Recall, and F1 at fixed IoU thresholds.
2. Recall broken down by Altitude (10, 15, 20, 25 ft AGL).
3. Recall broken down by Object Size (Small < 32px, Medium 32-96px, Large > 96px).
4. Recall broken down by Seen vs Unseen categories (Zero-shot generalization).
5. False candidate rates per image and per flight minute.
6. Markdown evaluation report generation with strict evidence labeling.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from isdc_core.perception.runtime.interfaces import Candidate
from isdc_core.perception.runtime.tiler import calculate_iou

@dataclass
class GroundTruthBox:
    box_xyxy: Tuple[float, float, float, float]
    class_label: str
    is_unseen: bool = False
    is_soil_blending: bool = False

    @property
    def area_px(self) -> float:
        w = max(0.0, self.box_xyxy[2] - self.box_xyxy[0])
        h = max(0.0, self.box_xyxy[3] - self.box_xyxy[1])
        return w * h

    @property
    def size_category(self) -> str:
        # COCO standard metric mapping
        max_dim = max(self.box_xyxy[2] - self.box_xyxy[0], self.box_xyxy[3] - self.box_xyxy[1])
        if max_dim < 32:
            return "small"
        elif max_dim <= 96:
            return "medium"
        else:
            return "large"

@dataclass
class FrameEvaluationResult:
    frame_id: int
    altitude_ft: float
    true_positives: int
    false_positives: int
    false_negatives: int
    matched_gt: List[Tuple[GroundTruthBox, Candidate, float]]
    unmatched_gt: List[GroundTruthBox]
    unmatched_pred: List[Candidate]

class DetectionEvaluator:
    """Evaluates candidates against ground truth with multi-dimensional breakdowns."""

    def __init__(self, iou_threshold: float = 0.50):
        self.iou_threshold = iou_threshold
        self.frame_results: List[FrameEvaluationResult] = []

    def evaluate_frame(
        self,
        frame_id: int,
        altitude_ft: float,
        predictions: List[Candidate],
        ground_truths: List[GroundTruthBox]
    ) -> FrameEvaluationResult:
        """Greedy matching of predictions to ground truth by IoU."""
        matched_gt: List[Tuple[GroundTruthBox, Candidate, float]] = []
        unmatched_gt: List[GroundTruthBox] = list(ground_truths)
        unmatched_pred: List[Candidate] = []

        # Sort predictions by confidence descending
        sorted_preds = sorted(predictions, key=lambda c: c.confidence, reverse=True)

        for pred in sorted_preds:
            best_iou = 0.0
            best_gt_idx = -1

            for idx, gt in enumerate(unmatched_gt):
                iou = calculate_iou(pred.box_xyxy, gt.box_xyxy)
                if iou >= self.iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx

            if best_gt_idx >= 0:
                gt = unmatched_gt.pop(best_gt_idx)
                matched_gt.append((gt, pred, best_iou))
            else:
                unmatched_pred.append(pred)

        tp = len(matched_gt)
        fp = len(unmatched_pred)
        fn = len(unmatched_gt)

        res = FrameEvaluationResult(
            frame_id=frame_id,
            altitude_ft=altitude_ft,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            matched_gt=matched_gt,
            unmatched_gt=unmatched_gt,
            unmatched_pred=unmatched_pred
        )
        self.frame_results.append(res)
        return res

    def compute_summary(self, assumed_fps: float = 20.0) -> Dict[str, Any]:
        """Aggregate summary metrics across all evaluated frames."""
        total_tp = sum(r.true_positives for r in self.frame_results)
        total_fp = sum(r.false_positives for r in self.frame_results)
        total_fn = sum(r.false_negatives for r in self.frame_results)
        total_frames = max(1, len(self.frame_results))

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        fp_per_frame = total_fp / total_frames
        flight_duration_minutes = (total_frames / assumed_fps) / 60.0 if assumed_fps > 0 else 1.0
        fp_per_minute = total_fp / max(0.01, flight_duration_minutes)

        # Breakdowns
        by_altitude: Dict[float, Dict[str, int]] = {}
        by_size: Dict[str, Dict[str, int]] = {"small": {"tp": 0, "fn": 0}, "medium": {"tp": 0, "fn": 0}, "large": {"tp": 0, "fn": 0}}
        seen_vs_unseen: Dict[str, Dict[str, int]] = {"seen": {"tp": 0, "fn": 0}, "unseen": {"tp": 0, "fn": 0}}
        soil_blending: Dict[str, int] = {"tp": 0, "fn": 0}

        for r in self.frame_results:
            alt = round(r.altitude_ft, 1)
            if alt not in by_altitude:
                by_altitude[alt] = {"tp": 0, "fn": 0}

            # Matched ground truth
            for gt, _, _ in r.matched_gt:
                by_altitude[alt]["tp"] += 1
                by_size[gt.size_category]["tp"] += 1
                key = "unseen" if gt.is_unseen else "seen"
                seen_vs_unseen[key]["tp"] += 1
                if gt.is_soil_blending:
                    soil_blending["tp"] += 1

            # Missed ground truth
            for gt in r.unmatched_gt:
                by_altitude[alt]["fn"] += 1
                by_size[gt.size_category]["fn"] += 1
                key = "unseen" if gt.is_unseen else "seen"
                seen_vs_unseen[key]["fn"] += 1
                if gt.is_soil_blending:
                    soil_blending["fn"] += 1

        # Calculate recall rates
        def calc_rec(d):
            tp = d.get("tp", 0)
            fn = d.get("fn", 0)
            return (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0

        return {
            "total_frames": total_frames,
            "overall": {
                "precision": round(precision * 100.0, 2),
                "recall": round(recall * 100.0, 2),
                "f1_score": round(f1 * 100.0, 2),
                "fp_per_frame": round(fp_per_frame, 3),
                "fp_per_minute": round(fp_per_minute, 2)
            },
            "recall_by_altitude_percent": {alt: round(calc_rec(d), 2) for alt, d in sorted(by_altitude.items())},
            "recall_by_size_percent": {sz: round(calc_rec(d), 2) for sz, d in by_size.items()},
            "recall_seen_vs_unseen_percent": {k: round(calc_rec(d), 2) for k, d in seen_vs_unseen.items()},
            "recall_soil_blending_percent": round(calc_rec(soil_blending), 2)
        }

    def generate_markdown_report(self, title: str = "Benchmark Evaluation Report") -> str:
        s = self.compute_summary()
        ov = s["overall"]
        md = []
        md.append(f"# {title}")
        md.append("**Status:** Measured on Test Data\n")
        md.append("## 1. Overall Performance")
        md.append(f"- **Total Frames Evaluated:** {s['total_frames']}")
        md.append(f"- **Overall Recall:** {ov['recall']}%")
        md.append(f"- **Overall Precision:** {ov['precision']}%")
        md.append(f"- **F1 Score:** {ov['f1_score']}%")
        md.append(f"- **False Alarms per Image:** {ov['fp_per_frame']}")
        md.append(f"- **False Alarms per Minute (Advisory Load):** {ov['fp_per_minute']} candidates/min\n")

        md.append("## 2. Recall Broken Down by Altitude")
        md.append("| Altitude AGL | Measured Recall | Status vs Proposed Target (>= 75â€“85%) |")
        md.append("|---|---|---|")
        for alt, rec in s["recall_by_altitude_percent"].items():
            status = "âœ… Meets Target" if rec >= 75.0 else "âš ï¸ Needs Improvement"
            md.append(f"| {alt} ft | {rec}% | {status} |")

        md.append("\n## 3. Recall Broken Down by Object Size")
        md.append("| Size Category | Pixel Max Dim | Measured Recall |")
        md.append("|---|---|---|")
        for sz, rec in s["recall_by_size_percent"].items():
            dim = "< 32 px" if sz == "small" else ("32-96 px" if sz == "medium" else "> 96 px")
            md.append(f"| {sz.capitalize()} | {dim} | {rec}% |")

        md.append("\n## 4. Generalization: Seen vs Unseen Categories")
        md.append("| Category Type | Measured Recall |")
        md.append("|---|---|")
        for k, rec in s["recall_seen_vs_unseen_percent"].items():
            md.append(f"| {k.capitalize()} Objects | {rec}% |")
        md.append(f"| Soil-Blending Targets | {s['recall_soil_blending_percent']}% |")

        return "\n".join(md)
