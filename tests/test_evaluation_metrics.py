"""
Unit Tests for Evaluation Metrics Suite.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdc_core.perception.evaluation.metrics import DetectionEvaluator, GroundTruthBox
from isdc_core.perception.runtime.interfaces import Candidate

def test_evaluation_metrics_computation():
    evaluator = DetectionEvaluator(iou_threshold=0.50)

    # Frame 1: 15 ft AGL, 1 seen object (matched), 1 unseen object (missed)
    gt1 = GroundTruthBox(box_xyxy=(100, 100, 150, 150), class_label="hammer", is_unseen=False)
    gt2 = GroundTruthBox(box_xyxy=(300, 300, 330, 330), class_label="aa_battery", is_unseen=True)

    # Prediction matches gt1 with IoU > 0.8, plus 1 false positive
    pred1 = Candidate(box_xyxy=(102, 101, 149, 151), confidence=0.90, stage="search", class_label="object", advisory_only=True)
    pred_fp = Candidate(box_xyxy=(500, 500, 530, 530), confidence=0.45, stage="search", class_label="object", advisory_only=True)

    evaluator.evaluate_frame(
        frame_id=1,
        altitude_ft=15.0,
        predictions=[pred1, pred_fp],
        ground_truths=[gt1, gt2]
    )

    summary = evaluator.compute_summary(assumed_fps=10.0)

    # Frame 1: 1 TP, 1 FP, 1 FN
    assert summary["overall"]["precision"] == 50.0 # 1 / (1 + 1)
    assert summary["overall"]["recall"] == 50.0 # 1 / (1 + 1)
    assert summary["recall_by_altitude_percent"][15.0] == 50.0
    assert summary["recall_seen_vs_unseen_percent"]["seen"] == 100.0 # 1 / 1
    assert summary["recall_seen_vs_unseen_percent"]["unseen"] == 0.0 # 0 / 1

    md_report = evaluator.generate_markdown_report()
    assert "# Benchmark Evaluation Report" in md_report

if __name__ == "__main__":
    print("Running Evaluation Metrics unit tests...")
    test_evaluation_metrics_computation()
    print("ALL EVALUATION METRICS TESTS PASSED.")
