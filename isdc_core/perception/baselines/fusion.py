"""
Stage 1 Fusion and Multi-Cue Candidate Re-Ranker for ISDC 2027.
Combines primary search detector outputs with cheap physical anomaly cues
(Lab color outliers, straight edges, and geometric regularity).
Boosts dual-confirmed targets and suppresses single-cue rock false alarms.
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from isdc_core.perception.runtime.interfaces import BaseDetector, Candidate, FrameMetadata
from isdc_core.perception.runtime.tiler import calculate_iou, non_max_suppression
from isdc_core.perception.baselines.anomaly import AnomalyCueDetector

class MultiCueFusionDetector(BaseDetector):
    """Fuses neural detector candidates with physical anomaly and geometry cues."""

    def __init__(
        self,
        primary_detector: BaseDetector,
        anomaly_detector: Optional[AnomalyCueDetector] = None,
        boost_dual_confirmed: float = 0.15,
        min_anomaly_regularity_threshold: float = 0.50,
        fusion_iou_threshold: float = 0.35
    ):
        self.primary_detector = primary_detector
        self.anomaly_detector = anomaly_detector or AnomalyCueDetector()
        self.boost_dual_confirmed = boost_dual_confirmed
        self.min_anomaly_regularity_threshold = min_anomaly_regularity_threshold
        self.fusion_iou_threshold = fusion_iou_threshold

    def load(self, weights_path: str = "", device: str = "cpu") -> None:
        self.primary_detector.load(weights_path, device=device)
        self.anomaly_detector.load("", device="cpu")

    def detect(self, frame: np.ndarray, metadata: FrameMetadata) -> List[Candidate]:
        if frame is None or frame.size == 0:
            return []

        # 1. Run both detector streams
        primary_cands = self.primary_detector.detect(frame, metadata)
        anomaly_cands = self.anomaly_detector.detect(frame, metadata)

        fused: List[Candidate] = []
        unmatched_anomalies = list(anomaly_cands)

        # 2. Correlate primary detections with anomaly cues
        for pc in primary_cands:
            best_iou = 0.0
            matched_anomaly_idx = -1

            for idx, ac in enumerate(unmatched_anomalies):
                iou = calculate_iou(pc.box_xyxy, ac.box_xyxy)
                if iou >= self.fusion_iou_threshold and iou > best_iou:
                    best_iou = iou
                    matched_anomaly_idx = idx

            if matched_anomaly_idx >= 0:
                ac = unmatched_anomalies.pop(matched_anomaly_idx)
                # Boost confidence of dual-confirmed candidate
                new_conf = min(0.99, pc.confidence + self.boost_dual_confirmed)
                merged_cues = dict(pc.anomaly_cues)
                merged_cues.update(ac.anomaly_cues)
                merged_cues["dual_confirmed"] = 1.0

                label = ac.class_label if "cone" in ac.class_label else pc.class_label

                fused.append(Candidate(
                    box_xyxy=pc.box_xyxy,
                    confidence=new_conf,
                    stage="search",
                    class_label=label,
                    crop_thumbnail=pc.crop_thumbnail,
                    quality_score=pc.quality_score,
                    anomaly_cues=merged_cues,
                    advisory_only=True
                ))
            else:
                fused.append(pc)

        # 3. Filter remaining anomalies: keep only high-confidence geometric shapes (cones, solar tables)
        for ac in unmatched_anomalies:
            is_cone = ac.anomaly_cues.get("is_cone", 0.0) == 1.0
            regularity = ac.anomaly_cues.get("rectangularity", 0.0)
            contrast = ac.anomaly_cues.get("contrast_delta", 0.0)

            if is_cone or (regularity > self.min_anomaly_regularity_threshold and contrast > 30.0):
                # Preserve geometric candidate for pilot advisory
                fused.append(ac)

        # 4. Deduplicate via Non-Maximum Suppression
        return non_max_suppression(fused, iou_threshold=0.40)
