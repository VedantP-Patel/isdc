"""
Overlapping Image Tiler and Border Box Merging for ISDC 2027.
Enables high-resolution full-frame inference (e.g. 12MP/8MP stills)
by slicing into overlapping sub-windows (e.g. 640x640), running detection,
and merging bounding boxes that cross tile boundaries via global coordinate mapping and NMS.
"""

from typing import List, Tuple, Generator
import numpy as np
from isdc_core.perception.runtime.interfaces import Candidate, FrameMetadata

def calculate_iou(box1: Tuple[float, float, float, float], box2: Tuple[float, float, float, float]) -> float:
    """Calculate Intersection over Union (IoU) between two [x1, y1, x2, y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection == 0.0:
        return 0.0

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0.0 else 0.0

def non_max_suppression(candidates: List[Candidate], iou_threshold: float = 0.45) -> List[Candidate]:
    """Applies Non-Maximum Suppression (NMS) to eliminate duplicate overlapping candidate boxes."""
    if not candidates:
        return []

    # Sort candidates descending by confidence
    sorted_cands = sorted(candidates, key=lambda c: c.confidence, reverse=True)
    kept: List[Candidate] = []

    while sorted_cands:
        current = sorted_cands.pop(0)
        kept.append(current)

        # Filter out remaining candidates that have high IoU overlap with current
        remaining = []
        for c in sorted_cands:
            iou = calculate_iou(current.box_xyxy, c.box_xyxy)
            if iou < iou_threshold:
                remaining.append(c)
        sorted_cands = remaining

    return kept

class ImageTiler:
    """Slices high-resolution frames into overlapping tiles and merges candidate detections."""

    def __init__(self, tile_size: Tuple[int, int] = (640, 640), overlap_ratio: float = 0.20):
        self.tile_w, self.tile_h = tile_size
        self.overlap_ratio = overlap_ratio
        self.stride_x = int(self.tile_w * (1.0 - overlap_ratio))
        self.stride_y = int(self.tile_h * (1.0 - overlap_ratio))

    def split(self, frame: np.ndarray) -> Generator[Tuple[np.ndarray, Tuple[int, int, int, int]], None, None]:
        """
        Yields (tile_image, (offset_x, offset_y, tile_w, tile_h)).
        Guarantees complete coverage of the full image area.
        """
        h, w = frame.shape[:2]

        y_coords = list(range(0, max(1, h - self.tile_h + 1), self.stride_y))
        if len(y_coords) == 0 or y_coords[-1] + self.tile_h < h:
            y_coords.append(max(0, h - self.tile_h))

        x_coords = list(range(0, max(1, w - self.tile_w + 1), self.stride_x))
        if len(x_coords) == 0 or x_coords[-1] + self.tile_w < w:
            x_coords.append(max(0, w - self.tile_w))

        for y in y_coords:
            for x in x_coords:
                actual_w = min(self.tile_w, w - x)
                actual_h = min(self.tile_h, h - y)
                tile = frame[y:y + actual_h, x:x + actual_w]
                yield tile, (x, y, actual_w, actual_h)

    def merge(self, tile_results: List[Tuple[List[Candidate], Tuple[int, int, int, int]]], iou_threshold: float = 0.40) -> List[Candidate]:
        """
        Translates tile-relative bounding boxes into global full-frame coordinates,
        and merges border-straddling duplicate detections using NMS.
        """
        global_candidates: List[Candidate] = []

        for candidates, (off_x, off_y, _, _) in tile_results:
            for c in candidates:
                lx1, ly1, lx2, ly2 = c.box_xyxy
                gx1 = lx1 + off_x
                gy1 = ly1 + off_y
                gx2 = lx2 + off_x
                gy2 = ly2 + off_y

                # Construct global candidate
                global_c = Candidate(
                    box_xyxy=(gx1, gy1, gx2, gy2),
                    confidence=c.confidence,
                    stage=c.stage,
                    class_label=c.class_label,
                    crop_thumbnail=c.crop_thumbnail,
                    quality_score=c.quality_score,
                    anomaly_cues=c.anomaly_cues,
                    advisory_only=c.advisory_only
                )
                global_candidates.append(global_c)

        # Merge overlapping boxes across tile borders
        return non_max_suppression(global_candidates, iou_threshold=iou_threshold)
