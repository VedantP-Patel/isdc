"""
Data Management and Protocol Validation Tools for ISDC 2027.
Handles flight metadata creation, dataset splitting (by flight, ensuring zero leakage),
unseen category isolation, and dataset statistics reporting.
"""

import os
import json
import random
from typing import Dict, List, Any

# Canonical objects classification
SEEN_CATEGORIES = [
    "traffic_cone", "boundary_flag", "hammer", "wrench", "screwdriver",
    "pliers", "instrument_box", "sensor_cube", "cloth_patch", "metal_can",
    "pvc_elbow", "red_brick", "cardboard_box", "terra_cotta"
]

UNSEEN_CATEGORIES = [
    "trowel", "pipe_wrench", "tripod_stand", "survey_prism", "camo_pouch",
    "thermal_foil", "purple_bracket", "aa_battery"
]

class DatasetSplitter:
    """Enforces leak-free splitting by flight session, strictly isolating unseen categories."""

    def __init__(self, metadata_path: str):
        self.metadata_path = metadata_path
        self.records: List[Dict[str, Any]] = []
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                self.records = json.load(f)

    def validate_split_integrity(self, train_flights: List[str], val_flights: List[str], test_flights: List[str]) -> Dict[str, Any]:
        """Verify no flight overlap and zero contamination of unseen objects in train/val."""
        set_train = set(train_flights)
        set_val = set(val_flights)
        set_test = set(test_flights)

        overlap = (set_train & set_val) | (set_train & set_test) | (set_val & set_test)
        if overlap:
            return {"valid": False, "error": f"Flight overlap detected between splits: {overlap}"}

        # Check unseen object contamination
        leaked_unseen = []
        for rec in self.records:
            fid = rec.get("flight_id")
            objs = rec.get("objects_present", [])
            if fid in set_train or fid in set_val:
                for obj in objs:
                    if obj in UNSEEN_CATEGORIES:
                        leaked_unseen.append((fid, obj))

        if leaked_unseen:
            return {
                "valid": False,
                "error": f"Unseen test categories leaked into Train/Val sets: {leaked_unseen}"
            }

        return {"valid": True, "message": "Split integrity verified: Zero flight overlap and zero unseen contamination."}

    def compute_statistics(self) -> Dict[str, Any]:
        """Compute dataset summary metrics: image counts, altitude breakdown, lighting conditions."""
        stats = {
            "total_images": len(self.records),
            "by_altitude_ft": {},
            "by_lighting": {},
            "total_annotated_objects": 0,
            "hard_negatives_count": 0
        }

        for r in self.records:
            alt = round(r.get("agl_altitude_ft", 0))
            stats["by_altitude_ft"][alt] = stats["by_altitude_ft"].get(alt, 0) + 1
            
            lighting = r.get("environment", {}).get("lighting", "unknown")
            stats["by_lighting"][lighting] = stats["by_lighting"].get(lighting, 0) + 1
            
            objs = r.get("objects_present", [])
            stats["total_annotated_objects"] += len(objs)
            if len(objs) == 0:
                stats["hard_negatives_count"] += 1

        return stats

if __name__ == "__main__":
    print("Dataset protocol utilities loaded successfully.")
