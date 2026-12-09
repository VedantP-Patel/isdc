"""
Unit Tests for Stage 1 Multi-Cue Fusion Detector.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdc_core.perception.baselines.fusion import MultiCueFusionDetector
from isdc_core.perception.runtime.interfaces import BaseDetector, Candidate, FrameMetadata

class MockPrimaryDetector(BaseDetector):
    def __init__(self, candidates):
        self._cands = candidates

    def load(self, weights_path: str = "", device: str = "cpu") -> None:
        pass

    def detect(self, frame: np.ndarray, metadata: FrameMetadata):
        return self._cands

def test_fusion_dual_confirmation_boost():
    # Primary neural candidate at (100, 100, 150, 150) with conf = 0.70
    primary_c = Candidate(
        box_xyxy=(100.0, 100.0, 150.0, 150.0),
        confidence=0.70,
        stage="search",
        class_label="object",
        advisory_only=True
    )
    mock_primary = MockPrimaryDetector([primary_c])

    fusion = MultiCueFusionDetector(
        primary_detector=mock_primary,
        boost_dual_confirmed=0.15
    )

    # Frame with orange cone target at (100, 100, 150, 150)
    frame = np.full((300, 300, 3), 40, dtype=np.uint8)
    frame[:, :, 2] = 140 # red soil
    # Add orange target
    frame[100:150, 100:150] = (15, 120, 245)

    meta = FrameMetadata(frame_id=1, timestamp_utc="2026-10-25T12:00:00Z", agl_altitude_ft=15.0)
    fused_cands = fusion.detect(frame, meta)

    assert len(fused_cands) >= 1
    # Check that candidate confidence was boosted above 0.70
    assert fused_cands[0].confidence > 0.70
    assert fused_cands[0].anomaly_cues.get("dual_confirmed") == 1.0
    assert fused_cands[0].advisory_only is True

if __name__ == "__main__":
    print("Running Fusion unit tests...")
    test_fusion_dual_confirmation_boost()
    print("ALL FUSION TESTS PASSED.")
