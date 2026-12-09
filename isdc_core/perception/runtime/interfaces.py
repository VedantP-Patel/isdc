"""
Unified Detector and Candidate Interfaces for ISDC 2027 Perception Subsystem.
Mandate: All detection models (Pi Onboard, Base-Station Laptop, Stills Analyzer)
must implement this exact interface to guarantee numerical equivalence,
modular swapping, and strict adherence to the advisory-only architecture.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

@dataclass
class FrameMetadata:
    """Metadata attached to each processed frame (supports dual cameras, Pixhawk, and ESP)."""
    frame_id: int
    timestamp_utc: str
    agl_altitude_ft: float
    pitch_deg: float = -90.0
    roll_deg: float = 0.0
    yaw_deg: float = 0.0
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    source_type: str = "camera_live"  # "camera_live", "video_stream", "recorded_still"
    is_keyframe: bool = False
    camera_id: str = "cam0"
    camera_role: str = "nadir"  # "nadir" | "forward" | "auxiliary"
    fov_h_deg: float = 66.0
    fov_v_deg: float = 41.0
    battery_voltage_v: Optional[float] = None
    battery_cells: Optional[int] = None
    battery_remaining_pct: Optional[int] = None
    telemetry_source: str = "mock"  # "mavlink_live" | "mock" | "stale"
    esp_sensors: Dict[str, Any] = field(default_factory=dict)
    mission_bookmark: Optional[str] = None
    custom: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Candidate:
    """
    Advisory object detection candidate.
    Coordinates are in absolute pixel coordinates [x1, y1, x2, y2].
    """
    box_xyxy: Tuple[float, float, float, float]
    confidence: float
    stage: str  # "search" or "identify"
    class_label: str = "object"
    crop_thumbnail: Optional[np.ndarray] = None
    gps_estimate: Optional[Tuple[float, float]] = None
    quality_score: float = 1.0
    anomaly_cues: Dict[str, float] = field(default_factory=dict)
    advisory_only: bool = True  # Strict safety flag: advisory to pilot only

    @property
    def width(self) -> float:
        return self.box_xyxy[2] - self.box_xyxy[0]

    @property
    def height(self) -> float:
        return self.box_xyxy[3] - self.box_xyxy[1]

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

class BaseDetector(ABC):
    """Abstract base class for all detector implementations."""

    @abstractmethod
    def load(self, weights_path: str, device: str = "cpu") -> None:
        """Load model weights and configure runtime engine."""
        pass

    @abstractmethod
    def detect(self, frame: np.ndarray, metadata: FrameMetadata) -> List[Candidate]:
        """
        Run detection on a single frame.
        Must return a list of Candidate objects.
        Must not mutate input frame in-place.
        """
        pass
