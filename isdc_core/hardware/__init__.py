"""Read-only hardware ingestion package for ISDC 2027 (cameras, Pixhawk MAVLink, ESP LoRa, LiPo battery)."""

from isdc_core.hardware.battery import BatteryMonitor, BatteryStatus, infer_cell_count
from isdc_core.hardware.camera_manager import CameraConfig, CameraFramePacket, CameraStreamWorker, DualCameraCapture
from isdc_core.hardware.esp_bridge import ESPSensorBridge, ESPSensorSnapshot, parse_esp_json_line
from isdc_core.hardware.mavlink_reader import (
    MAVLinkTelemetryReader,
    MockTelemetryProvider,
    TelemetrySnapshot,
    parse_mavlink_message,
)

__all__ = [
    "BatteryMonitor",
    "BatteryStatus",
    "infer_cell_count",
    "CameraConfig",
    "CameraFramePacket",
    "CameraStreamWorker",
    "DualCameraCapture",
    "ESPSensorBridge",
    "ESPSensorSnapshot",
    "parse_esp_json_line",
    "MAVLinkTelemetryReader",
    "MockTelemetryProvider",
    "TelemetrySnapshot",
    "parse_mavlink_message",
]
