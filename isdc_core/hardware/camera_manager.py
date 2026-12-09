"""
Threaded dual-camera capture manager for ISDC 2027.
Supports:
- USB UVC cameras (persistent /dev/v4l/by-id/* or index, forced MJPG FOURCC, BUFFERSIZE=1)
- Raspberry Pi CSI cameras via lazy picamera2 import (Pi 4B / Pi 5)
- RTSP / HTTP MJPEG streams (Caddx VRX network stream or ESP32-CAM)
Maintains bounded latest-frame access (< 200 ms age) and independent reconnect recovery.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import glob
import os
import platform
import threading
import time
import cv2
import numpy as np


@dataclass
class CameraConfig:
    """Configuration for a single camera stream."""
    cam_id: str = "cam0"
    role: str = "nadir"
    backend: str = "auto"  # "auto" | "opencv_uvc" | "picamera2" | "rtsp_mjpeg"
    source: Union[str, int] = "auto"
    fourcc: str = "MJPG"
    buffersize: int = 1
    width: int = 1280
    height: int = 720
    fps: int = 15
    pitch_deg: float = -90.0
    fov_h_deg: float = 66.0
    fov_v_deg: float = 41.0
    run_detection: bool = True
    max_frame_age_ms: float = 200.0
    enabled: bool = True


@dataclass
class CameraFramePacket:
    """Thread-safe snapshot of the most recent frame from a camera stream."""
    cam_id: str
    role: str
    frame: Optional[np.ndarray]
    timestamp_mono: float
    frame_seq: int
    connected: bool
    age_ms: float


def resolve_camera_source(source: Union[str, int], fallback_index: int = 0) -> Union[str, int]:
    """Resolve 'auto' camera sources cleanly across Linux (/dev/v4l/by-id) and Windows."""
    if source != "auto":
        if isinstance(source, str) and source.isdigit():
            return int(source)
        return source

    if platform.system() == "Linux":
        by_id = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))
        if by_id:
            return os.path.realpath(by_id[0]) if fallback_index == 0 else (
                os.path.realpath(by_id[fallback_index]) if fallback_index < len(by_id) else fallback_index
            )
    return fallback_index


class CameraStreamWorker:
    """Non-blocking background reader keeping only the freshest frame per camera."""

    def __init__(self, config: CameraConfig, fallback_index: int = 0):
        self.config = config
        self.fallback_index = fallback_index
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[Any] = None
        self._picam: Optional[Any] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._seq: int = 0
        self._connected: bool = False

    def start(self) -> None:
        if not self.config.enabled or self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, name=f"cam-{self.config.cam_id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        self._close_device()

    def _open_device(self) -> bool:
        backend = self.config.backend
        src = resolve_camera_source(self.config.source, self.fallback_index)

        if backend == "picamera2":
            return self._open_picamera2(src)

        if backend == "auto" and platform.system() == "Linux" and isinstance(src, int):
            # Try UVC first; fall back to picamera2 only if UVC device absent
            if self._open_opencv(src):
                return True
            return self._open_picamera2(src)

        return self._open_opencv(src)

    def _open_opencv(self, src: Union[str, int]) -> bool:
        api = cv2.CAP_V4L2 if (platform.system() == "Linux" and not str(src).startswith(("rtsp://", "http://"))) else cv2.CAP_ANY
        cap = cv2.VideoCapture(src, api)
        if not cap or not cap.isOpened():
            if cap:
                cap.release()
            return False

        if self.config.fourcc and len(self.config.fourcc) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.config.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.config.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.config.height))
        cap.set(cv2.CAP_PROP_FPS, int(self.config.fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, int(self.config.buffersize))
        self._cap = cap
        self._connected = True
        return True

    def _open_picamera2(self, src: Union[str, int]) -> bool:
        try:
            from picamera2 import Picamera2  # type: ignore
            cam_idx = int(src) if isinstance(src, int) or str(src).isdigit() else 0
            picam = Picamera2(cam_idx)
            cfg = picam.create_preview_configuration(
                main={"size": (int(self.config.width), int(self.config.height)), "format": "BGR888"}
            )
            picam.configure(cfg)
            picam.start()
            self._picam = picam
            self._connected = True
            return True
        except Exception:
            self._picam = None
            return False

    def _close_device(self) -> None:
        self._connected = False
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        if self._picam is not None:
            try:
                self._picam.stop()
            except Exception:
                pass
            self._picam = None

    def _read_once(self) -> Optional[np.ndarray]:
        if self._picam is not None:
            arr = self._picam.capture_array()
            return arr if (arr is not None and arr.size > 0) else None
        if self._cap is not None and self._cap.isOpened():
            ret, frame = self._cap.read()
            if ret and frame is not None and frame.size > 0:
                return frame
        return None

    def _run_loop(self) -> None:
        while self._running:
            if not self._connected:
                if not self._open_device():
                    time.sleep(0.5)
                    continue

            frame = self._read_once()
            if frame is None:
                self._close_device()
                time.sleep(0.25)
                continue

            now = time.monotonic()
            with self._lock:
                self._latest_frame = frame
                self._latest_ts = now
                self._seq += 1

    def read_latest(self) -> CameraFramePacket:
        """Return latest frame packet without blocking."""
        now = time.monotonic()
        with self._lock:
            if self._latest_frame is None:
                return CameraFramePacket(
                    cam_id=self.config.cam_id,
                    role=self.config.role,
                    frame=None,
                    timestamp_mono=0.0,
                    frame_seq=self._seq,
                    connected=self._connected,
                    age_ms=float("inf"),
                )
            age_ms = (now - self._latest_ts) * 1000.0
            is_fresh = age_ms <= self.config.max_frame_age_ms
            return CameraFramePacket(
                cam_id=self.config.cam_id,
                role=self.config.role,
                frame=self._latest_frame.copy() if is_fresh else None,
                timestamp_mono=self._latest_ts,
                frame_seq=self._seq,
                connected=self._connected,
                age_ms=round(age_ms, 2),
            )


class DualCameraCapture:
    """Manages primary (Nadir) and optional secondary (Forward FPV) streams."""

    def __init__(self, primary_cfg: CameraConfig, secondary_cfg: Optional[CameraConfig] = None):
        self.primary = CameraStreamWorker(primary_cfg, fallback_index=0)
        self.secondary = CameraStreamWorker(secondary_cfg, fallback_index=1) if (
            secondary_cfg is not None and secondary_cfg.enabled
        ) else None

    def start(self) -> None:
        self.primary.start()
        if self.secondary is not None:
            self.secondary.start()

    def stop(self) -> None:
        self.primary.stop()
        if self.secondary is not None:
            self.secondary.stop()

    def read_latest(self) -> Tuple[CameraFramePacket, Optional[CameraFramePacket]]:
        p_pkt = self.primary.read_latest()
        s_pkt = self.secondary.read_latest() if self.secondary is not None else None
        return p_pkt, s_pkt

    @staticmethod
    def from_hardware_dict(hw_cfg: Dict[str, Any]) -> "DualCameraCapture":
        """Build DualCameraCapture from configs/hardware.yaml dictionary."""
        cams = hw_cfg.get("cameras", {})
        n_cfg = cams.get("nadir", {})
        f_cfg = cams.get("forward_fpv", {})

        primary = CameraConfig(
            cam_id=n_cfg.get("id", "cam0"),
            role=n_cfg.get("role", "nadir"),
            backend=n_cfg.get("backend", "auto"),
            source=n_cfg.get("source", "auto"),
            fourcc=n_cfg.get("fourcc", "MJPG"),
            buffersize=int(n_cfg.get("buffersize", 1)),
            width=int(n_cfg.get("width", 1280)),
            height=int(n_cfg.get("height", 720)),
            fps=int(n_cfg.get("fps", 15)),
            pitch_deg=float(n_cfg.get("pitch_deg", -90.0)),
            fov_h_deg=float(n_cfg.get("fov_h_deg", 66.0)),
            fov_v_deg=float(n_cfg.get("fov_v_deg", 41.0)),
            run_detection=bool(n_cfg.get("run_detection", True)),
            max_frame_age_ms=float(n_cfg.get("max_frame_age_ms", 200.0)),
            enabled=True,
        )

        secondary = CameraConfig(
            cam_id=f_cfg.get("id", "cam1"),
            role=f_cfg.get("role", "forward"),
            backend=f_cfg.get("backend", "auto"),
            source=f_cfg.get("source", 1),
            fourcc=f_cfg.get("fourcc", "MJPG"),
            buffersize=int(f_cfg.get("buffersize", 1)),
            width=int(f_cfg.get("width", 640)),
            height=int(f_cfg.get("height", 480)),
            fps=int(f_cfg.get("fps", 30)),
            pitch_deg=float(f_cfg.get("pitch_deg", -15.0)),
            fov_h_deg=float(f_cfg.get("fov_h_deg", 110.0)),
            fov_v_deg=float(f_cfg.get("fov_v_deg", 80.0)),
            run_detection=bool(f_cfg.get("run_detection", False)),
            max_frame_age_ms=float(f_cfg.get("max_frame_age_ms", 200.0)),
            enabled=bool(f_cfg.get("capture_enabled", False)),
        )
        return DualCameraCapture(primary, secondary)
