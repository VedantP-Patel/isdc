"""
Strictly Read-Only ESP LoRa Sensor & Kill-Switch Status Bridge for ISDC 2027.
Supports newline-delimited JSON packets over USB-Serial / UART or UDP.
Note: Kill switch remains hardware-independent; this bridge only displays status
and logs atmospheric science telemetry (temp, humidity, pressure, lidar).
"""

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional
import glob
import json
import platform
import socket
import threading
import time


@dataclass
class ESPSensorSnapshot:
    """Latest telemetry snapshot received from ESP32/ESP8266 LoRa node."""
    connected: bool = False
    stale: bool = True
    temp_c: Optional[float] = None
    humidity_pct: Optional[float] = None
    pressure_hpa: Optional[float] = None
    lidar_alt_m: Optional[float] = None
    kill_switch_state: str = "UNKNOWN"  # "ARMED_OK" | "TRIGGERED" | "UNKNOWN"
    lora_rssi: Optional[int] = None
    payload_state: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    last_update_mono: float = 0.0

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Compact dictionary suitable for FrameMetadata.esp_sensors and logs."""
        out: Dict[str, Any] = {
            "connected": self.connected,
            "stale": self.stale,
            "kill_switch_state": self.kill_switch_state,
        }
        if self.temp_c is not None:
            out["temp_c"] = self.temp_c
        if self.humidity_pct is not None:
            out["humidity_pct"] = self.humidity_pct
        if self.pressure_hpa is not None:
            out["pressure_hpa"] = self.pressure_hpa
        if self.lidar_alt_m is not None:
            out["lidar_alt_m"] = self.lidar_alt_m
        if self.lora_rssi is not None:
            out["lora_rssi"] = self.lora_rssi
        if self.payload_state is not None:
            out["payload_state"] = self.payload_state
        return out


def parse_esp_json_line(
    line: str,
    previous: Optional[ESPSensorSnapshot] = None,
    now_mono: Optional[float] = None,
) -> Optional[ESPSensorSnapshot]:
    """Parse one JSON line from ESP serial/UDP stream safely."""
    text = line.strip()
    if not text or not text.startswith("{"):
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    ts = now_mono if now_mono is not None else time.monotonic()
    base = replace(previous) if previous is not None else ESPSensorSnapshot()
    base.connected = True
    base.stale = False
    base.last_update_mono = ts
    base.raw = payload

    if "temp_c" in payload and payload["temp_c"] is not None:
        base.temp_c = float(payload["temp_c"])
    if "humidity_pct" in payload and payload["humidity_pct"] is not None:
        base.humidity_pct = float(payload["humidity_pct"])
    if "pressure_hpa" in payload and payload["pressure_hpa"] is not None:
        base.pressure_hpa = float(payload["pressure_hpa"])
    if "lidar_alt_m" in payload and payload["lidar_alt_m"] is not None:
        base.lidar_alt_m = float(payload["lidar_alt_m"])
    if "lora_rssi" in payload and payload["lora_rssi"] is not None:
        base.lora_rssi = int(payload["lora_rssi"])
    if "kill_switch_state" in payload and payload["kill_switch_state"] is not None:
        base.kill_switch_state = str(payload["kill_switch_state"])
    elif "kill" in payload:
        base.kill_switch_state = "TRIGGERED" if bool(payload["kill"]) else "ARMED_OK"
    if "payload_state" in payload and payload["payload_state"] is not None:
        base.payload_state = str(payload["payload_state"])

    return base


def discover_esp_serial_ports() -> List[str]:
    """Discover likely ESP USB-Serial ports without colliding with Pixhawk ACM if separate."""
    if platform.system() == "Linux":
        ports = sorted(glob.glob("/dev/serial/by-id/*"))
        ports.extend(sorted(glob.glob("/dev/ttyUSB*")))
        return ports
    try:
        from serial.tools import list_ports  # type: ignore
        return [p.device for p in list_ports.comports()]
    except Exception:
        return []


class ESPSensorBridge:
    """Non-blocking read-only listener for ESP LoRa sensors over Serial or UDP."""

    def __init__(
        self,
        transport: str = "auto",
        port: str = "auto",
        baud: int = 115200,
        udp_host: str = "0.0.0.0",
        udp_port: int = 14560,
        stale_timeout_ms: float = 2000.0,
        lora_band: str = "IN865_OR_433_TBD",
    ):
        self.transport = transport
        self.port = port
        self.baud = baud
        self.udp_host = udp_host
        self.udp_port = udp_port
        self.stale_timeout_ms = stale_timeout_ms
        self.lora_band = lora_band

        self._lock = threading.Lock()
        self._snapshot = ESPSensorSnapshot()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        if "915" in str(lora_band):
            print("[WARN] 915 MHz is NOT license-exempt in India (WPC/DoT). Use IN865 (865-868 MHz) or 433 MHz.")

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        target = self._run_udp if self.transport == "udp" else self._run_serial_or_udp
        self._thread = threading.Thread(target=target, name="esp-bridge-ro", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def inject_json_line(self, line: str) -> bool:
        """Allow deterministic testing or external feed injection."""
        with self._lock:
            parsed = parse_esp_json_line(line, self._snapshot)
            if parsed is not None:
                self._snapshot = parsed
                return True
        return False

    def _run_udp(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.5)
        try:
            sock.bind((self.udp_host, int(self.udp_port)))
        except OSError:
            sock.close()
            return

        try:
            while self._running:
                try:
                    data, _ = sock.recvfrom(2048)
                    self.inject_json_line(data.decode("utf-8", errors="ignore"))
                except socket.timeout:
                    continue
                except OSError:
                    break
        finally:
            sock.close()

    def _run_serial_or_udp(self) -> None:
        try:
            import serial  # type: ignore
        except ImportError:
            if self.transport == "auto":
                self._run_udp()
            return

        while self._running:
            ports = discover_esp_serial_ports() if self.port == "auto" else [self.port]
            if not ports:
                if self.transport == "auto":
                    # Try UDP briefly if no serial ESP is attached
                    self._run_udp()
                    return
                time.sleep(1.0)
                continue

            opened = False
            for dev in ports:
                try:
                    with serial.Serial(dev, baudrate=int(self.baud), timeout=0.5) as ser:
                        opened = True
                        while self._running:
                            raw_bytes = ser.readline()
                            if raw_bytes:
                                self.inject_json_line(raw_bytes.decode("utf-8", errors="ignore"))
                except Exception:
                    continue
            if not opened:
                time.sleep(1.0)

    def get_snapshot(self) -> ESPSensorSnapshot:
        now = time.monotonic()
        with self._lock:
            snap = replace(self._snapshot)
        if snap.connected and (now - snap.last_update_mono) * 1000.0 > self.stale_timeout_ms:
            snap.stale = True
        return snap
