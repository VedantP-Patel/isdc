"""
Strictly Read-Only ArduCopter MAVLink Telemetry Reader for ISDC 2027.
Receives HEARTBEAT, GLOBAL_POSITION_INT, DISTANCE_SENSOR, ATTITUDE, VFR_HUD,
SYS_STATUS, and GPS_RAW_INT using recv_match() only.
Zero commands, parameters, or actuation packets are ever transmitted here.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Union
import glob
import math
import platform
import threading
import time

from isdc_core.hardware.battery import BatteryMonitor, BatteryStatus

METERS_TO_FEET = 3.280839895013123

ARDUPILOT_COPTER_MODES: Dict[int, str] = {
    0: "STABILIZE",
    1: "ACRO",
    2: "ALT_HOLD",
    3: "AUTO",
    4: "GUIDED",
    5: "LOITER",
    6: "RTL",
    7: "CIRCLE",
    9: "TOUCHDOWN",
    16: "POSHOLD",
    17: "BRAKE",
}


@dataclass
class TelemetrySnapshot:
    """Thread-safe snapshot of latest Pixhawk 6C Mini telemetry."""
    connected: bool = False
    telemetry_source: str = "disconnected"  # "mavlink_live" | "mock" | "stale" | "disconnected"
    flight_mode: str = "UNKNOWN"
    armed: bool = False
    agl_altitude_ft: float = 0.0
    agl_source: str = "none"  # "rangefinder" | "relative_alt" | "mock"
    rangefinder_alt_ft: Optional[float] = None
    baro_rel_alt_ft: Optional[float] = None
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    gps_fix_type: int = 0
    satellites_visible: int = 0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    groundspeed_m_s: float = 0.0
    battery_voltage_v: Optional[float] = None
    battery_cells: Optional[int] = None
    battery_remaining_pct: Optional[int] = None
    battery_state: str = "UNKNOWN"
    last_update_mono: float = 0.0


def parse_mavlink_message(
    msg: Any,
    snapshot: TelemetrySnapshot,
    battery_monitor: Optional[BatteryMonitor] = None,
    preferred_agl_source: str = "auto",
    now_mono: Optional[float] = None,
) -> TelemetrySnapshot:
    """
    Pure update function applying a single MAVLink message onto a TelemetrySnapshot.
    Works with real pymavlink objects or lightweight mock objects in tests.
    """
    ts = now_mono if now_mono is not None else time.monotonic()
    mtype = msg.get_type() if hasattr(msg, "get_type") else getattr(msg, "msg_type", "")
    updated = replace(snapshot, connected=True, telemetry_source="mavlink_live", last_update_mono=ts)

    if mtype == "HEARTBEAT":
        custom_mode = int(getattr(msg, "custom_mode", -1))
        base_mode = int(getattr(msg, "base_mode", 0))
        updated.flight_mode = ARDUPILOT_COPTER_MODES.get(custom_mode, f"MODE_{custom_mode}")
        updated.armed = bool(base_mode & 128)  # MAV_MODE_FLAG_SAFETY_ARMED

    elif mtype == "GLOBAL_POSITION_INT":
        lat_raw = int(getattr(msg, "lat", 0))
        lon_raw = int(getattr(msg, "lon", 0))
        rel_alt_mm = int(getattr(msg, "relative_alt", 0))
        hdg_cdeg = int(getattr(msg, "hdg", 65535))

        if lat_raw != 0 or lon_raw != 0:
            updated.gps_lat = round(lat_raw / 1e7, 7)
            updated.gps_lon = round(lon_raw / 1e7, 7)

        rel_ft = max(0.0, (rel_alt_mm / 1000.0) * METERS_TO_FEET)
        updated.baro_rel_alt_ft = round(rel_ft, 2)
        if hdg_cdeg != 65535:
            updated.yaw_deg = round((hdg_cdeg / 100.0) % 360.0, 2)

        if preferred_agl_source == "relative_alt" or (
            preferred_agl_source == "auto" and updated.rangefinder_alt_ft is None
        ):
            updated.agl_altitude_ft = updated.baro_rel_alt_ft
            updated.agl_source = "relative_alt"

    elif mtype == "DISTANCE_SENSOR":
        dist_cm = int(getattr(msg, "current_distance", 0))
        min_cm = int(getattr(msg, "min_distance", 0))
        max_cm = int(getattr(msg, "max_distance", 10000))
        orientation = int(getattr(msg, "orientation", 25))
        # Downward orientation is 25 (MAV_SENSOR_ROTATION_PITCH_270)
        if orientation == 25 and min_cm <= dist_cm <= max_cm and dist_cm > 0:
            rng_ft = round((dist_cm / 100.0) * METERS_TO_FEET, 2)
            updated.rangefinder_alt_ft = rng_ft
            if preferred_agl_source in ("auto", "rangefinder"):
                updated.agl_altitude_ft = rng_ft
                updated.agl_source = "rangefinder"

    elif mtype == "ATTITUDE":
        updated.roll_deg = round(math.degrees(float(getattr(msg, "roll", 0.0))), 2)
        updated.pitch_deg = round(math.degrees(float(getattr(msg, "pitch", 0.0))), 2)
        yaw_deg = math.degrees(float(getattr(msg, "yaw", 0.0))) % 360.0
        updated.yaw_deg = round(yaw_deg, 2)

    elif mtype == "VFR_HUD":
        updated.groundspeed_m_s = round(float(getattr(msg, "groundspeed", 0.0)), 2)

    elif mtype == "GPS_RAW_INT":
        updated.gps_fix_type = int(getattr(msg, "fix_type", 0))
        updated.satellites_visible = int(getattr(msg, "satellites_visible", 0))

    elif mtype == "SYS_STATUS":
        mv = int(getattr(msg, "voltage_battery", 65535))
        rem = int(getattr(msg, "battery_remaining", -1))
        if mv not in (0, 65535):
            volts = mv / 1000.0
            rem_val = rem if rem >= 0 else None
            mon = battery_monitor or BatteryMonitor()
            status: BatteryStatus = mon.evaluate(volts, rem_val)
            updated.battery_voltage_v = status.voltage_v
            updated.battery_cells = status.cells
            updated.battery_remaining_pct = status.remaining_pct
            updated.battery_state = status.state

    return updated


def discover_mavlink_candidates() -> List[str]:
    """Candidate serial / UDP endpoints for Pixhawk 6C Mini across RPi 4B/5, Windows, and SITL."""
    candidates: List[str] = []
    if platform.system() == "Linux":
        for fixed in ("/dev/ttyAMA0", "/dev/serial0", "/dev/ttyACM0"):
            if glob.glob(fixed):
                candidates.append(fixed)
        candidates.extend(sorted(glob.glob("/dev/serial/by-id/*")))
    else:
        try:
            from serial.tools import list_ports  # type: ignore
            for p in list_ports.comports():
                candidates.append(p.device)
        except Exception:
            pass
    candidates.append("udpin:127.0.0.1:14550")
    return candidates


class MAVLinkTelemetryReader:
    """Read-only background MAVLink subscriber for Pixhawk 6C Mini (ArduCopter)."""

    LISTEN_TYPES = (
        "HEARTBEAT",
        "GLOBAL_POSITION_INT",
        "DISTANCE_SENSOR",
        "ATTITUDE",
        "VFR_HUD",
        "GPS_RAW_INT",
        "SYS_STATUS",
    )

    def __init__(
        self,
        connection_string: str = "auto",
        baud: int = 921600,
        agl_source: str = "auto",
        stale_timeout_ms: float = 1500.0,
        battery_monitor: Optional[BatteryMonitor] = None,
    ):
        self.connection_string = connection_string
        self.baud = baud
        self.agl_source = agl_source
        self.stale_timeout_ms = stale_timeout_ms
        self.battery_monitor = battery_monitor or BatteryMonitor()

        self._lock = threading.Lock()
        self._snapshot = TelemetrySnapshot()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._conn: Optional[Any] = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, name="mavlink-ro", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _connect_once(self) -> Optional[Any]:
        try:
            from pymavlink import mavutil  # type: ignore
        except ImportError:
            return None

        endpoints = discover_mavlink_candidates() if self.connection_string == "auto" else [self.connection_string]
        for ep in endpoints:
            try:
                conn = mavutil.mavlink_connection(ep, baud=self.baud, dialect="ardupilotmega")
                hb = conn.wait_heartbeat(timeout=2.0)
                if hb is not None:
                    with self._lock:
                        self._snapshot = parse_mavlink_message(
                            hb, self._snapshot, self.battery_monitor, self.agl_source
                        )
                    return conn
                conn.close()
            except Exception:
                continue
        return None

    def _run_loop(self) -> None:
        while self._running:
            if self._conn is None:
                self._conn = self._connect_once()
                if self._conn is None:
                    time.sleep(0.75)
                    continue

            try:
                msg = self._conn.recv_match(type=list(self.LISTEN_TYPES), blocking=True, timeout=0.5)
                if msg is not None:
                    with self._lock:
                        self._snapshot = parse_mavlink_message(
                            msg, self._snapshot, self.battery_monitor, self.agl_source
                        )
            except Exception:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
                time.sleep(0.5)

    def get_snapshot(self) -> TelemetrySnapshot:
        """Return latest telemetry snapshot with staleness status applied."""
        now = time.monotonic()
        with self._lock:
            snap = replace(self._snapshot)
        if snap.connected and (now - snap.last_update_mono) * 1000.0 > self.stale_timeout_ms:
            snap.telemetry_source = "stale"
        return snap


class MockTelemetryProvider:
    """Offline telemetry simulator for Windows bench testing without Pixhawk plugged in."""

    def __init__(
        self,
        initial_alt_ft: float = 15.0,
        gps_lat: float = 12.8901000,
        gps_lon: float = 77.5623000,
        battery_voltage_v: float = 15.4,
        battery_cells: Union[str, int] = "auto",
    ):
        self.alt_ft = initial_alt_ft
        self.gps_lat = gps_lat
        self.gps_lon = gps_lon
        self.yaw_deg = 0.0
        self.battery_voltage_v = battery_voltage_v
        self.battery_monitor = BatteryMonitor(configured_cells=battery_cells)

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def adjust_altitude(self, delta_ft: float) -> float:
        self.alt_ft = max(0.0, min(32.0, self.alt_ft + delta_ft))
        return self.alt_ft

    def get_snapshot(self) -> TelemetrySnapshot:
        bstat = self.battery_monitor.evaluate(self.battery_voltage_v, remaining_pct=82)
        return TelemetrySnapshot(
            connected=True,
            telemetry_source="mock",
            flight_mode="LOITER",
            armed=True,
            agl_altitude_ft=round(self.alt_ft, 2),
            agl_source="mock",
            rangefinder_alt_ft=round(self.alt_ft, 2),
            baro_rel_alt_ft=round(self.alt_ft, 2),
            gps_lat=self.gps_lat,
            gps_lon=self.gps_lon,
            gps_fix_type=3,
            satellites_visible=14,
            roll_deg=0.0,
            pitch_deg=0.0,
            yaw_deg=self.yaw_deg,
            groundspeed_m_s=1.2,
            battery_voltage_v=bstat.voltage_v,
            battery_cells=bstat.cells,
            battery_remaining_pct=bstat.remaining_pct,
            battery_state=bstat.state,
            last_update_mono=time.monotonic(),
        )
