"""
ArduCopter GUIDED MAVLink Commander for Personal Autonomous Flights (NOT FOR ISDC).
Enforces:
1. Explicit opt-in gate (allow_fc_actuation=True and confirmed_not_isdc=True) unless dry_run=True.
2. Hard altitude ceiling clamp (<= max_altitude_ft, default 22.0 ft).
3. Continuous RC-override yield if human pilot switches flight mode out of GUIDED.
4. Auto-cell 4S/6S LiPo low-battery RTL safety check.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import math
import time

from isdc_core.hardware.battery import BatteryMonitor
from isdc_core.hardware.mavlink_reader import TelemetrySnapshot

FEET_TO_METERS = 0.3048


class AutonomySafetyAbort(RuntimeError):
    """Raised when autonomy must yield immediately (RC override, low battery, or gate blocked)."""


@dataclass
class AutonomySafetyConfig:
    """Safety interlocks for personal autonomous missions."""
    allow_fc_actuation: bool = False
    confirmed_not_isdc: bool = False
    dry_run: bool = True
    max_altitude_ft: float = 22.0
    yield_on_rc_mode_change: bool = True
    battery_cells: Any = "auto"
    battery_rtl_per_cell_v: float = 3.45
    connection_string: str = "udpin:127.0.0.1:14550"
    baud: int = 921600


class ArduCopterCommander:
    """Bounded MAVLink GUIDED commander with strict safety interlocks."""

    def __init__(self, config: AutonomySafetyConfig):
        self.config = config
        self._conn: Optional[Any] = None
        self._guided_engaged: bool = False
        self.command_log: List[Dict[str, Any]] = []
        self.battery_monitor = BatteryMonitor(
            configured_cells=config.battery_cells,
            rtl_per_cell_v=config.battery_rtl_per_cell_v,
        )

    def _assert_actuation_permitted(self, action: str) -> None:
        if self.config.dry_run:
            return
        if not (self.config.allow_fc_actuation and self.config.confirmed_not_isdc):
            raise AutonomySafetyAbort(
                f"Blocked '{action}': set allow_fc_actuation=True and --confirm-not-isdc-competition."
            )

    def clamp_altitude_ft(self, requested_ft: float) -> float:
        """Clamp requested altitude to [0.5, max_altitude_ft]."""
        return max(0.5, min(float(requested_ft), float(self.config.max_altitude_ft)))

    def connect(self) -> bool:
        if self.config.dry_run:
            self.command_log.append({"action": "connect", "target": self.config.connection_string, "dry_run": True})
            return True
        self._assert_actuation_permitted("connect")
        from pymavlink import mavutil  # type: ignore
        self._conn = mavutil.mavlink_connection(
            self.config.connection_string, baud=self.config.baud, dialect="ardupilotmega"
        )
        hb = self._conn.wait_heartbeat(timeout=5.0)
        return hb is not None

    def check_safety_gates(self, snapshot: TelemetrySnapshot) -> None:
        """Yield immediately on RC mode switch or low 4S/6S battery voltage."""
        if (
            self._guided_engaged
            and self.config.yield_on_rc_mode_change
            and snapshot.telemetry_source == "mavlink_live"
            and snapshot.flight_mode not in ("GUIDED", "UNKNOWN")
        ):
            self._guided_engaged = False
            raise AutonomySafetyAbort(f"Pilot took control (mode={snapshot.flight_mode}); autonomy yielded.")

        if snapshot.battery_voltage_v is not None:
            bstat = self.battery_monitor.evaluate(snapshot.battery_voltage_v, snapshot.battery_remaining_pct)
            if bstat.state in ("RTL", "CRITICAL"):
                self.rtl()
                raise AutonomySafetyAbort(
                    f"Low battery {bstat.voltage_v}V ({bstat.per_cell_v}V/cell, {bstat.cells}S); triggered RTL."
                )

    def set_guided_mode(self) -> None:
        self._assert_actuation_permitted("set_mode_GUIDED")
        self._guided_engaged = True
        self.command_log.append({"action": "set_mode", "mode": "GUIDED"})
        if not self.config.dry_run and self._conn is not None:
            mapping = self._conn.mode_mapping()
            if "GUIDED" in mapping:
                self._conn.set_mode(mapping["GUIDED"])

    def arm(self, arm_flag: bool = True) -> None:
        self._assert_actuation_permitted("arm" if arm_flag else "disarm")
        self.command_log.append({"action": "arm", "armed": arm_flag})
        if not self.config.dry_run and self._conn is not None:
            from pymavlink import mavutil  # type: ignore
            self._conn.mav.command_long_send(
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,
                1 if arm_flag else 0,
                0, 0, 0, 0, 0, 0,
            )

    def takeoff(self, altitude_ft: float) -> float:
        safe_ft = self.clamp_altitude_ft(altitude_ft)
        alt_m = round(safe_ft * FEET_TO_METERS, 3)
        self._assert_actuation_permitted("takeoff")
        self.command_log.append({"action": "takeoff", "alt_ft": safe_ft, "alt_m": alt_m})
        if not self.config.dry_run and self._conn is not None:
            from pymavlink import mavutil  # type: ignore
            self._conn.mav.command_long_send(
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
                0,
                0, 0, 0, 0, 0, 0, alt_m,
            )
        return safe_ft

    @staticmethod
    def offset_lat_lon(home_lat: float, home_lon: float, north_m: float, east_m: float) -> Tuple[float, float]:
        dlat = north_m / 111139.0
        dlon = east_m / (111139.0 * max(0.1, math.cos(math.radians(home_lat))))
        return round(home_lat + dlat, 7), round(home_lon + dlon, 7)

    def goto_global_int(self, lat_deg: float, lon_deg: float, altitude_ft: float) -> float:
        safe_ft = self.clamp_altitude_ft(altitude_ft)
        alt_m = round(safe_ft * FEET_TO_METERS, 3)
        self._assert_actuation_permitted("goto_global_int")
        self.command_log.append({
            "action": "goto_global_int",
            "lat": lat_deg,
            "lon": lon_deg,
            "alt_ft": safe_ft,
            "alt_m": alt_m,
        })
        if not self.config.dry_run and self._conn is not None:
            from pymavlink import mavutil  # type: ignore
            type_mask = 0b0000111111111000  # Enable lat, lon, alt only
            self._conn.mav.set_position_target_global_int_send(
                int(time.time() * 1000) & 0xFFFFFFFF,
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                type_mask,
                int(lat_deg * 1e7),
                int(lon_deg * 1e7),
                alt_m,
                0, 0, 0, 0, 0, 0, 0, 0,
            )
        return safe_ft

    def send_velocity_ned(self, vx_m_s: float, vy_m_s: float, vz_m_s: float = 0.0) -> None:
        self._assert_actuation_permitted("send_velocity_ned")
        vx = max(-2.0, min(2.0, float(vx_m_s)))
        vy = max(-2.0, min(2.0, float(vy_m_s)))
        vz = max(-1.0, min(1.0, float(vz_m_s)))
        self.command_log.append({"action": "velocity_ned", "vx": vx, "vy": vy, "vz": vz})
        if not self.config.dry_run and self._conn is not None:
            from pymavlink import mavutil  # type: ignore
            type_mask = 0b0000111111000111  # Enable vx, vy, vz only
            self._conn.mav.set_position_target_local_ned_send(
                int(time.time() * 1000) & 0xFFFFFFFF,
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                type_mask,
                0, 0, 0,
                vx, vy, vz,
                0, 0, 0, 0, 0,
            )

    def trigger_servo(self, channel: int = 9, pwm: int = 2000) -> None:
        self._assert_actuation_permitted("trigger_servo")
        self.command_log.append({"action": "set_servo", "channel": channel, "pwm": pwm})
        if not self.config.dry_run and self._conn is not None:
            from pymavlink import mavutil  # type: ignore
            self._conn.mav.command_long_send(
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_CMD_DO_SET_SERVO,
                0,
                float(channel),
                float(pwm),
                0, 0, 0, 0, 0,
            )

    def rtl(self) -> None:
        self._assert_actuation_permitted("rtl")
        self._guided_engaged = False
        self.command_log.append({"action": "set_mode", "mode": "RTL"})
        if not self.config.dry_run and self._conn is not None:
            mapping = self._conn.mode_mapping()
            if "RTL" in mapping:
                self._conn.set_mode(mapping["RTL"])

    def land(self) -> None:
        self._assert_actuation_permitted("land")
        self._guided_engaged = False
        self.command_log.append({"action": "set_mode", "mode": "LAND"})
        if not self.config.dry_run and self._conn is not None:
            mapping = self._conn.mode_mapping()
            if "LAND" in mapping:
                self._conn.set_mode(mapping["LAND"])

    def close(self) -> None:
        self._guided_engaged = False
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
