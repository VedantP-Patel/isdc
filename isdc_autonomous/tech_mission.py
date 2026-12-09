"""
Personal Autonomous Technology Mission State Machine (NOT FOR ISDC COMPETITION).
Executes:
1. Precheck & GUIDED takeoff (altitude clamped <= max_altitude_ft)
2. Approach rover solar panel -> Before photo bookmark -> Cleaning pass -> After photo bookmark
3. 50m-radius lawnmower vicinity survey logging detected objects
4. Return-to-Launch (RTL)
"""

from typing import Any, Callable, Dict, List, Optional, Tuple
import math
import time

from isdc_autonomous.arducopter_commander import ArduCopterCommander, AutonomySafetyAbort
from isdc_core.hardware.mavlink_reader import TelemetrySnapshot
from isdc_core.perception.runtime.interfaces import Candidate


def generate_lawnmower_offsets(radius_m: float = 50.0, spacing_m: float = 12.0) -> List[Tuple[float, float]]:
    """Generate a bounded lawnmower survey grid inside a circular radius."""
    pts: List[Tuple[float, float]] = []
    half = float(radius_m) * 0.85
    steps = max(2, int((2.0 * half) / max(4.0, spacing_m)) + 1)
    y_vals = [-half + i * ((2.0 * half) / (steps - 1)) for i in range(steps)]
    for idx, east_m in enumerate(y_vals):
        max_north = math.sqrt(max(0.0, radius_m**2 - east_m**2)) * 0.85
        if idx % 2 == 0:
            pts.append((-max_north, east_m))
            pts.append((max_north, east_m))
        else:
            pts.append((max_north, east_m))
            pts.append((-max_north, east_m))
    return [(round(n, 2), round(e, 2)) for n, e in pts]


class TechMissionRunner:
    """Autonomous Technology (Solar Panel + 50m Vicinity Survey) executor for personal use."""

    def __init__(self, commander: ArduCopterCommander, mission_cfg: Dict[str, Any]):
        self.commander = commander
        self.cfg = mission_cfg
        self.states_visited: List[str] = []

    def run(
        self,
        get_telemetry: Callable[[], TelemetrySnapshot],
        get_candidates: Optional[Callable[[], List[Candidate]]] = None,
        on_bookmark: Optional[Callable[[str, TelemetrySnapshot], None]] = None,
    ) -> Dict[str, Any]:
        self.states_visited.clear()

        def enter(state: str) -> None:
            self.states_visited.append(state)

        enter("PRECHECK")
        if not self.commander.connect():
            raise AutonomySafetyAbort("Failed to connect to Pixhawk 6C Mini.")

        telem = get_telemetry()
        self.commander.check_safety_gates(telem)
        home_lat = telem.gps_lat if telem.gps_lat is not None else 12.8901000
        home_lon = telem.gps_lon if telem.gps_lon is not None else 77.5623000

        enter("TAKEOFF")
        self.commander.set_guided_mode()
        self.commander.arm(True)
        self.commander.takeoff(float(self.cfg.get("takeoff_alt_ft", 15.0)))

        panel_off = self.cfg.get("solar_panel_offset_m", [12.0, 0.0, 6.0])
        p_lat, p_lon = self.commander.offset_lat_lon(home_lat, home_lon, float(panel_off[0]), float(panel_off[1]))

        enter("SOLAR_APPROACH")
        self.commander.goto_global_int(p_lat, p_lon, float(panel_off[2]))

        enter("SOLAR_BEFORE_PHOTO")
        if on_bookmark is not None:
            on_bookmark("solar_before_clean", get_telemetry())

        enter("SOLAR_CLEAN_PASS")
        clean_speed = float(self.cfg.get("clean_pass_speed_m_s", 0.6))
        self.commander.send_velocity_ned(clean_speed, 0.0, 0.0)
        if not self.commander.config.dry_run:
            time.sleep(float(self.cfg.get("clean_duration_s", 5.0)))
        self.commander.send_velocity_ned(0.0, 0.0, 0.0)

        enter("SOLAR_AFTER_PHOTO")
        if on_bookmark is not None:
            on_bookmark("solar_after_clean", get_telemetry())

        enter("VICINITY_50M_SURVEY")
        survey_alt = float(self.cfg.get("survey_alt_ft", 15.0))
        grid = generate_lawnmower_offsets(
            radius_m=float(self.cfg.get("survey_radius_m", 50.0)),
            spacing_m=float(self.cfg.get("survey_grid_spacing_m", 12.0)),
        )
        detected_count = 0
        for n_m, e_m in grid:
            self.commander.check_safety_gates(get_telemetry())
            w_lat, w_lon = self.commander.offset_lat_lon(home_lat, home_lon, n_m, e_m)
            self.commander.goto_global_int(w_lat, w_lon, survey_alt)
            if get_candidates is not None:
                detected_count += len(get_candidates())

        enter("RTL")
        self.commander.rtl()
        enter("COMPLETE")

        return {
            "status": "COMPLETE",
            "dry_run": self.commander.config.dry_run,
            "states_visited": list(self.states_visited),
            "survey_waypoints": len(grid),
            "survey_detections": detected_count,
            "commands_issued": len(self.commander.command_log),
        }
