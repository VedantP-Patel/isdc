"""
Personal Autonomous Science Mission State Machine (NOT FOR ISDC COMPETITION).
Executes:
1. Precheck & GUIDED takeoff (altitude clamped <= max_altitude_ft)
2. 3-Zone navigation at judge/config altitudes (10, 15, 20 ft)
3. Atmospheric ESP sample logging (>= 2 readings/zone) + Nadir high-res bookmarks
4. Visual centering nudge & AA-battery servo release at target zone
5. Return-to-Launch (RTL) & 15-min presentation export
"""

from typing import Any, Callable, Dict, List, Optional
import time

from isdc_autonomous.arducopter_commander import ArduCopterCommander, AutonomySafetyAbort
from isdc_core.hardware.esp_bridge import ESPSensorSnapshot
from isdc_core.hardware.mavlink_reader import TelemetrySnapshot
from isdc_core.perception.runtime.interfaces import Candidate


class ScienceMissionRunner:
    """Autonomous Science Mission executor for personal R&D / SITL validation."""

    def __init__(
        self,
        commander: ArduCopterCommander,
        mission_cfg: Dict[str, Any],
    ):
        self.commander = commander
        self.cfg = mission_cfg
        self.states_visited: List[str] = []
        self.zone_records: List[Dict[str, Any]] = []

    @staticmethod
    def compute_centering_velocity(
        candidate: Optional[Candidate],
        frame_w: int = 640,
        frame_h: int = 480,
        gain: float = 0.8,
    ) -> tuple[float, float]:
        """Compute bounded NED horizontal velocity (vx_north, vy_east) to center a nadir target."""
        if candidate is None or frame_w <= 0 or frame_h <= 0:
            return (0.0, 0.0)
        cx = (candidate.box_xyxy[0] + candidate.box_xyxy[2]) / 2.0
        cy = (candidate.box_xyxy[1] + candidate.box_xyxy[3]) / 2.0
        err_x = (cx - frame_w / 2.0) / (frame_w / 2.0)  # +right
        err_y = (cy - frame_h / 2.0) / (frame_h / 2.0)  # +down -> -north
        vx = max(-1.0, min(1.0, -err_y * gain))
        vy = max(-1.0, min(1.0, err_x * gain))
        return (round(vx, 3), round(vy, 3))

    def run(
        self,
        get_telemetry: Callable[[], TelemetrySnapshot],
        get_esp: Callable[[], ESPSensorSnapshot],
        get_candidates: Optional[Callable[[], List[Candidate]]] = None,
        on_zone_bookmark: Optional[Callable[[str, TelemetrySnapshot, ESPSensorSnapshot], None]] = None,
    ) -> Dict[str, Any]:
        """Execute autonomous Science Mission end-to-end (honors dry_run & RC yield)."""
        self.states_visited.clear()
        self.zone_records.clear()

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

        zones = self.cfg.get("zone_waypoints_local_m", [[10.0, 0.0, 10.0], [20.0, 10.0, 15.0], [10.0, 20.0, 20.0]])
        min_samples = int(self.cfg.get("min_samples_per_zone", 2))

        for idx, z in enumerate(zones, start=1):
            telem = get_telemetry()
            self.commander.check_safety_gates(telem)

            north_m, east_m, target_alt_ft = float(z[0]), float(z[1]), float(z[2])
            z_lat, z_lon = self.commander.offset_lat_lon(home_lat, home_lon, north_m, east_m)

            enter(f"ZONE_{idx}_NAV")
            self.commander.goto_global_int(z_lat, z_lon, target_alt_ft)
            if not self.commander.config.dry_run:
                time.sleep(float(self.cfg.get("hover_sample_seconds", 4.0)))

            enter(f"ZONE_{idx}_SAMPLE")
            samples: List[Dict[str, Any]] = []
            for _ in range(min_samples):
                esp = get_esp()
                samples.append(esp.to_metadata_dict())
            if on_zone_bookmark is not None:
                on_zone_bookmark(f"science_zone_{idx}", get_telemetry(), get_esp())
            self.zone_records.append({
                "zone": idx,
                "target_lat": z_lat,
                "target_lon": z_lon,
                "alt_ft": self.commander.clamp_altitude_ft(target_alt_ft),
                "samples": samples,
            })

        enter("DROP_CENTERING")
        cands = get_candidates() if get_candidates is not None else []
        top_cand = cands[0] if cands else None
        vx, vy = self.compute_centering_velocity(top_cand)
        self.commander.send_velocity_ned(vx, vy, 0.0)

        enter("SENSOR_DEPLOY")
        drop_alt = float(self.cfg.get("drop_hover_alt_ft", 6.0))
        last_z = self.zone_records[-1]
        self.commander.goto_global_int(last_z["target_lat"], last_z["target_lon"], drop_alt)
        self.commander.trigger_servo(
            channel=int(self.cfg.get("servo_channel", 9)),
            pwm=int(self.cfg.get("servo_release_pwm", 2000)),
        )

        enter("RTL")
        self.commander.rtl()
        enter("COMPLETE")

        return {
            "status": "COMPLETE",
            "dry_run": self.commander.config.dry_run,
            "states_visited": list(self.states_visited),
            "zones_sampled": len(self.zone_records),
            "commands_issued": len(self.commander.command_log),
        }
