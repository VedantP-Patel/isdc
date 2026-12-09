#!/usr/bin/env python3
"""
Personal Autonomous Mission Runner (isdc_autonomous/ — NOT FOR ISDC 2027 COMPETITION).
Requires --confirm-not-isdc-competition to start. Defaults to --dry-run unless
--live-actuation is passed AND configs/autonomous_personal.yaml has allow_fc_actuation: true.
"""

import argparse
import os
import sys
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdc_autonomous.arducopter_commander import ArduCopterCommander, AutonomySafetyConfig
from isdc_autonomous.science_mission import ScienceMissionRunner
from isdc_autonomous.tech_mission import TechMissionRunner
from isdc_core.hardware import ESPSensorBridge, MAVLinkTelemetryReader, MockTelemetryProvider


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Personal Autonomous Mission Runner (NOT FOR ISDC).")
    parser.add_argument("--mission", required=True, choices=["science", "tech"])
    parser.add_argument(
        "--confirm-not-isdc-competition",
        action="store_true",
        help="Required confirmation that this autonomous run is for personal/SITL use only, NOT ISDC 2027.",
    )
    parser.add_argument("--dry-run", action="store_true", default=True, help="Log planned MAVLink commands only (default)")
    parser.add_argument("--live-actuation", action="store_true", help="Send real MAVLink commands (requires config opt-in)")
    parser.add_argument("--hw-config", default="configs/hardware.yaml")
    parser.add_argument("--auto-config", default="configs/autonomous_personal.yaml")
    args = parser.parse_args()

    if not args.confirm_not_isdc_competition:
        print("[BLOCKED] Official ISDC 2027 prohibits autonomous flight (Rulebook Preface, p. 2).")
        print("Pass --confirm-not-isdc-competition ONLY for personal R&D / SITL flights.")
        sys.exit(2)

    hw_cfg = load_yaml(args.hw_config)
    auto_cfg = load_yaml(args.auto_config)
    safety = auto_cfg.get("safety", {})
    is_dry = not args.live_actuation

    safety_cfg = AutonomySafetyConfig(
        allow_fc_actuation=bool(safety.get("allow_fc_actuation", False)),
        confirmed_not_isdc=True,
        dry_run=is_dry,
        max_altitude_ft=float(safety.get("max_altitude_ft", 22.0)),
        yield_on_rc_mode_change=bool(safety.get("yield_on_rc_mode_change", True)),
        battery_cells=hw_cfg.get("power", {}).get("battery_cells", "auto"),
        battery_rtl_per_cell_v=float(safety.get("battery_rtl_per_cell_v", 3.45)),
        connection_string=hw_cfg.get("pixhawk_mavlink", {}).get("connection_string", "udpin:127.0.0.1:14550"),
        baud=int(hw_cfg.get("pixhawk_mavlink", {}).get("baud", 921600)),
    )

    commander = ArduCopterCommander(safety_cfg)
    telem_provider = MockTelemetryProvider() if is_dry else MAVLinkTelemetryReader(
        connection_string=safety_cfg.connection_string, baud=safety_cfg.baud
    )
    esp_bridge = ESPSensorBridge()
    if is_dry:
        esp_bridge.inject_json_line('{"temp_c": 29.5, "humidity_pct": 44.0, "pressure_hpa": 912.0, "kill_switch_state": "ARMED_OK"}')
    else:
        telem_provider.start()
        esp_bridge.start()

    try:
        if args.mission == "science":
            runner = ScienceMissionRunner(commander, auto_cfg.get("science_mission", {}))
            summary = runner.run(telem_provider.get_snapshot, esp_bridge.get_snapshot)
        else:
            runner = TechMissionRunner(commander, auto_cfg.get("tech_mission", {}))
            summary = runner.run(telem_provider.get_snapshot)

        print("[OK] Autonomous mission finished:")
        print(summary)
    finally:
        telem_provider.stop()
        esp_bridge.stop()
        commander.close()


if __name__ == "__main__":
    main()
