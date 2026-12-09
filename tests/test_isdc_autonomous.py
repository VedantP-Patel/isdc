"""
Unit tests for isolated Personal Autonomous Mode (isdc_autonomous/).
Verifies opt-in actuation lock, altitude ceiling clamp, RC-override yield,
4S/6S low-battery RTL, and dry-run Science & Tech state machine execution.
"""

import pytest

from isdc_autonomous.arducopter_commander import (
    ArduCopterCommander,
    AutonomySafetyAbort,
    AutonomySafetyConfig,
)
from isdc_autonomous.science_mission import ScienceMissionRunner
from isdc_autonomous.tech_mission import TechMissionRunner
from isdc_core.hardware.esp_bridge import ESPSensorSnapshot
from isdc_core.hardware.mavlink_reader import MockTelemetryProvider, TelemetrySnapshot
from isdc_core.perception.runtime.interfaces import Candidate


def test_live_actuation_blocked_without_explicit_opt_in():
    cfg = AutonomySafetyConfig(allow_fc_actuation=False, confirmed_not_isdc=True, dry_run=False)
    cmd = ArduCopterCommander(cfg)
    with pytest.raises(AutonomySafetyAbort):
        cmd.arm(True)


def test_altitude_clamp_enforced():
    cmd = ArduCopterCommander(AutonomySafetyConfig(max_altitude_ft=22.0, dry_run=True))
    clamped = cmd.takeoff(35.0)
    assert clamped == 22.0
    clamped_wp = cmd.goto_global_int(12.89, 77.56, 40.0)
    assert clamped_wp == 22.0


def test_rc_mode_override_yields_immediately():
    cmd = ArduCopterCommander(AutonomySafetyConfig(yield_on_rc_mode_change=True, dry_run=True))
    cmd.set_guided_mode()
    pilot_override = TelemetrySnapshot(
        connected=True,
        telemetry_source="mavlink_live",
        flight_mode="LOITER",
        battery_voltage_v=15.4,
    )
    with pytest.raises(AutonomySafetyAbort, match="Pilot took control"):
        cmd.check_safety_gates(pilot_override)


def test_low_battery_6s_triggers_rtl():
    cmd = ArduCopterCommander(AutonomySafetyConfig(battery_cells="auto", battery_rtl_per_cell_v=3.45, dry_run=True))
    cmd.check_safety_gates(TelemetrySnapshot(connected=True, telemetry_source="mavlink_live", flight_mode="GUIDED", battery_voltage_v=23.5))
    low_6s = TelemetrySnapshot(connected=True, telemetry_source="mavlink_live", flight_mode="GUIDED", battery_voltage_v=20.4)
    with pytest.raises(AutonomySafetyAbort, match="Low battery"):
        cmd.check_safety_gates(low_6s)
    assert any(c.get("mode") == "RTL" for c in cmd.command_log)


def test_science_and_tech_missions_dry_run():
    telem = MockTelemetryProvider(initial_alt_ft=15.0, battery_voltage_v=15.2)
    esp_snap = ESPSensorSnapshot(
        connected=True, stale=False, temp_c=28.0, humidity_pct=45.0, pressure_hpa=912.0, kill_switch_state="ARMED_OK"
    )
    cand = Candidate(box_xyxy=(340, 220, 380, 260), confidence=0.9, stage="identify")

    cmd_s = ArduCopterCommander(AutonomySafetyConfig(dry_run=True, max_altitude_ft=22.0))
    sci = ScienceMissionRunner(cmd_s, {
        "takeoff_alt_ft": 15.0,
        "zone_waypoints_local_m": [[10, 0, 10], [20, 10, 15], [10, 20, 20]],
        "min_samples_per_zone": 2,
    })
    res_s = sci.run(telem.get_snapshot, lambda: esp_snap, lambda: [cand])
    assert res_s["status"] == "COMPLETE"
    assert res_s["zones_sampled"] == 3
    assert "SENSOR_DEPLOY" in res_s["states_visited"]

    cmd_t = ArduCopterCommander(AutonomySafetyConfig(dry_run=True, max_altitude_ft=22.0))
    tech = TechMissionRunner(cmd_t, {"survey_radius_m": 50.0, "survey_grid_spacing_m": 20.0})
    res_t = tech.run(telem.get_snapshot, lambda: [cand])
    assert res_t["status"] == "COMPLETE"
    assert "SOLAR_CLEAN_PASS" in res_t["states_visited"]
    assert res_t["survey_waypoints"] >= 4
