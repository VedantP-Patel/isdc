"""
Unit tests for read-only ArduCopter MAVLink telemetry, auto-cell 4S/6S battery monitoring,
and ESP LoRa JSON telemetry parsing.
"""

from types import SimpleNamespace
import time

from isdc_core.hardware.battery import BatteryMonitor, infer_cell_count
from isdc_core.hardware.esp_bridge import ESPSensorBridge, parse_esp_json_line
from isdc_core.hardware.mavlink_reader import (
    MockTelemetryProvider,
    TelemetrySnapshot,
    parse_mavlink_message,
)


def test_battery_auto_detect_4s_and_6s():
    assert infer_cell_count(15.6) == 4
    assert infer_cell_count(23.8) == 6
    assert infer_cell_count(11.8) == 3

    mon_4s = BatteryMonitor(configured_cells="auto")
    ok_4s = mon_4s.evaluate(15.2, remaining_pct=75)
    assert ok_4s.cells == 4 and ok_4s.state == "OK"
    rtl_4s = mon_4s.evaluate(13.7, remaining_pct=15)
    assert rtl_4s.cells == 4 and rtl_4s.state == "RTL"

    mon_6s = BatteryMonitor(configured_cells="auto")
    ok_6s = mon_6s.evaluate(23.4, remaining_pct=80)
    assert ok_6s.cells == 6 and ok_6s.state == "OK"
    rtl_6s = mon_6s.evaluate(20.6, remaining_pct=15)
    assert rtl_6s.cells == 6 and rtl_6s.state == "RTL"
    crit_6s = mon_6s.evaluate(19.5, remaining_pct=5)
    assert crit_6s.cells == 6 and crit_6s.state == "CRITICAL"


def test_mavlink_read_only_parsing_and_agl_priority():
    snap = TelemetrySnapshot()
    mon = BatteryMonitor(configured_cells="auto")

    hb = SimpleNamespace(msg_type="HEARTBEAT", custom_mode=5, base_mode=128)
    snap = parse_mavlink_message(hb, snap, mon, preferred_agl_source="auto")
    assert snap.flight_mode == "LOITER"
    assert snap.armed is True

    gpos = SimpleNamespace(
        msg_type="GLOBAL_POSITION_INT",
        lat=128901000,
        lon=775623000,
        relative_alt=5000,  # 5.0 m = 16.4 ft
        hdg=9000,           # 90 deg
    )
    snap = parse_mavlink_message(gpos, snap, mon, preferred_agl_source="auto")
    assert snap.gps_lat == 12.8901
    assert snap.gps_lon == 77.5623
    assert snap.yaw_deg == 90.0
    assert snap.agl_source == "relative_alt"
    assert 16.3 <= snap.agl_altitude_ft <= 16.5

    rng = SimpleNamespace(
        msg_type="DISTANCE_SENSOR",
        current_distance=457,  # 4.57 m ~ 15.0 ft
        min_distance=20,
        max_distance=4000,
        orientation=25,
    )
    snap = parse_mavlink_message(rng, snap, mon, preferred_agl_source="auto")
    assert snap.agl_source == "rangefinder"
    assert 14.9 <= snap.agl_altitude_ft <= 15.1

    sys_msg = SimpleNamespace(msg_type="SYS_STATUS", voltage_battery=22800, battery_remaining=78)
    snap = parse_mavlink_message(sys_msg, snap, mon)
    assert snap.battery_cells == 6
    assert snap.battery_voltage_v == 22.8
    assert snap.battery_state == "OK"


def test_esp_json_bridge_parsing_and_staleness():
    bridge = ESPSensorBridge(stale_timeout_ms=50.0, lora_band="IN865")
    assert bridge.inject_json_line("not valid json") is False
    ok = bridge.inject_json_line(
        '{"temp_c": 31.2, "humidity_pct": 44.5, "pressure_hpa": 911.8, "kill_switch_state": "ARMED_OK", "lora_rssi": -61}'
    )
    assert ok is True
    snap = bridge.get_snapshot()
    assert snap.connected is True
    assert snap.stale is False
    assert snap.temp_c == 31.2
    assert snap.kill_switch_state == "ARMED_OK"

    time.sleep(0.08)
    stale_snap = bridge.get_snapshot()
    assert stale_snap.stale is True

    parsed_kill = parse_esp_json_line('{"kill": true}')
    assert parsed_kill is not None and parsed_kill.kill_switch_state == "TRIGGERED"


def test_mock_telemetry_provider_altitude_bounds():
    mock = MockTelemetryProvider(initial_alt_ft=15.0, battery_voltage_v=15.2)
    assert mock.adjust_altitude(10.0) == 25.0
    snap = mock.get_snapshot()
    assert snap.agl_altitude_ft == 25.0
    assert snap.battery_cells == 4
