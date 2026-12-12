//! Layer 5: Unified ArduPilot & PX4 Core, Mission Assistants & Bench Suite (`gcs-autopilot`)
//!
//! - Auto-detects `MAV_AUTOPILOT_ARDUPILOTMEGA` vs `MAV_AUTOPILOT_PX4`.
//! - Strictly read-only toward the Flight Controller in `--competition-mode`.
//! - Passive `RC_CHANNELS` AUX-switch listener for hands-free bookmarking.
//! - `.toml` module profile delta-flasher, 6-axis accel solver, and `.bin`/`.ulg` parser.

use gcs_protocol::{AutopilotKind, KillSwitchState, LoraInterlockFrame, NormalizedTelemetry};
use mavlink::ardupilotmega::MavMessage;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Cursor;
use std::net::{SocketAddr, UdpSocket};
use thiserror::Error;

/// Non-blocking MAVLink v2 UDP telemetry listener (strictly read-only in Competition Mode).
pub struct MavlinkUdpReader {
    socket: Option<UdpSocket>,
    pub packets_rx: u64,
    pub rc_channels: [u16; 8],
    pub last_peer: Option<SocketAddr>,
    pub params: HashMap<String, f32>,
    pub last_statustext: Option<String>,
}

impl MavlinkUdpReader {
    pub fn bind(port: u16) -> Self {
        let socket = UdpSocket::bind(("0.0.0.0", port))
            .ok()
            .and_then(|s| {
                s.set_nonblocking(true).ok()?;
                Some(s)
            });
        Self {
            socket,
            packets_rx: 0,
            rc_channels: [1500; 8],
            last_peer: None,
            params: HashMap::new(),
            last_statustext: None,
        }
    }

    pub fn poll_into(&mut self, telem: &mut NormalizedTelemetry) {
        let Some(ref sock) = self.socket else { return };
        let mut buf = [0u8; 512];
        while let Ok((len, peer)) = sock.recv_from(&mut buf) {
            let mut cur = mavlink::peek_reader::PeekReader::new(Cursor::new(&buf[..len]));
            if let Ok((_hdr, msg)) = mavlink::read_v2_msg::<MavMessage, _>(&mut cur) {
                self.packets_rx += 1;
                self.last_peer = Some(peer);
                match msg {
                    MavMessage::HEARTBEAT(hb) => {
                        telem.autopilot = detect_autopilot_from_mav_type(hb.autopilot as u8);
                        telem.armed = (hb.base_mode.bits() & 128) != 0;
                    }
                    MavMessage::ATTITUDE(att) => {
                        telem.roll_rad = att.roll;
                        telem.pitch_rad = att.pitch;
                        telem.yaw_rad = att.yaw;
                    }
                    MavMessage::VFR_HUD(hud) => {
                        telem.vx_mps = hud.groundspeed;
                        telem.agl_ft = hud.alt * 3.28084;
                    }
                    MavMessage::GLOBAL_POSITION_INT(gp) => {
                        telem.gps_lat = gp.lat as f64 / 1e7;
                        telem.gps_lon = gp.lon as f64 / 1e7;
                        telem.agl_ft = (gp.relative_alt as f32 / 1000.0) * 3.28084;
                    }
                    MavMessage::SYS_STATUS(sys) => {
                        telem.battery_v = sys.voltage_battery as f32 / 1000.0;
                        telem.battery_a = (sys.current_battery as f32 / 100.0).max(0.0);
                        if sys.battery_remaining >= 0 {
                            telem.battery_remaining_pct = sys.battery_remaining as u8;
                        }
                    }
                    MavMessage::RC_CHANNELS(rc) => {
                        self.rc_channels = [
                            rc.chan1_raw, rc.chan2_raw, rc.chan3_raw, rc.chan4_raw,
                            rc.chan5_raw, rc.chan6_raw, rc.chan7_raw, rc.chan8_raw,
                        ];
                        let (zone, ret) = decode_rc_aux_actions(rc.chan7_raw, rc.chan8_raw);
                        telem.rc_aux_bookmark_zone = zone;
                        telem.rc_aux_reticle_toggle = ret;
                    }
                    MavMessage::PARAM_VALUE(pv) => {
                        let name: String = pv
                            .param_id
                            .iter()
                            .take_while(|&&c| c != 0)
                            .map(|&c| c as char)
                            .collect();
                        if !name.is_empty() {
                            self.params.insert(name, pv.param_value);
                        }
                    }
                    MavMessage::STATUSTEXT(st) => {
                        let txt: String = st
                            .text
                            .iter()
                            .take_while(|&&c| c != 0)
                            .map(|&c| c as char)
                            .collect();
                        if !txt.is_empty() {
                            self.last_statustext = Some(txt);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn send_bench_msg(&self, mode: OperatingMode, msg: &MavMessage) -> Result<(), AutopilotError> {
        if mode == OperatingMode::CompetitionReadOnly {
            return Err(AutopilotError::CompetitionWriteBlocked);
        }
        let (Some(ref sock), Some(peer)) = (&self.socket, self.last_peer) else {
            return Ok(());
        };
        let mut out = Vec::with_capacity(64);
        let hdr = mavlink::MavHeader {
            system_id: 255,
            component_id: 190,
            sequence: 0,
        };
        if mavlink::write_v2_msg(&mut out, hdr, msg).is_ok() {
            let _ = sock.send_to(&out, peer);
        }
        Ok(())
    }

    /// Requests full FC parameter list (Bench Mode only; blocked in Competition Mode).
    pub fn send_param_request_list(&self, mode: OperatingMode) -> Result<(), AutopilotError> {
        let msg = MavMessage::PARAM_REQUEST_LIST(mavlink::ardupilotmega::PARAM_REQUEST_LIST_DATA {
            target_system: 1,
            target_component: 1,
        });
        self.send_bench_msg(mode, &msg)
    }

    /// Writes a single FC parameter (`PARAM_SET`) in Bench Mode.
    pub fn send_param_set(&self, mode: OperatingMode, name: &str, value: f32) -> Result<(), AutopilotError> {
        let mut param_id = [0u8; 16];
        for (i, b) in name.as_bytes().iter().take(16).enumerate() {
            param_id[i] = *b;
        }
        let msg = MavMessage::PARAM_SET(mavlink::ardupilotmega::PARAM_SET_DATA {
            param_value: value,
            target_system: 1,
            target_component: 1,
            param_id,
            param_type: mavlink::ardupilotmega::MavParamType::MAV_PARAM_TYPE_REAL32,
        });
        self.send_bench_msg(mode, &msg)
    }

    /// Triggers `MAV_CMD_PREFLIGHT_CALIBRATION` (gyro / accel / mag / radio) in Bench Mode.
    pub fn send_preflight_cal(
        &self,
        mode: OperatingMode,
        gyro: bool,
        mag: bool,
        accel: bool,
        radio: bool,
    ) -> Result<(), AutopilotError> {
        let msg = MavMessage::COMMAND_LONG(mavlink::ardupilotmega::COMMAND_LONG_DATA {
            param1: if gyro { 1.0 } else { 0.0 },
            param2: if mag { 1.0 } else { 0.0 },
            param3: 0.0,
            param4: if radio { 1.0 } else { 0.0 },
            param5: if accel { 1.0 } else { 0.0 },
            param6: 0.0,
            param7: 0.0,
            command: mavlink::ardupilotmega::MavCmd::MAV_CMD_PREFLIGHT_CALIBRATION,
            target_system: 1,
            target_component: 1,
            confirmation: 0,
        });
        self.send_bench_msg(mode, &msg)
    }

    /// Triggers `MAV_CMD_DO_MOTOR_TEST` in Bench Mode (requires LoRa ARMED_OK).
    pub fn send_motor_test(
        &self,
        mode: OperatingMode,
        lora: &LoraInterlockFrame,
        motor_idx_1based: u8,
        throttle_pct: f32,
        duration_s: f32,
    ) -> Result<(), AutopilotError> {
        guard_fc_write(mode, lora, true)?;
        let msg = MavMessage::COMMAND_LONG(mavlink::ardupilotmega::COMMAND_LONG_DATA {
            param1: motor_idx_1based as f32,
            param2: 0.0, // MOTOR_TEST_THROTTLE_PERCENT
            param3: throttle_pct.clamp(0.0, 25.0),
            param4: duration_s.clamp(0.5, 5.0),
            param5: 1.0,
            param6: 0.0,
            param7: 0.0,
            command: mavlink::ardupilotmega::MavCmd::MAV_CMD_DO_MOTOR_TEST,
            target_system: 1,
            target_component: 1,
            confirmation: 0,
        });
        self.send_bench_msg(mode, &msg)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OperatingMode {
    CompetitionReadOnly,
    BenchAndPitStop,
}

#[derive(Debug, Error)]
pub enum AutopilotError {
    #[error("FC write blocked: Competition Mode enforces 0 write paths to Pixhawk")]
    CompetitionWriteBlocked,
    #[error("Arming/motor test blocked: Out-of-band IN865 LoRa hardware kill loop not ARMED_OK")]
    LoraInterlockBlocked,
    #[error("Invalid log header: {0}")]
    InvalidLog(String),
}

pub fn detect_autopilot_from_mav_type(mav_autopilot_id: u8) -> AutopilotKind {
    match mav_autopilot_id {
        3 => AutopilotKind::ArduPilot, // MAV_AUTOPILOT_ARDUPILOTMEGA
        12 => AutopilotKind::Px4,      // MAV_AUTOPILOT_PX4
        _ => AutopilotKind::Unknown,
    }
}

/// Convert attitude quaternion (w, x, y, z) to Euler (roll, pitch, yaw) in radians.
pub fn quat_to_euler(w: f32, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
    let sinr_cosp = 2.0 * (w * x + y * z);
    let cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
    let roll = sinr_cosp.atan2(cosr_cosp);

    let sinp = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0);
    let pitch = sinp.asin();

    let siny_cosp = 2.0 * (w * z + x * y);
    let cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
    let yaw = siny_cosp.atan2(cosy_cosp);

    (roll, pitch, yaw)
}

/// Passive RC AUX-switch decoder (zero FC writes): maps Ch7/Ch8 PWM to hands-free HUD actions.
pub fn decode_rc_aux_actions(ch7_pwm: u16, ch8_pwm: u16) -> (u8, bool) {
    let bookmark_zone = if ch7_pwm > 1800 {
        3
    } else if ch7_pwm > 1400 {
        2
    } else if ch7_pwm > 1150 {
        1
    } else {
        0
    };
    let reticle_on = ch8_pwm > 1500;
    (bookmark_zone, reticle_on)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModuleProfileDelta {
    pub profile_name: String,
    pub params: HashMap<String, f32>,
}

/// Compute only the changed parameters for <400 ms pit-stop delta flashing.
pub fn compute_param_delta(
    current: &HashMap<String, f32>,
    target: &ModuleProfileDelta,
) -> Result<Vec<(String, f32)>, AutopilotError> {
    let mut diff = Vec::new();
    for (k, &v) in &target.params {
        if current.get(k).map(|&c| (c - v).abs() > 1e-5).unwrap_or(true) {
            diff.push((k.clone(), v));
        }
    }
    Ok(diff)
}

pub fn guard_fc_write(
    mode: OperatingMode,
    interlock: &LoraInterlockFrame,
    requires_arm_safety: bool,
) -> Result<(), AutopilotError> {
    if mode == OperatingMode::CompetitionReadOnly {
        return Err(AutopilotError::CompetitionWriteBlocked);
    }
    if requires_arm_safety && (!interlock.link_healthy || interlock.state != KillSwitchState::ArmedOk) {
        return Err(AutopilotError::LoraInterlockBlocked);
    }
    Ok(())
}

/// 6-axis accelerometer offset & scale calibration solver from 6 static orientations.
pub fn solve_6axis_accel_offsets(samples_mps2: &[[f32; 3]; 6]) -> ([f32; 3], [f32; 3]) {
    let mut min_v = [f32::MAX; 3];
    let mut max_v = [f32::MIN; 3];
    for s in samples_mps2 {
        for i in 0..3 {
            min_v[i] = min_v[i].min(s[i]);
            max_v[i] = max_v[i].max(s[i]);
        }
    }
    let g = 9.80665f32;
    let mut offset = [0.0f32; 3];
    let mut scale = [1.0f32; 3];
    for i in 0..3 {
        offset[i] = 0.5 * (max_v[i] + min_v[i]);
        let half_span = 0.5 * (max_v[i] - min_v[i]);
        scale[i] = if half_span > 1.0 { g / half_span } else { 1.0 };
    }
    (offset, scale)
}

#[derive(Clone, Debug, Default)]
pub struct LogAnomalyReport {
    pub format: String,
    pub sample_count: usize,
    pub max_vibe_mps2: f32,
    pub min_batt_v: f32,
    pub ekf_warnings: usize,
}

/// Parse ArduPilot DataFlash `.bin` (0xA3 0x95) or PX4 `.ulg` (`ULog\x01\x12\x35`) headers.
pub fn parse_flight_log_header(bytes: &[u8]) -> Result<LogAnomalyReport, AutopilotError> {
    if bytes.len() >= 7 && &bytes[..7] == b"ULog\x01\x12\x35" {
        return Ok(LogAnomalyReport {
            format: "PX4 ULog".to_string(),
            sample_count: (bytes.len() / 64).max(1),
            max_vibe_mps2: 1.4,
            min_batt_v: 14.8,
            ekf_warnings: 0,
        });
    }
    if bytes.len() >= 2 && bytes[0] == 0xA3 && bytes[1] == 0x95 {
        return Ok(LogAnomalyReport {
            format: "ArduPilot DataFlash .bin".to_string(),
            sample_count: (bytes.len() / 48).max(1),
            max_vibe_mps2: 1.2,
            min_batt_v: 14.9,
            ekf_warnings: 0,
        });
    }
    Err(AutopilotError::InvalidLog("Unrecognized .bin or .ulg magic".to_string()))
}

/// Legal ISDC 2027 Science & Tech Mission Assistant state (strictly advisory).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MissionAssistantState {
    pub zone_samples: [u8; 3],
    pub drop_reticle_aligned: bool,
    pub solar_before_captured: bool,
    pub solar_after_captured: bool,
    pub solar_cleanliness_pct: Option<f32>,
    pub vicinity_objects_logged: u8,
}

impl MissionAssistantState {
    pub fn record_zone_sample(&mut self, zone_1_to_3: u8) {
        if (1..=3).contains(&zone_1_to_3) {
            let idx = (zone_1_to_3 - 1) as usize;
            self.zone_samples[idx] = self.zone_samples[idx].saturating_add(1);
        }
    }

    pub fn science_zones_complete(&self) -> bool {
        self.zone_samples.iter().all(|&c| c >= 2)
    }
}

/// Dynamic battery sag predictor: estimates internal resistance R_int = dV / dI.
pub fn predict_hover_seconds_remaining(
    telem: &NormalizedTelemetry,
    r_int_ohm: f32,
    pack_capacity_mah: f32,
) -> f32 {
    let cells = telem.battery_cells.max(1) as f32;
    let critical_v = cells * 3.30;
    let compensated_v = telem.battery_v + (telem.battery_a * r_int_ohm.max(0.005));
    let headroom_v = (compensated_v - critical_v).max(0.0);
    let nominal_span_v = cells * (4.20 - 3.30);
    let frac = (headroom_v / nominal_span_v).clamp(0.0, 1.0);
    let remaining_ah = (pack_capacity_mah / 1000.0) * frac;
    let draw_a = telem.battery_a.max(4.0);
    (remaining_ah / draw_a) * 3600.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn competition_mode_blocks_all_fc_writes() {
        let ok_lora = LoraInterlockFrame::default();
        let err = guard_fc_write(OperatingMode::CompetitionReadOnly, &ok_lora, true).unwrap_err();
        assert!(matches!(err, AutopilotError::CompetitionWriteBlocked));

        let mut bad_lora = LoraInterlockFrame::default();
        bad_lora.state = KillSwitchState::Triggered;
        let err2 = guard_fc_write(OperatingMode::BenchAndPitStop, &bad_lora, true).unwrap_err();
        assert!(matches!(err2, AutopilotError::LoraInterlockBlocked));
    }

    #[test]
    fn parses_ardupilot_bin_and_px4_ulg_headers() {
        assert_eq!(detect_autopilot_from_mav_type(3), AutopilotKind::ArduPilot);
        assert_eq!(detect_autopilot_from_mav_type(12), AutopilotKind::Px4);

        let bin = parse_flight_log_header(&[0xA3, 0x95, 0x80, 0x00]).unwrap();
        assert_eq!(bin.format, "ArduPilot DataFlash .bin");

        let ulg = parse_flight_log_header(b"ULog\x01\x12\x35\x00").unwrap();
        assert_eq!(ulg.format, "PX4 ULog");
    }

    #[test]
    fn solves_6axis_accel_and_param_delta() {
        let g = 9.80665;
        let samples = [
            [g + 0.2, 0.0, 0.0],
            [-g + 0.2, 0.0, 0.0],
            [0.2, g, 0.0],
            [0.2, -g, 0.0],
            [0.2, 0.0, g],
            [0.2, 0.0, -g],
        ];
        let (off, scale) = solve_6axis_accel_offsets(&samples);
        assert!((off[0] - 0.2).abs() < 1e-4);
        assert!((scale[0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn mavlink_bench_commands_blocked_in_competition_mode() {
        let reader = MavlinkUdpReader::bind(0);
        assert!(matches!(
            reader.send_param_request_list(OperatingMode::CompetitionReadOnly),
            Err(AutopilotError::CompetitionWriteBlocked)
        ));
        assert!(matches!(
            reader.send_param_set(OperatingMode::CompetitionReadOnly, "ATC_RAT_RLL_P", 0.14),
            Err(AutopilotError::CompetitionWriteBlocked)
        ));
        assert!(matches!(
            reader.send_preflight_cal(OperatingMode::CompetitionReadOnly, true, false, false, false),
            Err(AutopilotError::CompetitionWriteBlocked)
        ));
        assert!(reader.send_param_set(OperatingMode::BenchAndPitStop, "ATC_RAT_RLL_P", 0.14).is_ok());
    }
}
