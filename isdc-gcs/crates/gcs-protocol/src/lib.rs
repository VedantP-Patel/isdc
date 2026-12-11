//! Zero-copy wire headers, mesh capability beacons, telemetry frames,
//! detection bounding boxes, and LoRa kill-switch interlock frames.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MESH_MULTICAST_ADDR: [u8; 4] = [239, 255, 42, 99];
pub const MESH_PORT: u16 = 42099;
pub const MAX_PACKET_BYTES: usize = 1400;

/// Logical stream IDs for 256-slot O(1) sliding-window deduplication.
pub mod stream_id {
    pub const MESH_CONTROL: u16 = 0;
    pub const TELEMETRY: u16 = 1;
    pub const CAM1_FPV_VIDEO: u16 = 2;
    pub const CAM2_NADIR_VIDEO: u16 = 3;
    pub const DETECTIONS: u16 = 4;
    pub const LORA_INTERLOCK: u16 = 5;
    pub const MISSION_BOOKMARK: u16 = 6;
}

/// Exact 8-byte zero-copy multipath header prepended to every UDP datagram.
#[repr(C, packed)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct WireHeader {
    pub stream_id: u16,
    pub seq_num: u32,
    pub tx_us: u16,
}

impl WireHeader {
    pub const SIZE: usize = core::mem::size_of::<Self>();

    #[inline]
    pub fn new(stream_id: u16, seq_num: u32, tx_us: u16) -> Self {
        Self {
            stream_id: stream_id.to_le(),
            seq_num: seq_num.to_le(),
            tx_us: tx_us.to_le(),
        }
    }

    #[inline]
    pub fn stream(&self) -> u16 {
        u16::from_le(self.stream_id)
    }

    #[inline]
    pub fn seq(&self) -> u32 {
        u32::from_le(self.seq_num)
    }

    #[inline]
    pub fn tx_micros(&self) -> u16 {
        u16::from_le(self.tx_us)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum GpuTier {
    Cpu = 0,
    MIGraphX = 1,
    DirectML = 2,
    Cuda = 3,
    TensorRT = 4,
}

impl GpuTier {
    pub fn label(self) -> &'static str {
        match self {
            GpuTier::Cpu => "CPU",
            GpuTier::MIGraphX => "MIGraphX",
            GpuTier::DirectML => "DirectML",
            GpuTier::Cuda => "CUDA",
            GpuTier::TensorRT => "TensorRT",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PowerProfile {
    Auto,
    CompetitionMax,
    Eco,
}

impl PowerProfile {
    pub fn label(self) -> &'static str {
        match self {
            PowerProfile::Auto => "AUTO",
            PowerProfile::CompetitionMax => "COMP MAX",
            PowerProfile::Eco => "ECO",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeCapabilityBeacon {
    pub node_id: u64,
    pub hostname: String,
    pub gpu_tier: GpuTier,
    pub gpu_name: String,
    pub free_vram_mb: u32,
    pub gpu_util_pct: u8,
    pub cpu_util_pct: u8,
    pub ac_power: bool,
    pub battery_pct: u8,
    pub battery_saver: bool,
    pub power_profile: PowerProfile,
    pub panel_hz: u16,
    pub has_lora_usb: bool,
    pub has_bench_hid: bool,
    pub is_pilot_pinned: bool,
    pub active_links: Vec<String>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WorkloadTask {
    HudRender,
    TtsAudioOut,
    Cam1FpvAi,
    Cam2NadirAiAndReticle,
    SuperResAndFrameGen,
    TerrainMap3D,
    LogAnomalyAndPostProcess,
}

impl WorkloadTask {
    pub fn is_pinned(self) -> bool {
        matches!(self, WorkloadTask::HudRender | WorkloadTask::TtsAudioOut)
    }

    pub fn label(self) -> &'static str {
        match self {
            WorkloadTask::HudRender => "HUD Render",
            WorkloadTask::TtsAudioOut => "Piper TTS",
            WorkloadTask::Cam1FpvAi => "Cam1 FPV AI",
            WorkloadTask::Cam2NadirAiAndReticle => "Cam2 Nadir AI",
            WorkloadTask::SuperResAndFrameGen => "DLSS/FSR3 SR",
            WorkloadTask::TerrainMap3D => "3D Survey Map",
            WorkloadTask::LogAnomalyAndPostProcess => "Logs & PostProc",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AutopilotKind {
    Unknown,
    ArduPilot,
    Px4,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NormalizedTelemetry {
    pub autopilot: AutopilotKind,
    pub armed: bool,
    pub flight_mode: String,
    pub roll_rad: f32,
    pub pitch_rad: f32,
    pub yaw_rad: f32,
    pub agl_ft: f32,
    pub vx_mps: f32,
    pub vy_mps: f32,
    pub wind_vx_mps: f32,
    pub wind_vy_mps: f32,
    pub battery_v: f32,
    pub battery_a: f32,
    pub battery_cells: u8,
    pub battery_remaining_pct: u8,
    pub ekf_healthy: bool,
    pub vibration_peak: f32,
    pub gps_lat: f64,
    pub gps_lon: f64,
    pub gps_sats: u8,
    pub esp_temp_c: Option<f32>,
    pub esp_humidity_pct: Option<f32>,
    pub esp_pressure_hpa: Option<f32>,
    pub rc_aux_bookmark_zone: u8,
    pub rc_aux_reticle_toggle: bool,
    pub packet_loss_pct: f32,
}

impl Default for NormalizedTelemetry {
    fn default() -> Self {
        Self {
            autopilot: AutopilotKind::ArduPilot,
            armed: false,
            flight_mode: "STABILIZE".to_string(),
            roll_rad: 0.0,
            pitch_rad: 0.0,
            yaw_rad: 0.0,
            agl_ft: 0.0,
            vx_mps: 0.0,
            vy_mps: 0.0,
            wind_vx_mps: 0.0,
            wind_vy_mps: 0.0,
            battery_v: 16.4,
            battery_a: 12.0,
            battery_cells: 4,
            battery_remaining_pct: 95,
            ekf_healthy: true,
            vibration_peak: 0.08,
            gps_lat: 12.8231,
            gps_lon: 77.5102,
            gps_sats: 14,
            esp_temp_c: Some(29.4),
            esp_humidity_pct: Some(41.2),
            esp_pressure_hpa: Some(912.5),
            rc_aux_bookmark_zone: 0,
            rc_aux_reticle_toggle: true,
            packet_loss_pct: 0.4,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DetectionBox {
    pub id: u32,
    pub camera_id: u8, // 0 = Cam1 FPV, 1 = Cam2 Nadir
    pub label: String,
    pub confidence: f32,
    /// Normalized [x1, y1, x2, y2] in 0.0..=1.0
    pub bbox_norm: [f32; 4],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DetectionBoxSet {
    pub frame_id: u64,
    pub inference_ms: f32,
    pub boxes: Vec<DetectionBox>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KillSwitchState {
    Unknown,
    ArmedOk,
    Triggered,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoraInterlockFrame {
    pub state: KillSwitchState,
    pub rssi_dbm: i16,
    pub snr_db: f32,
    pub freq_mhz: f32,
    pub link_healthy: bool,
    pub source_node_id: u64,
}

impl Default for LoraInterlockFrame {
    fn default() -> Self {
        Self {
            state: KillSwitchState::ArmedOk,
            rssi_dbm: -62,
            snr_db: 9.5,
            freq_mhz: 865.2,
            link_healthy: true,
            source_node_id: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MeshMessage {
    Capability(NodeCapabilityBeacon),
    Telemetry(NormalizedTelemetry),
    Detections(DetectionBoxSet),
    LoraInterlock(LoraInterlockFrame),
    Bookmark { zone: u8, label: String },
}

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("packet too short for 8-byte WireHeader")]
    TooShort,
    #[error("serialization error: {0}")]
    Codec(#[from] bincode::Error),
}

pub fn encode_packet(
    stream_id: u16,
    seq_num: u32,
    tx_us: u16,
    msg: &MeshMessage,
) -> Result<Vec<u8>, ProtocolError> {
    let hdr = WireHeader::new(stream_id, seq_num, tx_us);
    let payload = bincode::serialize(msg)?;
    let mut buf = Vec::with_capacity(WireHeader::SIZE + payload.len());
    buf.extend_from_slice(bytemuck::bytes_of(&hdr));
    buf.extend_from_slice(&payload);
    Ok(buf)
}

pub fn decode_packet(bytes: &[u8]) -> Result<(WireHeader, MeshMessage), ProtocolError> {
    if bytes.len() < WireHeader::SIZE {
        return Err(ProtocolError::TooShort);
    }
    let hdr: WireHeader = *bytemuck::from_bytes(&bytes[..WireHeader::SIZE]);
    let msg: MeshMessage = bincode::deserialize(&bytes[WireHeader::SIZE..])?;
    Ok((hdr, msg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_header_is_exact_8_bytes() {
        assert_eq!(WireHeader::SIZE, 8);
        let h = WireHeader::new(stream_id::TELEMETRY, 0x1234_5678, 999);
        assert_eq!(h.stream(), stream_id::TELEMETRY);
        assert_eq!(h.seq(), 0x1234_5678);
        assert_eq!(h.tx_micros(), 999);
    }

    #[test]
    fn packet_round_trip() {
        let msg = MeshMessage::LoraInterlock(LoraInterlockFrame::default());
        let encoded = encode_packet(stream_id::LORA_INTERLOCK, 42, 1234, &msg).unwrap();
        let (hdr, decoded) = decode_packet(&encoded).unwrap();
        assert_eq!(hdr.stream(), stream_id::LORA_INTERLOCK);
        assert_eq!(hdr.seq(), 42);
        assert_eq!(decoded, msg);
    }
}
