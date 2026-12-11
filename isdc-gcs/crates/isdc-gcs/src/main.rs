//! Universal Self-Contained Ground Control Station Binary (`isdc-gcs.exe`)

use clap::{Parser, ValueEnum};
use eframe::egui;
use gcs_autopilot::OperatingMode;
use gcs_mesh::MeshTransport;
use gcs_protocol::{
    stream_id, GpuTier, LoraInterlockFrame, MeshMessage, NodeCapabilityBeacon,
    NormalizedTelemetry, PowerProfile, MESH_PORT,
};
use gcs_scheduler::{compute_assignments, query_system_power};
use gcs_ui::{GcsApp, HudSnapshot};
use gcs_vision::simulated_detections;
use mimalloc::MiMalloc;
use std::time::{Duration, Instant};
use triple_buffer::TripleBuffer;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[derive(Copy, Clone, ValueEnum)]
enum CliPowerProfile {
    Auto,
    Max,
    Eco,
}

#[derive(Parser)]
#[command(name = "isdc-gcs", about = "ISDC Elastic N>=1 Peer Mesh GCS")]
struct Cli {
    /// Pit-stop / bench mode (unlocks FC param delta-flash & calibration; default is Competition Read-Only)
    #[arg(long)]
    bench_mode: bool,
    /// Power/performance profile override
    #[arg(long, value_enum, default_value = "max")]
    power_profile: CliPowerProfile,
    /// Offline simulation mode (Mars terrain + mock telemetry)
    #[arg(long)]
    simulate: bool,
}

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt().init();
    let cli = Cli::parse();

    let mode = if cli.bench_mode {
        OperatingMode::BenchAndPitStop
    } else {
        OperatingMode::CompetitionReadOnly
    };

    let initial_power = match cli.power_profile {
        CliPowerProfile::Auto => PowerProfile::Auto,
        CliPowerProfile::Max => PowerProfile::CompetitionMax,
        CliPowerProfile::Eco => PowerProfile::Eco,
    };

    let local_node_id: u64 = 0x15DC_0001;
    let initial_snapshot = {
        let node = NodeCapabilityBeacon {
            node_id: local_node_id,
            hostname: "LOCAL-NODE".to_string(),
            gpu_tier: GpuTier::DirectML,
            gpu_name: "WGPU DX12".to_string(),
            free_vram_mb: 8192,
            gpu_util_pct: 10,
            cpu_util_pct: 8,
            ac_power: true,
            battery_pct: 100,
            battery_saver: false,
            power_profile: initial_power,
            panel_hz: 144,
            has_lora_usb: false,
            has_bench_hid: cli.bench_mode,
            is_pilot_pinned: true,
            active_links: vec![],
        };
        let assignments = compute_assignments(&[node.clone()], local_node_id);
        HudSnapshot {
            telemetry: NormalizedTelemetry::default(),
            detections: simulated_detections(0, 0.0),
            lora: LoraInterlockFrame::default(),
            nodes: vec![node],
            assignments,
            mode,
            local_power_profile: initial_power,
            panel_hz: 144,
            peer_lost_banner: None,
        }
    };

    let (mut buf_tx, buf_rx) = TripleBuffer::new(&initial_snapshot).split();
    let (pwr_tx, pwr_rx) = std::sync::mpsc::channel::<PowerProfile>();

    std::thread::Builder::new()
        .name("gcs-mesh-loop".to_string())
        .spawn(move || {
            let mut mesh = MeshTransport::new(local_node_id, MESH_PORT);
            let mut power_profile = initial_power;
            let start = Instant::now();
            let mut frame_id = 0u64;
            let mut last_beacon = Instant::now() - Duration::from_secs(1);

            loop {
                while let Ok(p) = pwr_rx.try_recv() {
                    power_profile = p;
                }
                let sys_pwr = query_system_power();
                let local_node = NodeCapabilityBeacon {
                    node_id: local_node_id,
                    hostname: "ISDC-PILOT".to_string(),
                    gpu_tier: GpuTier::TensorRT,
                    gpu_name: "RTX / WGPU DX12".to_string(),
                    free_vram_mb: 8192,
                    gpu_util_pct: 14,
                    cpu_util_pct: 10,
                    ac_power: sys_pwr.ac_power,
                    battery_pct: sys_pwr.battery_pct,
                    battery_saver: sys_pwr.battery_saver,
                    power_profile,
                    panel_hz: 144,
                    has_lora_usb: true,
                    has_bench_hid: cli.bench_mode,
                    is_pilot_pinned: true,
                    active_links: mesh
                        .active_nics()
                        .iter()
                        .map(|n| format!("{:?} {}", n.kind, n.ip))
                        .collect(),
                };

                if last_beacon.elapsed() >= Duration::from_millis(500) {
                    last_beacon = Instant::now();
                    let _ = mesh.broadcast(
                        stream_id::MESH_CONTROL,
                        &MeshMessage::Capability(local_node.clone()),
                    );
                }
                let (_msgs, _events) = mesh.poll_recv();

                let t = start.elapsed().as_secs_f32();
                let mut telem = NormalizedTelemetry::default();
                if cli.simulate {
                    telem.agl_ft = 15.0 + (t * 0.6).sin() * 8.5;
                    telem.roll_rad = (t * 0.9).sin() * 0.14;
                    telem.pitch_rad = (t * 0.7).cos() * 0.08;
                    telem.vx_mps = (t * 0.5).sin() * 1.8;
                }

                let nodes = vec![local_node];
                let assignments = compute_assignments(&nodes, local_node_id);
                let lora = gcs_lora_bridge::probe_and_read_once(local_node_id)
                    .unwrap_or_default();

                buf_tx.write(HudSnapshot {
                    telemetry: telem,
                    detections: simulated_detections(frame_id, t),
                    lora,
                    nodes,
                    assignments,
                    mode,
                    local_power_profile: power_profile,
                    panel_hz: 144,
                    peer_lost_banner: None,
                });
                frame_id += 1;
                std::thread::sleep(Duration::from_millis(16));
            }
        })
        .ok();

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1366.0, 768.0])
            .with_title("ISDC 2027 Elastic Mesh GCS"),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            present_mode: wgpu::PresentMode::AutoNoVsync,
            desired_maximum_frame_latency: Some(1),
            ..Default::default()
        },
        ..Default::default()
    };

    eframe::run_native(
        "ISDC 2027 Elastic Mesh GCS",
        native_options,
        Box::new(move |cc| Ok(Box::new(GcsApp::new(cc, buf_rx, pwr_tx)))),
    )
}
