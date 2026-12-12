//! Universal Self-Contained Ground Control Station Binary (`isdc-gcs.exe`)

use clap::{Parser, ValueEnum};
use eframe::egui;
use gcs_autopilot::{
    load_installed_mp_metadata, MavlinkUdpReader, MultiSourcePositions, OperatingMode, ParamMetaItem,
    WindState,
};
use gcs_mesh::MeshTransport;
use gcs_protocol::{
    stream_id, DetectionBoxSet, GpuTier, LoraInterlockFrame, MeshMessage, NodeCapabilityBeacon,
    NormalizedTelemetry, PowerProfile, MESH_PORT,
};
use gcs_scheduler::{compute_assignments, query_display_refresh_hz, query_system_power};
use gcs_ui::{BenchCommand, GcsApp, HudSnapshot};
use gcs_vision::camera::spawn_laptop_webcam;
use gcs_vision::detector::{LiveDetector, TemporalBoxSmoother};
use gcs_vision::edge_rx::EdgeRpiLink;
use gcs_vision::phone_bridge::{setup_adb_reverse_and_open, spawn_phone_bridge, LiveFrame};
use gcs_vision::simulated_detections;
use mimalloc::MiMalloc;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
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
    #[arg(long)]
    bench_mode: bool,
    #[arg(long, value_enum, default_value = "max")]
    power_profile: CliPowerProfile,
    #[arg(long)]
    simulate: bool,
    /// Enable USB Phone Bridge (adb reverse tcp:8088) + Laptop Webcam + Async ONNX Detection
    #[arg(long)]
    phone_bridge: bool,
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
            cam1_label: "SIMULATED MARS".to_string(),
            cam2_label: "OFFLINE".to_string(),
            cam1_frame: None,
            cam2_frame: None,
            rc_channels: [1500; 8],
            mavlink_packets: 0,
            fc_params: std::collections::HashMap::new(),
            fc_statustext: None,
            servo_outputs: [1500; 8],
            vibe_xyz: [0.0; 3],
            vibe_clipping: [0; 3],
            ekf_pos_var: 0.0,
            ekf_vel_var: 0.0,
            ekf_compass_var: 0.0,
            mav_msg_stats: Vec::new(),
            telem_history: Vec::new(),
            edge_mode_b: false,
            wind: WindState::default(),
            r_int_ohm: 0.025,
            link_latency_ms: 0.0,
            rangefinder_m: 0.0,
            multi_pos: MultiSourcePositions::default(),
            adsb_targets: Vec::new(),
            mp_param_meta: None,
            cam1_fps: 0.0,
            cam2_fps: 0.0,
        }
    };

    let (mut buf_tx, buf_rx) = TripleBuffer::new(&initial_snapshot).split();
    let (pwr_tx, pwr_rx) = std::sync::mpsc::channel::<PowerProfile>();
    let (swap_tx, swap_rx) = std::sync::mpsc::channel::<bool>();
    let (bench_tx, bench_rx) = std::sync::mpsc::channel::<BenchCommand>();

    let phone_state = if cli.phone_bridge {
        let st = spawn_phone_bridge(8088);
        setup_adb_reverse_and_open(8088);
        Some(st)
    } else {
        None
    };
    let laptop_cam = if cli.phone_bridge {
        Some(spawn_laptop_webcam(0))
    } else {
        None
    };
    let mut edge_rpi = EdgeRpiLink::spawn(5600);

    // Shared slots for decoupled async AI inference (pauses automatically on non-HUD tabs)
    let hud_active = Arc::new(AtomicBool::new(true));
    let ai_input_frame: Arc<Mutex<Option<(u8, Arc<LiveFrame>)>>> = Arc::new(Mutex::new(None));
    let ai_output_boxes: Arc<Mutex<DetectionBoxSet>> = Arc::new(Mutex::new(DetectionBoxSet {
        frame_id: 0,
        inference_ms: 0.0,
        boxes: Vec::new(),
    }));

    if cli.phone_bridge {
        let ai_in = Arc::clone(&ai_input_frame);
        let ai_out = Arc::clone(&ai_output_boxes);
        let ai_hud_on = Arc::clone(&hud_active);
        std::thread::Builder::new()
            .name("gcs-ai-detector".to_string())
            .spawn(move || {
                let onnx_path = [
                    Path::new("../models/stage1_search.onnx"),
                    Path::new("models/stage1_search.onnx"),
                ]
                .into_iter()
                .find(|p| p.exists());
                let detector = LiveDetector::load(onnx_path);
                let mut smoother = TemporalBoxSmoother::new();
                let mut last_seq = 0u64;
                loop {
                    if ai_hud_on.load(Ordering::Relaxed) {
                        let next_item = ai_in.lock().ok().and_then(|g| g.clone());
                        if let Some((cam_id, frame)) = next_item {
                            if frame.seq != last_seq {
                                last_seq = frame.seq;
                                let mut res = detector.detect(&frame, cam_id);
                                res.boxes = smoother.smooth(res.boxes);
                                if let Ok(mut out) = ai_out.lock() {
                                    *out = res;
                                }
                            }
                        }
                    }
                    // Pace AI to ~8 Hz so CPU stays cool and video stays silky smooth
                    std::thread::sleep(Duration::from_millis(120));
                }
            })
            .ok();
    }

    // Dedicated 0.5 Hz LoRa USB COM poller (never block or spam Windows PnP on the video loop!)
    let latest_lora = Arc::new(Mutex::new(LoraInterlockFrame::default()));
    let mp_meta_slot: Arc<Mutex<Option<Arc<Vec<ParamMetaItem>>>>> = Arc::new(Mutex::new(None));
    {
        let meta_slot = Arc::clone(&mp_meta_slot);
        std::thread::Builder::new()
            .name("gcs-mp-xml-loader".to_string())
            .spawn(move || {
                let items = Arc::new(load_installed_mp_metadata());
                if let Ok(mut g) = meta_slot.lock() {
                    *g = Some(items);
                }
            })
            .ok();
    }
    {
        let lora_slot = Arc::clone(&latest_lora);
        std::thread::Builder::new()
            .name("gcs-lora-poller".to_string())
            .spawn(move || loop {
                if let Some(frame) = gcs_lora_bridge::probe_and_read_once(local_node_id) {
                    if let Ok(mut g) = lora_slot.lock() {
                        *g = frame;
                    }
                }
                std::thread::sleep(Duration::from_millis(2000));
            })
            .ok();
    }

    std::thread::Builder::new()
        .name("gcs-mesh-loop".to_string())
        .spawn(move || {
            let mut mesh = MeshTransport::new(local_node_id, MESH_PORT);
            let mut mav_udp = MavlinkUdpReader::bind(14550);
            let mut power_profile = initial_power;
            let mut swapped = false;
            let mut edge_mode_b = false;
            let start = Instant::now();
            let mut frame_id = 0u64;
            let mut cached_mav_pkts = u64::MAX;
            let mut cached_mav_stats = Vec::new();
            let mut cached_telem_hist = Vec::new();
            let mut c1_last_seq = 0u64;
            let mut c2_last_seq = 0u64;
            let mut c1_frames_win = 0u32;
            let mut c2_frames_win = 0u32;
            let mut cam_fps_tick = Instant::now();
            let mut cam1_fps = 0.0f32;
            let mut cam2_fps = 0.0f32;
            let mut last_beacon = Instant::now() - Duration::from_secs(1);
            let mut last_sys_poll = Instant::now() - Duration::from_secs(5);
            let mut sys_pwr = query_system_power();
            let mut panel_hz = query_display_refresh_hz();

            let mut home_alt_m: Option<f32> = None;
            loop {
                while let Ok(p) = pwr_rx.try_recv() {
                    power_profile = p;
                }
                while let Ok(s) = swap_rx.try_recv() {
                    swapped = s;
                }
                while let Ok(cmd) = bench_rx.try_recv() {
                    let lora = latest_lora.lock().map(|g| g.clone()).unwrap_or_default();
                    match cmd {
                        BenchCommand::RequestParams => {
                            let _ = mav_udp.send_param_request_list(mode);
                        }
                        BenchCommand::SetParam(name, val) => {
                            let _ = mav_udp.send_param_set(mode, &name, val);
                        }
                        BenchCommand::PreflightCal { gyro, mag, accel, radio } => {
                            let _ = mav_udp.send_preflight_cal(mode, gyro, mag, accel, radio);
                        }
                        BenchCommand::MotorTest { motor_1based, throttle_pct, duration_s } => {
                            let _ = mav_udp.send_motor_test(mode, &lora, motor_1based, throttle_pct, duration_s);
                        }
                        BenchCommand::SetServo { servo_1based, pwm_us } => {
                            let _ = mav_udp.send_servo_set(mode, servo_1based, pwm_us);
                        }
                        BenchCommand::SetEdgeModeB(b) => {
                            edge_mode_b = b;
                            edge_rpi.set_rf_mode(b);
                        }
                        BenchCommand::UploadMission(wps) => {
                            let _ = mav_udp.send_mission_upload(mode, &wps);
                        }
                        BenchCommand::RebootFc => {
                            let _ = mav_udp.send_reboot_fc(mode);
                        }
                    }
                }
                if last_sys_poll.elapsed() >= Duration::from_secs(2) {
                    last_sys_poll = Instant::now();
                    sys_pwr = query_system_power();
                    panel_hz = query_display_refresh_hz();
                }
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
                    panel_hz,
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
                mav_udp.poll_into(&mut telem);
                if cli.simulate {
                    telem.agl_ft = 15.0 + (t * 0.6).sin() * 8.5;
                    telem.roll_rad = (t * 0.9).sin() * 0.14;
                    telem.pitch_rad = (t * 0.7).cos() * 0.08;
                    telem.vx_mps = (t * 0.5).sin() * 1.8;
                }

                if let Some(ref ps) = phone_state {
                    if let Ok(guard) = ps.latest_sensors.lock() {
                        if let Some(ref s) = *guard {
                            telem.roll_rad = s.roll_deg.to_radians();
                            telem.pitch_rad = s.pitch_deg.to_radians();
                            telem.yaw_rad = s.yaw_deg.to_radians();
                            let accel_mag = (s.ax * s.ax + s.ay * s.ay + s.az * s.az).sqrt();
                            telem.vibration_peak = (accel_mag - 9.81).abs();
                            if let (Some(lat), Some(lon)) = (s.lat, s.lon) {
                                telem.gps_lat = lat;
                                telem.gps_lon = lon;
                            }
                            if let Some(alt_m) = s.alt_m {
                                let base = *home_alt_m.get_or_insert(alt_m);
                                telem.agl_ft = ((alt_m - base) * 3.28084).max(0.0);
                            }
                            if let Some(spd) = s.speed_mps {
                                telem.vx_mps = spd.max(0.0);
                                telem.vy_mps = 0.0;
                            }
                            if let Some(bp) = s.battery_pct {
                                telem.battery_remaining_pct = bp;
                            }
                        }
                    }
                }

                let phone_frame = phone_state
                    .as_ref()
                    .and_then(|ps| ps.latest_frame.lock().ok().and_then(|g| g.clone()))
                    .or_else(|| edge_rpi.latest_frame.lock().ok().and_then(|g| g.clone()));
                let laptop_frame = laptop_cam
                    .as_ref()
                    .and_then(|lc| lc.lock().ok().and_then(|g| g.clone()));

                let (cam1_label, cam1_frame, cam2_label, cam2_frame) = match (swapped, phone_frame, laptop_frame) {
                    (false, Some(pf), Some(lf)) => ("PHONE NADIR".to_string(), Some(pf), "LAPTOP FPV".to_string(), Some(lf)),
                    (false, Some(pf), None) => ("PHONE NADIR".to_string(), Some(pf), "LAPTOP OFFLINE".to_string(), None),
                    (false, None, Some(lf)) => ("LAPTOP FPV (Phone Offline)".to_string(), Some(lf), "PHONE OFFLINE".to_string(), None),
                    (true, Some(pf), Some(lf)) => ("LAPTOP FPV".to_string(), Some(lf), "PHONE NADIR".to_string(), Some(pf)),
                    (true, None, Some(lf)) => ("LAPTOP FPV".to_string(), Some(lf), "PHONE OFFLINE".to_string(), None),
                    (true, Some(pf), None) => ("PHONE NADIR (Laptop Offline)".to_string(), Some(pf), "LAPTOP OFFLINE".to_string(), None),
                    (_, None, None) => ("SIMULATED MARS".to_string(), None, "OFFLINE".to_string(), None),
                };

                if let Some(ref f) = cam1_frame {
                    if f.seq != c1_last_seq {
                        c1_last_seq = f.seq;
                        c1_frames_win += 1;
                    }
                    if let Ok(mut slot) = ai_input_frame.lock() {
                        *slot = Some((0, Arc::clone(f)));
                    }
                }
                if let Some(ref f) = cam2_frame {
                    if f.seq != c2_last_seq {
                        c2_last_seq = f.seq;
                        c2_frames_win += 1;
                    }
                }
                let cam_dt = cam_fps_tick.elapsed().as_secs_f32();
                if cam_dt >= 1.0 {
                    cam1_fps = c1_frames_win as f32 / cam_dt;
                    cam2_fps = c2_frames_win as f32 / cam_dt;
                    c1_frames_win = 0;
                    c2_frames_win = 0;
                    cam_fps_tick = Instant::now();
                }

                let mut detections = if cli.phone_bridge {
                    ai_output_boxes.lock().map(|g| g.clone()).unwrap_or_else(|_| DetectionBoxSet {
                        frame_id,
                        inference_ms: 0.0,
                        boxes: Vec::new(),
                    })
                } else {
                    simulated_detections(frame_id, t)
                };
                if edge_mode_b || detections.boxes.is_empty() {
                    if let Ok(eb_guard) = edge_rpi.latest_boxes.lock() {
                        if let Some(ref eb) = *eb_guard {
                            if !eb.boxes.is_empty() {
                                detections = eb.clone();
                            }
                        }
                    }
                }

                let nodes = vec![local_node];
                let assignments = compute_assignments(&nodes, local_node_id);
                let lora = latest_lora.lock().map(|g| g.clone()).unwrap_or_default();

                if mav_udp.packets_rx != cached_mav_pkts {
                    cached_mav_pkts = mav_udp.packets_rx;
                    cached_mav_stats = mav_udp.msg_stats.values().cloned().collect();
                    cached_mav_stats.sort_by(|a, b| a.name.cmp(&b.name));
                    cached_telem_hist = mav_udp.history.iter().copied().collect();
                }
                let mav_msg_stats = cached_mav_stats.clone();
                let telem_history = cached_telem_hist.clone();

                buf_tx.write(HudSnapshot {
                    telemetry: telem,
                    detections,
                    lora,
                    nodes,
                    assignments,
                    mode,
                    local_power_profile: power_profile,
                    panel_hz,
                    peer_lost_banner: None,
                    cam1_label,
                    cam2_label,
                    cam1_frame,
                    cam2_frame,
                    rc_channels: mav_udp.rc_channels,
                    mavlink_packets: mav_udp.packets_rx,
                    fc_params: mav_udp.params.clone(),
                    fc_statustext: mav_udp.last_statustext.clone(),
                    servo_outputs: mav_udp.servo_outputs,
                    vibe_xyz: mav_udp.vibe_xyz,
                    vibe_clipping: mav_udp.vibe_clipping,
                    ekf_pos_var: mav_udp.ekf_pos_var,
                    ekf_vel_var: mav_udp.ekf_vel_var,
                    ekf_compass_var: mav_udp.ekf_compass_var,
                    mav_msg_stats,
                    telem_history,
                    edge_mode_b,
                    wind: mav_udp.wind,
                    r_int_ohm: mav_udp.r_int_ohm,
                    link_latency_ms: mav_udp.link_latency_ms,
                    rangefinder_m: mav_udp.rangefinder_m,
                    multi_pos: mav_udp.multi_pos.clone(),
                    adsb_targets: mav_udp.adsb_targets.clone(),
                    mp_param_meta: mp_meta_slot.lock().ok().and_then(|g| g.clone()),
                    cam1_fps,
                    cam2_fps,
                });
                frame_id += 1;
                std::thread::sleep(Duration::from_millis(8));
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
        Box::new(move |cc| Ok(Box::new(GcsApp::new(cc, buf_rx, pwr_tx, swap_tx, bench_tx, hud_active)))),
    )
}
