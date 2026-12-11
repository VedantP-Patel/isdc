//! Layer 5 (UI): Zero-Clone Adaptive Dual-Camera WGPU/egui Tactical Cockpit (`gcs-ui`)

pub mod anim;
pub mod theme;

use anim::{compute_drop_reticle_offset_m, SpringF32};
use bytemuck::{Pod, Zeroable};
use eframe::egui;
use gcs_autopilot::{predict_hover_seconds_remaining, MissionAssistantState, OperatingMode};
use gcs_protocol::{
    DetectionBoxSet, KillSwitchState, LoraInterlockFrame, NodeCapabilityBeacon,
    NormalizedTelemetry, PowerProfile,
};
use gcs_scheduler::{AssignmentTable, MeshTopologyRole};
use gcs_vision::phone_bridge::LiveFrame;
use gcs_vision::postprocess::build_mars_report;
use gcs_vision::recorder::{BookmarkRecord, FlightRecorder};
use gcs_vision::{compute_loupe_roi, VisionPipelineConfig};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use triple_buffer::Output;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CameraLayoutMode {
    Pip,
    SplitH,
    SplitV,
    Focus70_30,
    Cam1Only,
    Cam2Only,
}

impl CameraLayoutMode {
    pub fn label(self) -> &'static str {
        match self {
            CameraLayoutMode::Pip => "PiP",
            CameraLayoutMode::SplitH => "Split H",
            CameraLayoutMode::SplitV => "Split V",
            CameraLayoutMode::Focus70_30 => "70/30",
            CameraLayoutMode::Cam1Only => "C1",
            CameraLayoutMode::Cam2Only => "C2",
        }
    }
    pub fn next(self) -> Self {
        match self {
            CameraLayoutMode::Pip => CameraLayoutMode::SplitH,
            CameraLayoutMode::SplitH => CameraLayoutMode::SplitV,
            CameraLayoutMode::SplitV => CameraLayoutMode::Focus70_30,
            CameraLayoutMode::Focus70_30 => CameraLayoutMode::Cam1Only,
            CameraLayoutMode::Cam1Only => CameraLayoutMode::Cam2Only,
            CameraLayoutMode::Cam2Only => CameraLayoutMode::Pip,
        }
    }
    pub fn as_f32(self) -> f32 {
        match self {
            CameraLayoutMode::Pip => 0.0,
            CameraLayoutMode::SplitH => 1.0,
            CameraLayoutMode::SplitV => 2.0,
            CameraLayoutMode::Focus70_30 => 3.0,
            CameraLayoutMode::Cam1Only => 4.0,
            CameraLayoutMode::Cam2Only => 5.0,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ShaderUpscalerMode {
    Linear,
    RcasOnly,
    FsrEasuRcas,
}

impl ShaderUpscalerMode {
    pub fn as_f32(self) -> f32 {
        match self {
            ShaderUpscalerMode::Linear => 0.0,
            ShaderUpscalerMode::RcasOnly => 1.0,
            ShaderUpscalerMode::FsrEasuRcas => 2.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HudSnapshot {
    pub telemetry: NormalizedTelemetry,
    pub detections: DetectionBoxSet,
    pub lora: LoraInterlockFrame,
    pub nodes: Vec<NodeCapabilityBeacon>,
    pub assignments: AssignmentTable,
    pub mode: OperatingMode,
    pub local_power_profile: PowerProfile,
    pub panel_hz: u16,
    pub peer_lost_banner: Option<String>,
    pub cam1_label: String,
    pub cam2_label: String,
    pub cam1_frame: Option<Arc<LiveFrame>>,
    pub cam2_frame: Option<Arc<LiveFrame>>,
    pub rc_channels: [u16; 8],
    pub mavlink_packets: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HudShaderUniforms {
    time_sec: f32,
    width: f32,
    height: f32,
    roll_rad: f32,
    pitch_rad: f32,
    reticle_dx_norm: f32,
    reticle_dy_norm: f32,
    rcas_sharpness: f32,
    loupe_roi: [f32; 4],
    pip_rect: [f32; 4],
    show_loupe: f32,
    alert_level: f32,
    has_cam1: f32,
    has_cam2: f32,
    layout_mode: f32,
    upscaler_mode: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
    _pad4: f32,
    _pad5: f32,
    _pad6: f32,
}

struct HudShaderResources {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    cam_tex_format: wgpu::TextureFormat,
    cam1_tex: wgpu::Texture,
    cam1_size: (u32, u32),
    cam1_seq: u64,
    cam2_tex: wgpu::Texture,
    cam2_size: (u32, u32),
    cam2_seq: u64,
}

impl HudShaderResources {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ISDC Dual-Cam HUD Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/hud_pipeline.wgsl").into()),
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("HUD Uniforms"),
            size: std::mem::size_of::<HudShaderUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Cam Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let cam_tex_format = if target_format.is_srgb() {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let cam1_tex = Self::create_cam_texture(device, 4, 4, cam_tex_format, "Cam1");
        let cam2_tex = Self::create_cam_texture(device, 4, 4, cam_tex_format, "Cam2");
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HUD BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bind_group = Self::create_bind_group(device, &bgl, &uniform_buffer, &cam1_tex, &cam2_tex, &sampler);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("HUD Pipeline Layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("HUD Pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        Self {
            pipeline,
            bgl,
            bind_group,
            uniform_buffer,
            sampler,
            cam_tex_format,
            cam1_tex,
            cam1_size: (4, 4),
            cam1_seq: 0,
            cam2_tex,
            cam2_size: (4, 4),
            cam2_seq: 0,
        }
    }

    fn create_cam_texture(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        label: &str,
    ) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn create_bind_group(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        cam1_tex: &wgpu::Texture,
        cam2_tex: &wgpu::Texture,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        let v1 = cam1_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let v2 = cam2_tex.create_view(&wgpu::TextureViewDescriptor::default());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("HUD BG"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&v1) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&v2) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        })
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum ActiveTab {
    FlightHud,
    MapAndMission,
    BenchAndLogs,
    Settings,
}

pub struct GcsApp {
    rx: Output<HudSnapshot>,
    power_override_tx: std::sync::mpsc::Sender<PowerProfile>,
    cam_swap_tx: std::sync::mpsc::Sender<bool>,
    start_time: Instant,
    last_frame: Instant,
    roll_spring: SpringF32,
    pitch_spring: SpringF32,
    reticle_x_spring: SpringF32,
    reticle_y_spring: SpringF32,
    mission: MissionAssistantState,
    vision_cfg: VisionPipelineConfig,
    upscaler_mode: ShaderUpscalerMode,
    output_dir: String,
    mavlink_port: u16,
    active_tab: ActiveTab,
    layout_mode: CameraLayoutMode,
    swapped_cams: bool,
    show_loupe: bool,
    pinned_target_id: Option<u32>,
    recording: bool,
    recorder: Option<FlightRecorder>,
    recorded_bookmarks: Vec<BookmarkRecord>,
    export_status: Option<String>,
    pip_pos_norm: [f32; 2],
    pip_size_norm: [f32; 2],
    fps_ema: f32,
    agl_history: VecDeque<f32>,
    vibe_history: VecDeque<f32>,
    motor_test_pct: [f32; 4],
}

impl GcsApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        rx: Output<HudSnapshot>,
        power_override_tx: std::sync::mpsc::Sender<PowerProfile>,
        cam_swap_tx: std::sync::mpsc::Sender<bool>,
    ) -> Self {
        theme::apply_tactical_theme(&cc.egui_ctx);
        if let Some(rs) = cc.wgpu_render_state.as_ref() {
            let res = HudShaderResources::new(&rs.device, rs.target_format);
            rs.renderer.write().callback_resources.insert(res);
        }
        Self {
            rx,
            power_override_tx,
            cam_swap_tx,
            start_time: Instant::now(),
            last_frame: Instant::now(),
            roll_spring: SpringF32::new(0.0),
            pitch_spring: SpringF32::new(0.0),
            reticle_x_spring: SpringF32::new(0.0),
            reticle_y_spring: SpringF32::new(0.0),
            mission: MissionAssistantState::default(),
            vision_cfg: VisionPipelineConfig::default(),
            upscaler_mode: ShaderUpscalerMode::FsrEasuRcas,
            output_dir: "./isdc_recordings".to_string(),
            mavlink_port: 14550,
            active_tab: ActiveTab::FlightHud,
            layout_mode: CameraLayoutMode::Pip,
            swapped_cams: false,
            show_loupe: true,
            pinned_target_id: None,
            recording: false,
            recorder: None,
            recorded_bookmarks: Vec::new(),
            export_status: None,
            pip_pos_norm: [0.018, 0.69],
            pip_size_norm: [0.26, 0.28],
            fps_ema: 60.0,
            agl_history: VecDeque::with_capacity(120),
            vibe_history: VecDeque::with_capacity(120),
            motor_test_pct: [0.0; 4],
        }
    }
}

fn draw_pill_label(painter: &egui::Painter, pos: egui::Pos2, text: &str, text_col: egui::Color32) {
    let font = egui::FontId::monospace(11.0);
    let galley = painter.layout_no_wrap(text.to_string(), font, text_col);
    let rect = egui::Rect::from_min_size(pos, galley.size() + egui::vec2(12.0, 6.0));
    painter.rect_filled(rect, 3.0, egui::Color32::from_rgba_unmultiplied(11, 15, 20, 215));
    painter.rect_stroke(rect, 3.0, egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE));
    painter.galley(pos + egui::vec2(6.0, 3.0), galley, text_col);
}

impl eframe::App for GcsApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().max(0.001);
        self.last_frame = now;

        // Zero-clone borrow from TripleBuffer!
        let snap = self.rx.read();
        let inst_fps = (1.0 / dt).min(snap.panel_hz.max(30) as f32);
        self.fps_ema = self.fps_ema * 0.92 + inst_fps * 0.08;

        if self.agl_history.len() >= 120 {
            self.agl_history.pop_front();
        }
        self.agl_history.push_back(snap.telemetry.agl_ft);
        if self.vibe_history.len() >= 120 {
            self.vibe_history.pop_front();
        }
        self.vibe_history.push_back(snap.telemetry.vibration_peak);

        let reduced_motion = snap.local_power_profile == PowerProfile::Eco;

        if ctx.input(|i| i.key_pressed(egui::Key::F9)) {
            let next = match snap.local_power_profile {
                PowerProfile::CompetitionMax => PowerProfile::Auto,
                PowerProfile::Auto => PowerProfile::Eco,
                PowerProfile::Eco => PowerProfile::CompetitionMax,
            };
            let _ = self.power_override_tx.send(next);
        }

        let roll = self.roll_spring.step(snap.telemetry.roll_rad, dt, 22.0, reduced_motion);
        let pitch = self.pitch_spring.step(snap.telemetry.pitch_rad, dt, 22.0, reduced_motion);
        let [dx_m, dy_m] = compute_drop_reticle_offset_m(
            snap.telemetry.agl_ft,
            snap.telemetry.vx_mps,
            snap.telemetry.vy_mps,
            snap.telemetry.wind_vx_mps,
            snap.telemetry.wind_vy_mps,
            0.25,
        );
        let rx_norm = self.reticle_x_spring.step((dx_m * 0.04).clamp(-0.35, 0.35), dt, 16.0, reduced_motion);
        let ry_norm = self.reticle_y_spring.step((dy_m * 0.04).clamp(-0.35, 0.35), dt, 16.0, reduced_motion);

        // 3-Zone Tactical Top Command Bar
        egui::TopBottomPanel::top("top_cockpit_bar")
            .frame(egui::Frame::none().fill(theme::BG_PANEL).inner_margin(egui::Margin::symmetric(12.0, 6.0)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    // Zone 1: Brand + AGL + Mesh
                    ui.colored_label(theme::TEXT_PRIMARY, egui::RichText::new("ISDC-GCS").strong().size(14.0));
                    let agl = snap.telemetry.agl_ft;
                    let (agl_col, agl_tag) = if agl >= 25.0 {
                        (theme::SEMANTIC_CRIT, "CEILING!")
                    } else if agl >= 22.0 {
                        (theme::SEMANTIC_WARN, "WARN")
                    } else {
                        (theme::SEMANTIC_SAFE, "OK")
                    };
                    ui.colored_label(
                        agl_col,
                        egui::RichText::new(format!("AGL {agl:04.1}FT [{agl_tag}]")).monospace().strong(),
                    );
                    ui.colored_label(
                        theme::SEMANTIC_MESH,
                        egui::RichText::new(format!("{} | {}Hz | {:.0}FPS", snap.assignments.local_role.label(), snap.panel_hz, self.fps_ema)).monospace(),
                    );
                    ui.separator();

                    // Zone 2: Camera Layout + Swap + Loupe + 1-Click REC
                    for lm in [
                        CameraLayoutMode::Pip,
                        CameraLayoutMode::SplitH,
                        CameraLayoutMode::SplitV,
                        CameraLayoutMode::Focus70_30,
                        CameraLayoutMode::Cam1Only,
                        CameraLayoutMode::Cam2Only,
                    ] {
                        if ui.selectable_label(self.layout_mode == lm, lm.label()).clicked() {
                            self.layout_mode = lm;
                        }
                    }
                    if ui.button("Swap").clicked() {
                        self.swapped_cams = !self.swapped_cams;
                        let _ = self.cam_swap_tx.send(self.swapped_cams);
                    }
                    if ui.selectable_label(self.show_loupe, "Loupe").clicked() {
                        self.show_loupe = !self.show_loupe;
                    }
                    let rec_label = if self.recording { "REC ON" } else { "REC" };
                    let rec_btn = egui::Button::new(
                        egui::RichText::new(rec_label)
                            .monospace()
                            .color(if self.recording { theme::SEMANTIC_CRIT } else { theme::TEXT_PRIMARY }),
                    );
                    if ui.add(rec_btn).clicked() {
                        self.recording = !self.recording;
                        if self.recording && self.recorder.is_none() {
                            let path = PathBuf::from(&self.output_dir).join("telemetry_bookmarks.jsonl");
                            self.recorder = Some(FlightRecorder::spawn(path));
                        }
                    }

                    // Zone 3: Power Toggle + Navigation Tabs
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.selectable_value(&mut self.active_tab, ActiveTab::Settings, "Settings");
                        ui.selectable_value(&mut self.active_tab, ActiveTab::BenchAndLogs, "Bench");
                        ui.selectable_value(&mut self.active_tab, ActiveTab::MapAndMission, "Map & Mission");
                        ui.selectable_value(&mut self.active_tab, ActiveTab::FlightHud, "HUD");
                        if ui.button(format!("PWR:{}", snap.local_power_profile.label())).clicked() {
                            let next = match snap.local_power_profile {
                                PowerProfile::CompetitionMax => PowerProfile::Auto,
                                PowerProfile::Auto => PowerProfile::Eco,
                                PowerProfile::Eco => PowerProfile::CompetitionMax,
                            };
                            let _ = self.power_override_tx.send(next);
                        }
                    });
                });
            });

        match self.active_tab {
            ActiveTab::Settings => {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.heading("Vision, Super-Resolution & Output Settings");
                    ui.add_space(8.0);
                    ui.group(|ui| {
                        ui.strong("Active GPU Video Pipeline");
                        ui.colored_label(theme::SEMANTIC_SAFE, "12-Tap Catmull-Rom EASU + Luma-Adaptive RCAS: ACTIVE (Built-in, All GPUs)");
                        ui.colored_label(theme::SEMANTIC_MESH, "True-Color sRGB/Unorm Pass-Through: ACTIVE");
                    });
                    ui.add_space(8.0);
                    ui.group(|ui| {
                        ui.strong("Shader Pipeline Controls");
                        ui.horizontal(|ui| {
                            ui.label("Upscaler Mode:");
                            ui.selectable_value(&mut self.upscaler_mode, ShaderUpscalerMode::Linear, "Linear (Off)");
                            ui.selectable_value(&mut self.upscaler_mode, ShaderUpscalerMode::RcasOnly, "RCAS Sharpen");
                            ui.selectable_value(&mut self.upscaler_mode, ShaderUpscalerMode::FsrEasuRcas, "12-Tap EASU + RCAS");
                        });
                        ui.add(egui::Slider::new(&mut self.vision_cfg.rcas_sharpness, 0.0..=1.0).text("RCAS Sharpness"));
                        ui.add(egui::Slider::new(&mut self.vision_cfg.loupe_zoom, 2.0..=6.0).text("Target Loupe Zoom (x)"));
                    });
                    ui.add_space(8.0);
                    ui.group(|ui| {
                        ui.strong("Recording Output & MAVLink Telemetry");
                        ui.horizontal(|ui| {
                            ui.label("Recording Output Folder:");
                            ui.text_edit_singleline(&mut self.output_dir);
                        });
                        ui.monospace(format!("MAVLink v2 UDP Listener: 0.0.0.0:{} ({} packets rx)", self.mavlink_port, snap.mavlink_packets));
                    });
                });
            }
            ActiveTab::MapAndMission => {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.columns(2, |cols| {
                        cols[0].heading("Tactical 2D GPS & 50m Survey Map");
                        let (map_rect, _) = cols[0].allocate_exact_size(egui::vec2(cols[0].available_width(), 360.0), egui::Sense::hover());
                        let p = cols[0].painter_at(map_rect);
                        p.rect_filled(map_rect, 4.0, theme::BG_CANVAS);
                        p.rect_stroke(map_rect, 4.0, egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE));
                        let c = map_rect.center();
                        p.circle_stroke(c, 130.0, egui::Stroke::new(1.5_f32, theme::SEMANTIC_MESH));
                        p.circle_stroke(c, 65.0, egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE));
                        p.circle_filled(c, 5.0, theme::SEMANTIC_SAFE);
                        p.text(c + egui::vec2(8.0, -6.0), egui::Align2::LEFT_CENTER, "HOME / 50m SURVEY", egui::FontId::monospace(10.0), theme::SEMANTIC_MESH);

                        cols[1].heading("ISDC 2027 Legal Mission Assistant");
                        cols[1].group(|ui| {
                            ui.strong("Science Mission — 3 Zones & 30cm Drop");
                            for z in 1..=3u8 {
                                let count = self.mission.zone_samples[(z - 1) as usize];
                                ui.horizontal(|ui| {
                                    let col = if count >= 2 { theme::SEMANTIC_SAFE } else { theme::SEMANTIC_WARN };
                                    ui.colored_label(col, format!("Zone {z}: {count}/2 samples"));
                                    if ui.button(format!("Bookmark Z{z}")).clicked() {
                                        self.mission.record_zone_sample(z);
                                        let rec = BookmarkRecord::from_telemetry(
                                            self.start_time.elapsed().as_millis() as u64,
                                            &format!("science_zone_{z}"),
                                            &snap.telemetry,
                                        );
                                        self.recorded_bookmarks.push(rec.clone());
                                        if let Some(ref mut r) = self.recorder {
                                            r.push_bookmark(rec);
                                        }
                                    }
                                });
                            }
                        });
                        cols[1].add_space(6.0);
                        cols[1].group(|ui| {
                            ui.strong("Tech Mission & 15-Min Mars Export");
                            ui.horizontal(|ui| {
                                if ui.button("Solar BEFORE").clicked() { self.mission.solar_before_captured = true; }
                                if ui.button("Solar AFTER").clicked() { self.mission.solar_after_captured = true; }
                                if ui.button("Log Object").clicked() { self.mission.vicinity_objects_logged += 1; }
                            });
                            ui.add_space(4.0);
                            if ui.button("Export 15-Min Mars Report (JSON)").clicked() {
                                let rows = build_mars_report(&self.recorded_bookmarks);
                                let out_path = PathBuf::from(&self.output_dir).join("mars_presentation_report.json");
                                if let Some(parent) = out_path.parent() {
                                    let _ = std::fs::create_dir_all(parent);
                                }
                                if let Ok(json) = serde_json::to_string_pretty(&rows) {
                                    if std::fs::write(&out_path, json).is_ok() {
                                        self.export_status = Some(format!("Exported {} rows -> {}", rows.len(), out_path.display()));
                                    }
                                }
                            }
                            if let Some(ref msg) = self.export_status {
                                ui.colored_label(theme::SEMANTIC_SAFE, msg);
                            }
                        });
                    });
                });
            }
            ActiveTab::BenchAndLogs => {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.heading("Mission Planner Bench, Live Waveforms & RC Monitor");
                    ui.add_space(6.0);
                    ui.columns(2, |cols| {
                        cols[0].group(|ui| {
                            ui.strong("Live Phone / Autopilot Sensors");
                            let t = &snap.telemetry;
                            ui.monospace(format!("Roll: {:+6.1}°  Pitch: {:+6.1}°  Yaw: {:+6.1}°",
                                t.roll_rad.to_degrees(), t.pitch_rad.to_degrees(), t.yaw_rad.to_degrees()));
                            ui.monospace(format!("Vibe: {:.3} m/s²  AGL: {:.1} ft  MAVLink: {}", t.vibration_peak, t.agl_ft, snap.mavlink_packets));
                            ui.monospace(format!("GPS: {:.6}, {:.6}  Bat: {}%", t.gps_lat, t.gps_lon, t.battery_remaining_pct));
                        });
                        cols[1].group(|ui| {
                            ui.strong("Live RC_CHANNELS (Ch1–Ch8 PWM)");
                            for (i, &pwm) in snap.rc_channels.iter().enumerate() {
                                let frac = ((pwm as f32 - 1000.0) / 1000.0).clamp(0.0, 1.0);
                                ui.horizontal(|ui| {
                                    ui.monospace(format!("CH{}: {pwm:4}", i + 1));
                                    ui.add(egui::ProgressBar::new(frac).desired_width(160.0));
                                });
                            }
                        });
                    });
                    ui.add_space(8.0);
                    ui.group(|ui| {
                        ui.strong("Rolling AGL (Green) & Vibration (Cyan) Telemetry Waveform");
                        let (w_rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 110.0), egui::Sense::hover());
                        let p = ui.painter_at(w_rect);
                        p.rect_filled(w_rect, 4.0, theme::BG_CANVAS);
                        p.rect_stroke(w_rect, 4.0, egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE));
                        if self.agl_history.len() > 1 {
                            let n = (self.agl_history.len() - 1) as f32;
                            let pts_agl: Vec<egui::Pos2> = self.agl_history.iter().enumerate().map(|(i, &v)| {
                                let x = w_rect.left() + (i as f32 / n) * w_rect.width();
                                let y = w_rect.bottom() - ((v / 30.0).clamp(0.0, 1.0)) * w_rect.height();
                                egui::pos2(x, y)
                            }).collect();
                            p.add(egui::Shape::line(pts_agl, egui::Stroke::new(1.8_f32, theme::SEMANTIC_SAFE)));
                        }
                        if self.vibe_history.len() > 1 {
                            let n = (self.vibe_history.len() - 1) as f32;
                            let pts_vibe: Vec<egui::Pos2> = self.vibe_history.iter().enumerate().map(|(i, &v)| {
                                let x = w_rect.left() + (i as f32 / n) * w_rect.width();
                                let y = w_rect.bottom() - ((v / 5.0).clamp(0.0, 1.0)) * w_rect.height();
                                egui::pos2(x, y)
                            }).collect();
                            p.add(egui::Shape::line(pts_vibe, egui::Stroke::new(1.5_f32, theme::SEMANTIC_TARGET)));
                        }
                    });
                    ui.add_space(8.0);
                    ui.group(|ui| {
                        ui.strong("ESC Motor Spin-Test (Requires --bench-mode & IN865 LoRa ARMED_OK)");
                        let enabled = snap.mode == OperatingMode::BenchAndPitStop;
                        if !enabled {
                            ui.colored_label(theme::SEMANTIC_WARN, "LOCKED in Competition Read-Only Mode. Restart with --bench-mode to unlock.");
                        }
                        ui.add_enabled_ui(enabled, |ui| {
                            ui.horizontal(|ui| {
                                for m in 0..4 {
                                    ui.add(egui::Slider::new(&mut self.motor_test_pct[m], 0.0..=25.0).text(format!("M{}", m + 1)));
                                }
                                if ui.button("STOP ALL").clicked() {
                                    self.motor_test_pct = [0.0; 4];
                                }
                            });
                        });
                    });
                });
            }
            ActiveTab::FlightHud => {
                let show_sidebar = snap.assignments.local_role != MeshTopologyRole::PilotPrimary;
                if show_sidebar {
                    egui::SidePanel::left("mesh_sidebar")
                        .min_width(245.0)
                        .max_width(275.0)
                        .default_width(250.0)
                        .resizable(false)
                        .frame(egui::Frame::none().fill(theme::BG_PANEL).inner_margin(10.0))
                        .show(ctx, |ui| {
                            // 25 ft AGL Vertical Safety Bar
                            ui.horizontal(|ui| {
                                let (bar_rect, _) = ui.allocate_exact_size(egui::vec2(14.0, 96.0), egui::Sense::hover());
                                let bp = ui.painter_at(bar_rect);
                                bp.rect_filled(bar_rect, 2.0, theme::BG_CANVAS);
                                let frac = (snap.telemetry.agl_ft / 28.0).clamp(0.0, 1.0);
                                let fill_h = frac * bar_rect.height();
                                let col = if snap.telemetry.agl_ft >= 25.0 {
                                    theme::SEMANTIC_CRIT
                                } else if snap.telemetry.agl_ft >= 22.0 {
                                    theme::SEMANTIC_WARN
                                } else {
                                    theme::SEMANTIC_SAFE
                                };
                                bp.rect_filled(
                                    egui::Rect::from_min_max(
                                        egui::pos2(bar_rect.left(), bar_rect.bottom() - fill_h),
                                        bar_rect.max,
                                    ),
                                    2.0,
                                    col,
                                );
                                // 25ft ceiling tick
                                let y25 = bar_rect.bottom() - (25.0 / 28.0) * bar_rect.height();
                                bp.line_segment([egui::pos2(bar_rect.left(), y25), egui::pos2(bar_rect.right(), y25)], egui::Stroke::new(1.5_f32, theme::SEMANTIC_CRIT));

                                ui.vertical(|ui| {
                                    ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("QUICK TELEMETRY").strong().size(11.0));
                                    let hover_s = predict_hover_seconds_remaining(&snap.telemetry, 0.018, 5200.0);
                                    egui::Grid::new("quick_telem_grid")
                                        .num_columns(2)
                                        .spacing([6.0, 5.0])
                                        .min_col_width(92.0)
                                        .show(ui, |ui| {
                                            ui.group(|ui| {
                                                ui.set_min_width(86.0);
                                                ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("AGL (25ft max)").size(9.5));
                                                ui.monospace(egui::RichText::new(format!("{:.1} ft", snap.telemetry.agl_ft)).strong());
                                            });
                                            ui.group(|ui| {
                                                ui.set_min_width(86.0);
                                                ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("GND SPD").size(9.5));
                                                ui.monospace(egui::RichText::new(format!("{:.1} m/s", snap.telemetry.vx_mps)).strong());
                                            });
                                            ui.end_row();
                                            ui.group(|ui| {
                                                ui.set_min_width(86.0);
                                                ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("HOVER EST").size(9.5));
                                                ui.monospace(egui::RichText::new(format!("{:.0} s", hover_s)).strong());
                                            });
                                            ui.group(|ui| {
                                                ui.set_min_width(86.0);
                                                ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("VIBE").size(9.5));
                                                ui.monospace(egui::RichText::new(format!("{:.2} m/s²", snap.telemetry.vibration_peak)).strong());
                                            });
                                            ui.end_row();
                                        });
                                });
                            });

                            ui.add_space(8.0);
                            ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("PHONE / FC IMU").strong().size(11.0));
                            ui.monospace(format!(
                                "R:{:+.0}°  P:{:+.0}°  Y:{:+.0}°",
                                snap.telemetry.roll_rad.to_degrees(),
                                snap.telemetry.pitch_rad.to_degrees(),
                                snap.telemetry.yaw_rad.to_degrees()
                            ));

                            ui.add_space(8.0);
                            ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("DETECTION CHIPS (Click to Lock Loupe)").strong().size(10.5));
                            ui.monospace(format!("{:.1} ms | {} targets", snap.detections.inference_ms, snap.detections.boxes.len()));
                            for b in &snap.detections.boxes {
                                let is_pinned = self.pinned_target_id == Some(b.id);
                                if ui
                                    .selectable_label(
                                        is_pinned,
                                        egui::RichText::new(format!("#{} {} ({:.0}%)", b.id, b.label, b.confidence * 100.0))
                                            .monospace()
                                            .color(theme::SEMANTIC_TARGET),
                                    )
                                    .clicked()
                                {
                                    self.pinned_target_id = if is_pinned { None } else { Some(b.id) };
                                }
                            }

                            ui.add_space(8.0);
                            ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("ELASTIC MESH").strong().size(11.0));
                            for n in &snap.nodes {
                                ui.monospace(format!("{} | {} | {}Hz", n.hostname, n.power_profile.label(), snap.panel_hz));
                            }
                        });
                }

                egui::CentralPanel::default()
                    .frame(egui::Frame::none().fill(theme::BG_CANVAS))
                    .show(ctx, |ui| {
                        let rect = ui.available_rect_before_wrap();
                        let loupe_roi = if let Some(pid) = self.pinned_target_id {
                            snap.detections
                                .boxes
                                .iter()
                                .find(|b| b.id == pid)
                                .map(|b| {
                                    let cx = 0.5 * (b.bbox_norm[0] + b.bbox_norm[2]);
                                    let cy = 0.5 * (b.bbox_norm[1] + b.bbox_norm[3]);
                                    let half = (0.5 / self.vision_cfg.loupe_zoom.max(1.5)).clamp(0.05, 0.45);
                                    let x0 = (cx - half).clamp(0.0, 1.0 - 2.0 * half);
                                    let y0 = (cy - half).clamp(0.0, 1.0 - 2.0 * half);
                                    [x0, y0, x0 + 2.0 * half, y0 + 2.0 * half]
                                })
                                .or_else(|| compute_loupe_roi(&snap.detections, self.vision_cfg.loupe_zoom))
                        } else {
                            compute_loupe_roi(&snap.detections, self.vision_cfg.loupe_zoom)
                        }
                        .unwrap_or([0.375, 0.375, 0.625, 0.625]);

                        let alert_level = if snap.telemetry.agl_ft >= 25.0 || snap.lora.state == KillSwitchState::Triggered {
                            2.0
                        } else if snap.telemetry.agl_ft >= 22.0 || snap.peer_lost_banner.is_some() {
                            1.0
                        } else {
                            0.0
                        };
                        let pip_rect_norm = [
                            self.pip_pos_norm[0],
                            self.pip_pos_norm[1],
                            (self.pip_pos_norm[0] + self.pip_size_norm[0]).min(0.99),
                            (self.pip_pos_norm[1] + self.pip_size_norm[1]).min(0.99),
                        ];

                        if self.layout_mode == CameraLayoutMode::Pip && snap.cam2_frame.is_some() {
                            let pip_screen = egui::Rect::from_min_max(
                                egui::pos2(rect.left() + pip_rect_norm[0] * rect.width(), rect.top() + pip_rect_norm[1] * rect.height()),
                                egui::pos2(rect.left() + pip_rect_norm[2] * rect.width(), rect.top() + pip_rect_norm[3] * rect.height()),
                            );
                            let resp = ui.interact(pip_screen, ui.id().with("pip_drag"), egui::Sense::click_and_drag());
                            if resp.dragged() {
                                let d = resp.drag_delta();
                                self.pip_pos_norm[0] = (self.pip_pos_norm[0] + d.x / rect.width().max(1.0)).clamp(0.01, 0.99 - self.pip_size_norm[0]);
                                self.pip_pos_norm[1] = (self.pip_pos_norm[1] + d.y / rect.height().max(1.0)).clamp(0.01, 0.99 - self.pip_size_norm[1]);
                            }
                            if resp.double_clicked() {
                                self.swapped_cams = !self.swapped_cams;
                                let _ = self.cam_swap_tx.send(self.swapped_cams);
                            }
                            if resp.hovered() {
                                ctx.set_cursor_icon(egui::CursorIcon::Grab);
                                let scroll_y = ctx.input(|i| i.raw_scroll_delta.y);
                                if scroll_y.abs() > 0.1 {
                                    let scale_delta = scroll_y * 0.0004;
                                    self.pip_size_norm[0] = (self.pip_size_norm[0] + scale_delta).clamp(0.15, 0.45);
                                    self.pip_size_norm[1] = (self.pip_size_norm[0] * 1.08).clamp(0.16, 0.48);
                                    self.pip_pos_norm[0] = self.pip_pos_norm[0].clamp(0.01, 0.99 - self.pip_size_norm[0]);
                                    self.pip_pos_norm[1] = self.pip_pos_norm[1].clamp(0.01, 0.99 - self.pip_size_norm[1]);
                                }
                            }
                        }

                        let uniforms = HudShaderUniforms {
                            time_sec: self.start_time.elapsed().as_secs_f32(),
                            width: rect.width(),
                            height: rect.height(),
                            roll_rad: roll,
                            pitch_rad: pitch,
                            reticle_dx_norm: rx_norm,
                            reticle_dy_norm: ry_norm,
                            rcas_sharpness: self.vision_cfg.rcas_sharpness,
                            loupe_roi,
                            pip_rect: pip_rect_norm,
                            show_loupe: if self.show_loupe && snap.cam1_frame.is_some() { 1.0 } else { 0.0 },
                            alert_level,
                            has_cam1: if snap.cam1_frame.is_some() { 1.0 } else { 0.0 },
                            has_cam2: if snap.cam2_frame.is_some() { 1.0 } else { 0.0 },
                            layout_mode: self.layout_mode.as_f32(),
                            upscaler_mode: self.upscaler_mode.as_f32(),
                            _pad1: 0.0,
                            _pad2: 0.0,
                            _pad3: 0.0,
                            _pad4: 0.0,
                            _pad5: 0.0,
                            _pad6: 0.0,
                        };

                        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                            rect,
                            HudPaintCallback {
                                uniforms,
                                cam1_frame: snap.cam1_frame.clone(),
                                cam2_frame: snap.cam2_frame.clone(),
                            },
                        ));

                        draw_pill_label(ui.painter(), egui::pos2(rect.left() + 12.0, rect.top() + 10.0), &format!("CAM 1: {}", snap.cam1_label), theme::SEMANTIC_MESH);
                        let hdg_deg = snap.telemetry.yaw_rad.to_degrees().rem_euclid(360.0);
                        draw_pill_label(ui.painter(), egui::pos2(rect.center().x - 36.0, rect.top() + 10.0), &format!("HDG {hdg_deg:03.0}°"), theme::TEXT_PRIMARY);

                        if self.layout_mode == CameraLayoutMode::Pip && snap.cam2_frame.is_some() {
                            draw_pill_label(
                                ui.painter(),
                                egui::pos2(
                                    rect.left() + (self.pip_pos_norm[0] + 0.005) * rect.width(),
                                    rect.top() + (self.pip_pos_norm[1] + 0.008) * rect.height(),
                                ),
                                &format!("CAM 2: {} (Drag / 2xClick)", snap.cam2_label),
                                theme::SEMANTIC_TARGET,
                            );
                        } else if self.layout_mode == CameraLayoutMode::SplitH {
                            draw_pill_label(ui.painter(), egui::pos2(rect.left() + rect.width() * 0.51, rect.top() + 10.0), &format!("CAM 2: {}", snap.cam2_label), theme::SEMANTIC_TARGET);
                        } else if self.layout_mode == CameraLayoutMode::SplitV {
                            draw_pill_label(ui.painter(), egui::pos2(rect.left() + 12.0, rect.top() + rect.height() * 0.51 + 6.0), &format!("CAM 2: {}", snap.cam2_label), theme::SEMANTIC_TARGET);
                        } else if self.layout_mode == CameraLayoutMode::Focus70_30 {
                            draw_pill_label(ui.painter(), egui::pos2(rect.left() + rect.width() * 0.71, rect.top() + 10.0), &format!("CAM 2: {}", snap.cam2_label), theme::SEMANTIC_TARGET);
                        }

                        if self.show_loupe && snap.cam1_frame.is_some() && self.layout_mode != CameraLayoutMode::Focus70_30 && self.layout_mode != CameraLayoutMode::Cam2Only {
                            draw_pill_label(
                                ui.painter(),
                                egui::pos2(rect.left() + rect.width() * 0.765, rect.top() + rect.height() * 0.085),
                                &format!("{:.1}x TARGET LOUPE", self.vision_cfg.loupe_zoom),
                                theme::SEMANTIC_TARGET,
                            );
                        }

                        let draw_w = match self.layout_mode {
                            CameraLayoutMode::SplitH => rect.width() * 0.5,
                            CameraLayoutMode::Focus70_30 => rect.width() * 0.7,
                            _ => rect.width(),
                        };
                        let draw_h = if self.layout_mode == CameraLayoutMode::SplitV { rect.height() * 0.5 } else { rect.height() };
                        for b in &snap.detections.boxes {
                            let x0 = rect.left() + b.bbox_norm[0] * draw_w;
                            let y0 = rect.top() + b.bbox_norm[1] * draw_h;
                            let x1 = rect.left() + b.bbox_norm[2] * draw_w;
                            let y1 = rect.top() + b.bbox_norm[3] * draw_h;
                            let c_len = ((x1 - x0).min(y1 - y0) * 0.25).clamp(8.0, 20.0);
                            let st = egui::Stroke::new(2.0_f32, theme::SEMANTIC_TARGET);
                            let p = ui.painter();
                            p.line_segment([egui::pos2(x0, y0), egui::pos2(x0 + c_len, y0)], st);
                            p.line_segment([egui::pos2(x0, y0), egui::pos2(x0, y0 + c_len)], st);
                            p.line_segment([egui::pos2(x1, y0), egui::pos2(x1 - c_len, y0)], st);
                            p.line_segment([egui::pos2(x1, y0), egui::pos2(x1, y0 + c_len)], st);
                            p.line_segment([egui::pos2(x0, y1), egui::pos2(x0 + c_len, y1)], st);
                            p.line_segment([egui::pos2(x0, y1), egui::pos2(x0, y1 - c_len)], st);
                            p.line_segment([egui::pos2(x1, y1), egui::pos2(x1 - c_len, y1)], st);
                            p.line_segment([egui::pos2(x1, y1), egui::pos2(x1, y1 - c_len)], st);
                            draw_pill_label(
                                p,
                                egui::pos2(x0, (y0 - 22.0).max(rect.top() + 34.0)),
                                &format!("#{} {} {:.0}%", b.id, b.label, b.confidence * 100.0),
                                theme::SEMANTIC_TARGET,
                            );
                        }

                        let hover_sec = predict_hover_seconds_remaining(&snap.telemetry, 0.018, 5200.0);
                        egui::Area::new(egui::Id::new("telem_pill"))
                            .anchor(egui::Align2::RIGHT_BOTTOM, [-12.0, -12.0])
                            .show(ctx, |ui| {
                                egui::Frame::none()
                                    .fill(egui::Color32::from_rgba_unmultiplied(12, 16, 22, 225))
                                    .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE))
                                    .inner_margin(9.0)
                                    .rounding(4.0)
                                    .show(ui, |ui| {
                                        ui.colored_label(
                                            theme::TEXT_PRIMARY,
                                            egui::RichText::new(format!(
                                                "BAT {}S {:.2}V ({:.0}s) | MAV {} | GPS {:.4},{:.4}",
                                                snap.telemetry.battery_cells,
                                                snap.telemetry.battery_v,
                                                hover_sec,
                                                snap.mavlink_packets,
                                                snap.telemetry.gps_lat,
                                                snap.telemetry.gps_lon,
                                            ))
                                            .monospace()
                                            .size(11.5),
                                        );
                                        let ks_col = if snap.lora.link_healthy { theme::SEMANTIC_SAFE } else { theme::SEMANTIC_CRIT };
                                        ui.colored_label(
                                            ks_col,
                                            egui::RichText::new(format!(
                                                "IN865 {:.1}MHz | RSSI {}dBm | {:?}",
                                                snap.lora.freq_mhz, snap.lora.rssi_dbm, snap.lora.state
                                            ))
                                            .monospace()
                                            .size(11.5),
                                        );
                                    });
                            });
                    });
            }
        }

        let interval_ms = match snap.local_power_profile {
            PowerProfile::Eco => 33,
            _ => (1000 / snap.panel_hz.max(30) as u64).max(6),
        };
        ctx.request_repaint_after(std::time::Duration::from_millis(interval_ms));
    }
}

struct HudPaintCallback {
    uniforms: HudShaderUniforms,
    cam1_frame: Option<Arc<LiveFrame>>,
    cam2_frame: Option<Arc<LiveFrame>>,
}

impl egui_wgpu::CallbackTrait for HudPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(res) = resources.get_mut::<HudShaderResources>() {
            let mut rebound = false;
            if let Some(ref f) = self.cam1_frame {
                if f.seq != res.cam1_seq && f.width > 0 && f.height > 0 {
                    if res.cam1_size != (f.width, f.height) {
                        res.cam1_tex = HudShaderResources::create_cam_texture(device, f.width, f.height, res.cam_tex_format, "Cam1");
                        res.cam1_size = (f.width, f.height);
                        rebound = true;
                    }
                    queue.write_texture(
                        wgpu::ImageCopyTexture { texture: &res.cam1_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                        &f.rgba,
                        wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(4 * f.width), rows_per_image: Some(f.height) },
                        wgpu::Extent3d { width: f.width, height: f.height, depth_or_array_layers: 1 },
                    );
                    res.cam1_seq = f.seq;
                }
            }
            if let Some(ref f) = self.cam2_frame {
                if f.seq != res.cam2_seq && f.width > 0 && f.height > 0 {
                    if res.cam2_size != (f.width, f.height) {
                        res.cam2_tex = HudShaderResources::create_cam_texture(device, f.width, f.height, res.cam_tex_format, "Cam2");
                        res.cam2_size = (f.width, f.height);
                        rebound = true;
                    }
                    queue.write_texture(
                        wgpu::ImageCopyTexture { texture: &res.cam2_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                        &f.rgba,
                        wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(4 * f.width), rows_per_image: Some(f.height) },
                        wgpu::Extent3d { width: f.width, height: f.height, depth_or_array_layers: 1 },
                    );
                    res.cam2_seq = f.seq;
                }
            }
            if rebound {
                res.bind_group = HudShaderResources::create_bind_group(
                    device,
                    &res.bgl,
                    &res.uniform_buffer,
                    &res.cam1_tex,
                    &res.cam2_tex,
                    &res.sampler,
                );
            }
            queue.write_buffer(&res.uniform_buffer, 0, bytemuck::bytes_of(&self.uniforms));
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(res) = resources.get::<HudShaderResources>() {
            render_pass.set_pipeline(&res.pipeline);
            render_pass.set_bind_group(0, &res.bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }
    }
}
