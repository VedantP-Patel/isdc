//! Layer 5 (UI): 1:1 Bento Cockpit WGPU/egui Tactical GCS (`gcs-ui`)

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
use gcs_scheduler::AssignmentTable;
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
    video_photo_mode: bool,
    frame_line_idx: usize,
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
            video_photo_mode: true,
            frame_line_idx: 1,
            pinned_target_id: None,
            recording: false,
            recorder: None,
            recorded_bookmarks: Vec::new(),
            export_status: None,
            pip_pos_norm: [0.22, 0.66],
            pip_size_norm: [0.24, 0.28],
            fps_ema: 60.0,
            agl_history: VecDeque::with_capacity(120),
            vibe_history: VecDeque::with_capacity(120),
            motor_test_pct: [0.0; 4],
        }
    }
}

fn draw_pill_label(painter: &egui::Painter, pos: egui::Pos2, text: &str, text_col: egui::Color32) {
    let font = egui::FontId::monospace(10.5);
    let galley = painter.layout_no_wrap(text.to_string(), font, text_col);
    let rect = egui::Rect::from_min_size(pos, galley.size() + egui::vec2(10.0, 5.0));
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgba_unmultiplied(13, 14, 16, 210));
    painter.rect_stroke(rect, 4.0, egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE));
    painter.galley(pos + egui::vec2(5.0, 2.5), galley, text_col);
}

fn bento_card() -> egui::Frame {
    egui::Frame::none()
        .fill(theme::BG_PANEL)
        .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE))
        .rounding(14.0)
        .inner_margin(14.0)
}

fn draw_compass_dial(ui: &mut egui::Ui, heading_deg: f32, lat: f64, lon: f64) {
    ui.vertical_centered(|ui| {
        let badge = egui::Button::new(
            egui::RichText::new(format!("{heading_deg:03.0}°"))
                .strong()
                .color(egui::Color32::WHITE)
                .size(13.0),
        )
        .fill(theme::SEMANTIC_MESH)
        .rounding(6.0);
        ui.add_enabled(false, badge);
        ui.add_space(4.0);

        let size = ui.available_width().min(ui.available_height() - 22.0).clamp(110.0, 175.0);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
        let p = ui.painter_at(rect);
        let c = rect.center();
        let r = size * 0.44;
        p.circle_stroke(c, r, egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE));

        for deg in (0..360).step_by(10) {
            let rad = (deg as f32 - heading_deg).to_radians() - std::f32::consts::FRAC_PI_2;
            let major = deg % 30 == 0;
            let r_in = if major { r - 8.0 } else { r - 4.0 };
            let p0 = c + egui::vec2(rad.cos() * r_in, rad.sin() * r_in);
            let p1 = c + egui::vec2(rad.cos() * r, rad.sin() * r);
            p.line_segment(
                [p0, p1],
                egui::Stroke::new(if major { 1.4_f32 } else { 0.8_f32 }, if deg == 0 { theme::SEMANTIC_CRIT } else { theme::TEXT_MUTED }),
            );
            if major {
                let lr = r - 17.0;
                let lp = c + egui::vec2(rad.cos() * lr, rad.sin() * lr);
                p.text(
                    lp,
                    egui::Align2::CENTER_CENTER,
                    format!("{deg}"),
                    egui::FontId::proportional(9.0),
                    theme::TEXT_MUTED,
                );
            }
        }
        // Center aircraft arrow
        let tip = c + egui::vec2(0.0, -14.0);
        let left = c + egui::vec2(-8.0, 10.0);
        let mid = c + egui::vec2(0.0, 5.0);
        let right = c + egui::vec2(8.0, 10.0);
        p.add(egui::Shape::convex_polygon(
            vec![tip, right, mid, left],
            theme::TEXT_PRIMARY,
            egui::Stroke::NONE,
        ));
        ui.add_space(2.0);
        ui.colored_label(
            theme::TEXT_MUTED,
            egui::RichText::new(format!("{lat:.4}° N  {lon:.4}° E")).monospace().size(10.0),
        );
    });
}

impl eframe::App for GcsApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().max(0.001);
        self.last_frame = now;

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

        // 1:1 Far-Left Vertical Icon Rail
        egui::SidePanel::left("bento_icon_rail")
            .exact_width(56.0)
            .resizable(false)
            .frame(egui::Frame::none().fill(theme::BG_RAIL).inner_margin(egui::Margin::symmetric(8.0, 14.0)))
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.colored_label(theme::TEXT_PRIMARY, egui::RichText::new("ISDC").strong().size(13.0));
                    ui.add_space(18.0);
                    let nav_btn = |ui: &mut egui::Ui, label: &str, active: bool| -> bool {
                        let fill = if active { egui::Color32::WHITE } else { egui::Color32::TRANSPARENT };
                        let fg = if active { theme::BG_CANVAS } else { theme::TEXT_MUTED };
                        ui.add(
                            egui::Button::new(egui::RichText::new(label).strong().size(11.0).color(fg))
                                .fill(fill)
                                .rounding(8.0)
                                .min_size(egui::vec2(38.0, 36.0)),
                        )
                        .clicked()
                    };
                    if nav_btn(ui, "HUD", self.active_tab == ActiveTab::FlightHud) {
                        self.active_tab = ActiveTab::FlightHud;
                    }
                    ui.add_space(6.0);
                    if nav_btn(ui, "MAP", self.active_tab == ActiveTab::MapAndMission) {
                        self.active_tab = ActiveTab::MapAndMission;
                    }
                    ui.add_space(6.0);
                    if nav_btn(ui, "LOG", self.active_tab == ActiveTab::BenchAndLogs) {
                        self.active_tab = ActiveTab::BenchAndLogs;
                    }
                    ui.add_space(6.0);
                    if nav_btn(ui, "CFG", self.active_tab == ActiveTab::Settings) {
                        self.active_tab = ActiveTab::Settings;
                    }
                    ui.add_space(24.0);
                    let rec_col = if self.recording { theme::SEMANTIC_CRIT } else { theme::TEXT_MUTED };
                    if ui
                        .add(
                            egui::Button::new(egui::RichText::new("REC").size(10.0).color(rec_col))
                                .fill(theme::BG_ELEVATED)
                                .rounding(8.0)
                                .min_size(egui::vec2(38.0, 32.0)),
                        )
                        .clicked()
                    {
                        self.recording = !self.recording;
                        if self.recording && self.recorder.is_none() {
                            let path = PathBuf::from(&self.output_dir).join("telemetry_bookmarks.jsonl");
                            self.recorder = Some(FlightRecorder::spawn(path));
                        }
                    }
                    ui.add_space(6.0);
                    if ui
                        .add(
                            egui::Button::new(egui::RichText::new("PWR").size(10.0).color(theme::SEMANTIC_WARN))
                                .fill(theme::BG_ELEVATED)
                                .rounding(8.0)
                                .min_size(egui::vec2(38.0, 32.0)),
                        )
                        .clicked()
                    {
                        let next = match snap.local_power_profile {
                            PowerProfile::CompetitionMax => PowerProfile::Auto,
                            PowerProfile::Auto => PowerProfile::Eco,
                            PowerProfile::Eco => PowerProfile::CompetitionMax,
                        };
                        let _ = self.power_override_tx.send(next);
                    }
                });
            });

        match self.active_tab {
            ActiveTab::Settings => {
                egui::CentralPanel::default()
                    .frame(egui::Frame::none().fill(theme::BG_CANVAS).inner_margin(14.0))
                    .show(ctx, |ui| {
                        bento_card().show(ui, |ui| {
                            ui.heading("Vision, Super-Resolution & Output Settings");
                            ui.add_space(8.0);
                            ui.colored_label(theme::SEMANTIC_SAFE, "Noise-Gated EASU + Halo-Free RCAS: ACTIVE (Built-in, All GPUs)");
                            ui.colored_label(theme::SEMANTIC_MESH, "True-Color sRGB/Unorm Pass-Through: ACTIVE");
                            ui.add_space(8.0);
                            ui.horizontal(|ui| {
                                ui.label("Upscaler Mode:");
                                ui.selectable_value(&mut self.upscaler_mode, ShaderUpscalerMode::Linear, "Linear (Off)");
                                ui.selectable_value(&mut self.upscaler_mode, ShaderUpscalerMode::RcasOnly, "RCAS Sharpen");
                                ui.selectable_value(&mut self.upscaler_mode, ShaderUpscalerMode::FsrEasuRcas, "EASU + RCAS");
                            });
                            ui.add(egui::Slider::new(&mut self.vision_cfg.rcas_sharpness, 0.0..=1.0).text("RCAS Sharpness"));
                            ui.add(egui::Slider::new(&mut self.vision_cfg.loupe_zoom, 2.0..=6.0).text("Target Loupe Zoom (x)"));
                            ui.horizontal(|ui| {
                                ui.label("Recording Output Folder:");
                                ui.text_edit_singleline(&mut self.output_dir);
                            });
                            ui.monospace(format!("MAVLink v2 UDP Listener: 0.0.0.0:{} ({} packets rx)", self.mavlink_port, snap.mavlink_packets));
                        });
                    });
            }
            ActiveTab::MapAndMission => {
                egui::CentralPanel::default()
                    .frame(egui::Frame::none().fill(theme::BG_CANVAS).inner_margin(14.0))
                    .show(ctx, |ui| {
                        ui.columns(2, |cols| {
                            bento_card().show(&mut cols[0], |ui| {
                                ui.heading("Tactical 2D GPS & 50m Survey Map");
                                let (map_rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 360.0), egui::Sense::hover());
                                let p = ui.painter_at(map_rect);
                                p.rect_filled(map_rect, 8.0, theme::BG_CANVAS);
                                let c = map_rect.center();
                                p.circle_stroke(c, 130.0, egui::Stroke::new(1.5_f32, theme::SEMANTIC_MESH));
                                p.circle_stroke(c, 65.0, egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE));
                                p.circle_filled(c, 5.0, theme::SEMANTIC_SAFE);
                                p.text(c + egui::vec2(8.0, -6.0), egui::Align2::LEFT_CENTER, "HOME / 50m SURVEY", egui::FontId::monospace(10.0), theme::SEMANTIC_MESH);
                            });
                            bento_card().show(&mut cols[1], |ui| {
                                ui.heading("ISDC 2027 Legal Mission Assistant");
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
                                ui.add_space(10.0);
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
                egui::CentralPanel::default()
                    .frame(egui::Frame::none().fill(theme::BG_CANVAS).inner_margin(14.0))
                    .show(ctx, |ui| {
                        bento_card().show(ui, |ui| {
                            ui.heading("Rolling Telemetry Waveforms & RC Channels");
                            let (w_rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 130.0), egui::Sense::hover());
                            let p = ui.painter_at(w_rect);
                            p.rect_filled(w_rect, 8.0, theme::BG_CANVAS);
                            if self.agl_history.len() > 1 {
                                let n = (self.agl_history.len() - 1) as f32;
                                let pts: Vec<egui::Pos2> = self.agl_history.iter().enumerate().map(|(i, &v)| {
                                    egui::pos2(w_rect.left() + (i as f32 / n) * w_rect.width(), w_rect.bottom() - (v / 30.0).clamp(0.0, 1.0) * w_rect.height())
                                }).collect();
                                p.add(egui::Shape::line(pts, egui::Stroke::new(1.8_f32, theme::SEMANTIC_SAFE)));
                            }
                            ui.add_space(8.0);
                            for (i, &pwm) in snap.rc_channels.iter().enumerate() {
                                let frac = ((pwm as f32 - 1000.0) / 1000.0).clamp(0.0, 1.0);
                                ui.horizontal(|ui| {
                                    ui.monospace(format!("CH{}: {pwm:4}", i + 1));
                                    ui.add(egui::ProgressBar::new(frac).desired_width(220.0));
                                });
                            }
                        });
                    });
            }
            ActiveTab::FlightHud => {
                // 1:1 Bento 2x2 Layout
                egui::CentralPanel::default()
                    .frame(egui::Frame::none().fill(theme::BG_CANVAS).inner_margin(12.0))
                    .show(ctx, |ui| {
                        let total = ui.available_size();
                        let right_w = 290.0_f32.min(total.x * 0.28);
                        let left_w = (total.x - right_w - 12.0).max(320.0);
                        let bottom_h = 205.0_f32.min(total.y * 0.34);
                        let top_h = (total.y - bottom_h - 12.0).max(220.0);

                        ui.horizontal(|ui| {
                            // LEFT COLUMN: Top Video Bento Card + Bottom Telemetry/Controls Bento Card
                            ui.vertical(|ui| {
                                ui.set_width(left_w);

                                // TOP-LEFT CARD: Live Video + Left Translucent Frosted Overlay + Detections + PiP + 4x Loupe
                                let (vid_rect, _) = ui.allocate_exact_size(egui::vec2(left_w, top_h), egui::Sense::hover());
                                let loupe_roi = if let Some(pid) = self.pinned_target_id {
                                    snap.detections.boxes.iter().find(|b| b.id == pid).map(|b| {
                                        let cx = 0.5 * (b.bbox_norm[0] + b.bbox_norm[2]);
                                        let cy = 0.5 * (b.bbox_norm[1] + b.bbox_norm[3]);
                                        let half = (0.5 / self.vision_cfg.loupe_zoom.max(1.5)).clamp(0.05, 0.45);
                                        let x0 = (cx - half).clamp(0.0, 1.0 - 2.0 * half);
                                        let y0 = (cy - half).clamp(0.0, 1.0 - 2.0 * half);
                                        [x0, y0, x0 + 2.0 * half, y0 + 2.0 * half]
                                    }).or_else(|| compute_loupe_roi(&snap.detections, self.vision_cfg.loupe_zoom))
                                } else {
                                    compute_loupe_roi(&snap.detections, self.vision_cfg.loupe_zoom)
                                }.unwrap_or([0.375, 0.375, 0.625, 0.625]);

                                let alert_level = if snap.telemetry.agl_ft >= 25.0 || snap.lora.state == KillSwitchState::Triggered {
                                    2.0
                                } else if snap.telemetry.agl_ft >= 22.0 {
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
                                        egui::pos2(vid_rect.left() + pip_rect_norm[0] * vid_rect.width(), vid_rect.top() + pip_rect_norm[1] * vid_rect.height()),
                                        egui::pos2(vid_rect.left() + pip_rect_norm[2] * vid_rect.width(), vid_rect.top() + pip_rect_norm[3] * vid_rect.height()),
                                    );
                                    let resp = ui.interact(pip_screen, ui.id().with("pip_drag"), egui::Sense::click_and_drag());
                                    if resp.dragged() {
                                        let d = resp.drag_delta();
                                        self.pip_pos_norm[0] = (self.pip_pos_norm[0] + d.x / vid_rect.width().max(1.0)).clamp(0.18, 0.99 - self.pip_size_norm[0]);
                                        self.pip_pos_norm[1] = (self.pip_pos_norm[1] + d.y / vid_rect.height().max(1.0)).clamp(0.02, 0.99 - self.pip_size_norm[1]);
                                    }
                                    if resp.double_clicked() {
                                        self.swapped_cams = !self.swapped_cams;
                                        let _ = self.cam_swap_tx.send(self.swapped_cams);
                                    }
                                    if resp.hovered() {
                                        ctx.set_cursor_icon(egui::CursorIcon::Grab);
                                        let scroll_y = ctx.input(|i| i.raw_scroll_delta.y);
                                        if scroll_y.abs() > 0.1 {
                                            self.pip_size_norm[0] = (self.pip_size_norm[0] + scroll_y * 0.0004).clamp(0.14, 0.42);
                                            self.pip_size_norm[1] = (self.pip_size_norm[0] * 1.15).clamp(0.16, 0.45);
                                        }
                                    }
                                }

                                let uniforms = HudShaderUniforms {
                                    time_sec: self.start_time.elapsed().as_secs_f32(),
                                    width: vid_rect.width(),
                                    height: vid_rect.height(),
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
                                    _pad1: 0.0, _pad2: 0.0, _pad3: 0.0, _pad4: 0.0, _pad5: 0.0, _pad6: 0.0,
                                };
                                ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                                    vid_rect,
                                    HudPaintCallback {
                                        uniforms,
                                        cam1_frame: snap.cam1_frame.clone(),
                                        cam2_frame: snap.cam2_frame.clone(),
                                    },
                                ));

                                // Outer rounded frame border on video card
                                ui.painter().rect_stroke(vid_rect, 14.0, egui::Stroke::new(1.5_f32, theme::BORDER_HAIRLINE));

                                // 1:1 Left Translucent Frosted Overlay Strip inside Video Card
                                let strip_rect = egui::Rect::from_min_max(
                                    vid_rect.min,
                                    egui::pos2(vid_rect.left() + 142.0, vid_rect.bottom()),
                                );
                                ui.painter().rect_filled(
                                    strip_rect,
                                    egui::Rounding { nw: 14.0, sw: 14.0, ne: 0.0, se: 0.0 },
                                    egui::Color32::from_rgba_unmultiplied(18, 22, 28, 175),
                                );
                                let sp = ui.painter();
                                sp.text(strip_rect.min + egui::vec2(16.0, 16.0), egui::Align2::LEFT_TOP, "EASU+RCAS", egui::FontId::proportional(12.0), theme::TEXT_PRIMARY);
                                sp.text(strip_rect.min + egui::vec2(16.0, 44.0), egui::Align2::LEFT_TOP, &format!("720p • {:.0}FPS", self.fps_ema), egui::FontId::monospace(11.0), theme::SEMANTIC_WARN);
                                sp.text(strip_rect.min + egui::vec2(16.0, 72.0), egui::Align2::LEFT_TOP, &format!("SHARP {:.2}", self.vision_cfg.rcas_sharpness), egui::FontId::monospace(10.0), theme::TEXT_MUTED);

                                // R / G / B / Y Quick Detection & Zone Pills
                                let pill_defs = [("Z1", theme::SEMANTIC_CRIT), ("Z2", theme::SEMANTIC_SAFE), ("Z3", theme::SEMANTIC_MESH), ("AI", theme::SEMANTIC_WARN)];
                                for (idx, (lbl, col)) in pill_defs.iter().enumerate() {
                                    let px = strip_rect.left() + 14.0 + (idx % 2) as f32 * 58.0;
                                    let py = strip_rect.top() + 108.0 + (idx / 2) as f32 * 28.0;
                                    let pr = egui::Rect::from_min_size(egui::pos2(px, py), egui::vec2(52.0, 22.0));
                                    sp.rect_filled(pr, 4.0, egui::Color32::from_rgba_unmultiplied(28, 32, 40, 220));
                                    sp.circle_filled(egui::pos2(px + 10.0, py + 11.0), 3.5, *col);
                                    sp.text(egui::pos2(px + 20.0, py + 11.0), egui::Align2::LEFT_CENTER, *lbl, egui::FontId::monospace(10.0), theme::TEXT_PRIMARY);
                                }

                                // H2.85 / AGL + Live Histogram Bars at bottom of Left Strip
                                sp.text(egui::pos2(strip_rect.left() + 16.0, strip_rect.bottom() - 88.0), egui::Align2::LEFT_TOP, &format!("AGL {:.1}ft", snap.telemetry.agl_ft), egui::FontId::monospace(12.0), theme::TEXT_PRIMARY);
                                for i in 0..16 {
                                    let bx = strip_rect.left() + 14.0 + i as f32 * 7.0;
                                    let h_frac = 0.25 + 0.65 * ((i as f32 * 0.45 + self.start_time.elapsed().as_secs_f32() * 1.8).sin() * 0.5 + 0.5);
                                    let bh = h_frac * 46.0;
                                    sp.rect_filled(
                                        egui::Rect::from_min_max(egui::pos2(bx, strip_rect.bottom() - 16.0 - bh), egui::pos2(bx + 5.0, strip_rect.bottom() - 16.0)),
                                        1.0,
                                        egui::Color32::from_rgba_unmultiplied(235, 240, 248, 210),
                                    );
                                }

                                // Camera & Loupe Pills + Yellow Detection Corner Brackets
                                draw_pill_label(sp, egui::pos2(vid_rect.left() + 154.0, vid_rect.top() + 12.0), &format!("CAM 1: {}", snap.cam1_label), theme::SEMANTIC_MESH);
                                if self.layout_mode == CameraLayoutMode::Pip && snap.cam2_frame.is_some() {
                                    draw_pill_label(
                                        sp,
                                        egui::pos2(vid_rect.left() + (self.pip_pos_norm[0] + 0.005) * vid_rect.width(), vid_rect.top() + (self.pip_pos_norm[1] + 0.008) * vid_rect.height()),
                                        &format!("CAM 2: {}", snap.cam2_label),
                                        theme::SEMANTIC_MESH,
                                    );
                                }
                                if self.show_loupe && snap.cam1_frame.is_some() && self.layout_mode != CameraLayoutMode::Focus70_30 {
                                    draw_pill_label(sp, egui::pos2(vid_rect.left() + vid_rect.width() * 0.765, vid_rect.top() + vid_rect.height() * 0.085), &format!("{:.1}x LOUPE", self.vision_cfg.loupe_zoom), theme::SEMANTIC_MESH);
                                }

                                for b in &snap.detections.boxes {
                                    let x0 = vid_rect.left() + b.bbox_norm[0] * vid_rect.width();
                                    let y0 = vid_rect.top() + b.bbox_norm[1] * vid_rect.height();
                                    let x1 = vid_rect.left() + b.bbox_norm[2] * vid_rect.width();
                                    let y1 = vid_rect.top() + b.bbox_norm[3] * vid_rect.height();
                                    let c_len = ((x1 - x0).min(y1 - y0) * 0.25).clamp(8.0, 20.0);
                                    let st = egui::Stroke::new(2.0_f32, theme::SEMANTIC_TARGET);
                                    sp.line_segment([egui::pos2(x0, y0), egui::pos2(x0 + c_len, y0)], st);
                                    sp.line_segment([egui::pos2(x0, y0), egui::pos2(x0, y0 + c_len)], st);
                                    sp.line_segment([egui::pos2(x1, y0), egui::pos2(x1 - c_len, y0)], st);
                                    sp.line_segment([egui::pos2(x1, y0), egui::pos2(x1, y0 + c_len)], st);
                                    sp.line_segment([egui::pos2(x0, y1), egui::pos2(x0 + c_len, y1)], st);
                                    sp.line_segment([egui::pos2(x0, y1), egui::pos2(x0, y1 - c_len)], st);
                                    sp.line_segment([egui::pos2(x1, y1), egui::pos2(x1 - c_len, y1)], st);
                                    sp.line_segment([egui::pos2(x1, y1), egui::pos2(x1, y1 - c_len)], st);
                                    draw_pill_label(sp, egui::pos2(x0, (y0 - 20.0).max(vid_rect.top() + 34.0)), &format!("#{} {} {:.0}%", b.id, b.label, b.confidence * 100.0), theme::SEMANTIC_TARGET);
                                }

                                ui.add_space(12.0);

                                // BOTTOM-LEFT WIDE BENTO CARD: Video/Photo + Survey Mini-Map + 3 Telemetry Columns + D-Pad
                                bento_card().show(ui, |ui| {
                                    ui.set_min_size(egui::vec2(left_w - 28.0, bottom_h - 28.0));
                                    ui.horizontal(|ui| {
                                        ui.selectable_value(&mut self.video_photo_mode, true, "Video");
                                        ui.selectable_value(&mut self.video_photo_mode, false, "Photo");
                                        ui.add_space(18.0);
                                        ui.label(format!("Layout: {}", self.layout_mode.label()));
                                        if ui.button("Next").clicked() {
                                            self.layout_mode = self.layout_mode.next();
                                        }
                                        if ui.button("Swap").clicked() {
                                            self.swapped_cams = !self.swapped_cams;
                                            let _ = self.cam_swap_tx.send(self.swapped_cams);
                                        }
                                    });
                                    ui.add_space(6.0);
                                    ui.horizontal(|ui| {
                                        // Mini-Map Inset
                                        let (mrect, _) = ui.allocate_exact_size(egui::vec2(145.0, 118.0), egui::Sense::hover());
                                        let mp = ui.painter_at(mrect);
                                        mp.rect_filled(mrect, 10.0, theme::BG_CANVAS);
                                        mp.rect_stroke(mrect, 10.0, egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE));
                                        mp.circle_stroke(mrect.center(), 42.0, egui::Stroke::new(1.0_f32, theme::SEMANTIC_MESH));
                                        mp.circle_filled(mrect.center(), 4.0, theme::SEMANTIC_SAFE);
                                        mp.text(mrect.center() + egui::vec2(0.0, 48.0), egui::Align2::CENTER_CENTER, "50m ARENA", egui::FontId::monospace(9.0), theme::TEXT_MUTED);

                                        ui.add_space(12.0);
                                        // 3 Telemetry Columns (1:1 Reference Style)
                                        ui.vertical(|ui| {
                                            ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("SPEED").size(9.5));
                                            ui.strong(format!("{:.1} m/s", snap.telemetry.vx_mps));
                                            ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("HEIGHT").size(9.5));
                                            ui.strong(format!("{:.1} ft", snap.telemetry.agl_ft));
                                            ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("FLIGHT TIME").size(9.5));
                                            let sec = self.start_time.elapsed().as_secs();
                                            ui.strong(format!("{:02}:{:02}", sec / 60, sec % 60));
                                        });
                                        ui.add_space(18.0);
                                        ui.vertical(|ui| {
                                            ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("LORA IN865").size(9.5));
                                            ui.strong(format!("{} dBm", snap.lora.rssi_dbm));
                                            ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("AI LATENCY").size(9.5));
                                            ui.strong(format!("{:.1} ms", snap.detections.inference_ms));
                                            ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("VIBRATION").size(9.5));
                                            ui.strong(format!("{:.2} m/s²", snap.telemetry.vibration_peak));
                                        });
                                        ui.add_space(18.0);
                                        ui.vertical(|ui| {
                                            ui.colored_label(theme::TEXT_MUTED, egui::RichText::new("FRAME LINE").size(9.5));
                                            for (idx, res_lbl) in ["1920 : 1080", "1280 : 720", "960 : 540", "640 : 360"].iter().enumerate() {
                                                let col = if idx == self.frame_line_idx { theme::TEXT_PRIMARY } else { theme::TEXT_MUTED };
                                                if ui.selectable_label(idx == self.frame_line_idx, egui::RichText::new(*res_lbl).color(col).size(11.0)).clicked() {
                                                    self.frame_line_idx = idx;
                                                }
                                            }
                                        });

                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            // Circular D-Pad Control
                                            let (drect, _) = ui.allocate_exact_size(egui::vec2(104.0, 104.0), egui::Sense::click());
                                            let dp = ui.painter_at(drect);
                                            dp.circle_filled(drect.center(), 50.0, theme::BG_ELEVATED);
                                            dp.circle_stroke(drect.center(), 50.0, egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE));
                                            dp.circle_filled(drect.center(), 20.0, theme::BG_CANVAS);
                                            dp.text(drect.center() + egui::vec2(0.0, -34.0), egui::Align2::CENTER_CENTER, "SWAP", egui::FontId::monospace(9.0), theme::TEXT_PRIMARY);
                                            dp.text(drect.center() + egui::vec2(0.0, 34.0), egui::Align2::CENTER_CENTER, "MODE", egui::FontId::monospace(9.0), theme::TEXT_PRIMARY);
                                            dp.text(drect.center() + egui::vec2(-35.0, 0.0), egui::Align2::CENTER_CENTER, "<", egui::FontId::monospace(11.0), theme::TEXT_PRIMARY);
                                            dp.text(drect.center() + egui::vec2(35.0, 0.0), egui::Align2::CENTER_CENTER, ">", egui::FontId::monospace(11.0), theme::TEXT_PRIMARY);
                                        });
                                    });
                                });
                            });

                            ui.add_space(12.0);

                            // RIGHT COLUMN: Top Drone/Power/Safety Card + Bottom Compass Card
                            ui.vertical(|ui| {
                                ui.set_width(right_w);

                                // TOP-RIGHT BENTO CARD
                                bento_card().show(ui, |ui| {
                                    ui.set_min_size(egui::vec2(right_w - 28.0, top_h - 28.0));
                                    ui.strong(egui::RichText::new("ISDC-2027").size(18.0));
                                    ui.colored_label(theme::TEXT_MUTED, format!("Elastic Mesh ({} node) • {}Hz", snap.nodes.len(), snap.panel_hz));
                                    ui.add_space(14.0);

                                    let hover_s = predict_hover_seconds_remaining(&snap.telemetry, 0.018, 5200.0);
                                    ui.horizontal(|ui| {
                                        ui.vertical(|ui| {
                                            ui.strong("Battery status");
                                            ui.colored_label(theme::TEXT_MUTED, format!("{:.2}V ({:.0}s hover)", snap.telemetry.battery_v, hover_s));
                                        });
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            ui.colored_label(theme::SEMANTIC_WARN, egui::RichText::new(format!("{}%", snap.telemetry.battery_remaining_pct)).strong().size(16.0));
                                        });
                                    });
                                    ui.add_space(10.0);

                                    ui.horizontal(|ui| {
                                        ui.strong("Altitude ceiling");
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            let col = if snap.telemetry.agl_ft >= 25.0 { theme::SEMANTIC_CRIT } else { theme::TEXT_PRIMARY };
                                            ui.colored_label(col, egui::RichText::new(format!("{:.1} / 25 FT", snap.telemetry.agl_ft)).strong());
                                        });
                                    });
                                    ui.add(egui::ProgressBar::new((snap.telemetry.agl_ft / 25.0).clamp(0.0, 1.0)).desired_width(ui.available_width()));
                                    ui.add_space(12.0);

                                    ui.horizontal(|ui| {
                                        ui.label("Loupe Zoom");
                                        ui.add(egui::Slider::new(&mut self.vision_cfg.loupe_zoom, 2.0..=6.0).show_value(true));
                                    });
                                    ui.add_space(12.0);

                                    ui.horizontal(|ui| {
                                        if ui.selectable_label(self.upscaler_mode == ShaderUpscalerMode::FsrEasuRcas, "EASU+").clicked() {
                                            self.upscaler_mode = if self.upscaler_mode == ShaderUpscalerMode::FsrEasuRcas { ShaderUpscalerMode::Linear } else { ShaderUpscalerMode::FsrEasuRcas };
                                        }
                                        if ui.selectable_label(self.show_loupe, "Loupe").clicked() {
                                            self.show_loupe = !self.show_loupe;
                                        }
                                        let ks_col = if snap.lora.link_healthy { theme::SEMANTIC_SAFE } else { theme::SEMANTIC_CRIT };
                                        ui.colored_label(ks_col, format!("{:?}", snap.lora.state));
                                    });
                                });

                                ui.add_space(12.0);

                                // BOTTOM-RIGHT BENTO CARD: Circular Compass Dial
                                bento_card().show(ui, |ui| {
                                    ui.set_min_size(egui::vec2(right_w - 28.0, bottom_h - 28.0));
                                    let hdg = snap.telemetry.yaw_rad.to_degrees().rem_euclid(360.0);
                                    draw_compass_dial(ui, hdg, snap.telemetry.gps_lat, snap.telemetry.gps_lon);
                                });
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
