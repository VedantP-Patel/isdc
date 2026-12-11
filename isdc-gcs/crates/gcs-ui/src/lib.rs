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
            pip_pos_norm: [0.10, 0.64],
            pip_size_norm: [0.22, 0.26],
            fps_ema: 60.0,
            agl_history: VecDeque::with_capacity(120),
            vibe_history: VecDeque::with_capacity(120),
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

fn draw_arc(painter: &egui::Painter, center: egui::Pos2, radius: f32, start_deg: f32, end_deg: f32, stroke: egui::Stroke) {
    let steps = 36usize;
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let rad = (start_deg + (end_deg - start_deg) * t).to_radians();
        pts.push(center + egui::vec2(rad.cos() * radius, rad.sin() * radius));
    }
    painter.add(egui::Shape::line(pts, stroke));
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

        // 1:1 DroneDex Bottom Navigation Dock
        egui::TopBottomPanel::bottom("dronedex_bottom_dock")
            .exact_height(56.0)
            .resizable(false)
            .frame(egui::Frame::none().fill(theme::BG_DOCK).inner_margin(egui::Margin::symmetric(18.0, 10.0)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    // Left: Logo + ISDC-GCS
                    let (logo_rect, _) = ui.allocate_exact_size(egui::vec2(22.0, 22.0), egui::Sense::hover());
                    let lp = ui.painter_at(logo_rect);
                    let lc = logo_rect.center();
                    lp.add(egui::Shape::convex_polygon(
                        vec![
                            lc + egui::vec2(0.0, -9.0),
                            lc + egui::vec2(9.0, 0.0),
                            lc + egui::vec2(0.0, 9.0),
                            lc + egui::vec2(-9.0, 0.0),
                        ],
                        theme::ACCENT_LIME,
                        egui::Stroke::NONE,
                    ));
                    ui.add_space(4.0);
                    ui.colored_label(theme::TEXT_PRIMARY, egui::RichText::new("ISDC-GCS").strong().size(15.0));

                    ui.add_space(28.0);

                    // Center: 4 Clean Pill Tabs + Quick Controls
                    let nav_btn = |ui: &mut egui::Ui, label: &str, active: bool| -> bool {
                        let fill = if active { egui::Color32::WHITE } else { egui::Color32::TRANSPARENT };
                        let fg = if active { theme::BG_DOCK } else { theme::TEXT_MUTED };
                        ui.add(
                            egui::Button::new(egui::RichText::new(label).strong().size(11.5).color(fg))
                                .fill(fill)
                                .rounding(9.0)
                                .min_size(egui::vec2(46.0, 32.0)),
                        )
                        .clicked()
                    };
                    if nav_btn(ui, "HUD", self.active_tab == ActiveTab::FlightHud) {
                        self.active_tab = ActiveTab::FlightHud;
                    }
                    if nav_btn(ui, "MAP", self.active_tab == ActiveTab::MapAndMission) {
                        self.active_tab = ActiveTab::MapAndMission;
                    }
                    if nav_btn(ui, "LOG", self.active_tab == ActiveTab::BenchAndLogs) {
                        self.active_tab = ActiveTab::BenchAndLogs;
                    }
                    if nav_btn(ui, "CFG", self.active_tab == ActiveTab::Settings) {
                        self.active_tab = ActiveTab::Settings;
                    }

                    ui.add_space(14.0);
                    if ui.add(egui::Button::new(egui::RichText::new(format!("Layout: {}", self.layout_mode.label())).size(11.0)).fill(theme::BG_ELEVATED).rounding(8.0)).clicked() {
                        self.layout_mode = self.layout_mode.next();
                    }
                    if ui.add(egui::Button::new(egui::RichText::new("Swap").size(11.0)).fill(theme::BG_ELEVATED).rounding(8.0)).clicked() {
                        self.swapped_cams = !self.swapped_cams;
                        let _ = self.cam_swap_tx.send(self.swapped_cams);
                    }
                    let loupe_fg = if self.show_loupe { theme::ACCENT_LIME } else { theme::TEXT_MUTED };
                    if ui.add(egui::Button::new(egui::RichText::new("Loupe").size(11.0).color(loupe_fg)).fill(theme::BG_ELEVATED).rounding(8.0)).clicked() {
                        self.show_loupe = !self.show_loupe;
                    }
                    let rec_col = if self.recording { theme::SEMANTIC_CRIT } else { theme::TEXT_MUTED };
                    if ui.add(egui::Button::new(egui::RichText::new(if self.recording { "REC ●" } else { "REC" }).size(11.0).color(rec_col)).fill(theme::BG_ELEVATED).rounding(8.0)).clicked() {
                        self.recording = !self.recording;
                        if self.recording && self.recorder.is_none() {
                            let path = PathBuf::from(&self.output_dir).join("telemetry_bookmarks.jsonl");
                            self.recorder = Some(FlightRecorder::spawn(path));
                        }
                    }
                    if ui.add(egui::Button::new(egui::RichText::new("PWR (F9)").size(11.0).color(theme::SEMANTIC_WARN)).fill(theme::BG_ELEVATED).rounding(8.0)).clicked() {
                        let next = match snap.local_power_profile {
                            PowerProfile::CompetitionMax => PowerProfile::Auto,
                            PowerProfile::Auto => PowerProfile::Eco,
                            PowerProfile::Eco => PowerProfile::CompetitionMax,
                        };
                        let _ = self.power_override_tx.send(next);
                    }

                    // Right: Pilot & Node Status
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (av_rect, _) = ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::hover());
                        let ap = ui.painter_at(av_rect);
                        ap.circle_filled(av_rect.center(), 14.0, theme::BG_ELEVATED);
                        ap.circle_stroke(av_rect.center(), 14.0, egui::Stroke::new(1.5_f32, theme::ACCENT_LIME));
                        ap.text(av_rect.center(), egui::Align2::CENTER_CENTER, "P1", egui::FontId::monospace(10.5), theme::ACCENT_LIME);
                        ui.add_space(6.0);
                        let pwr_lbl = match snap.local_power_profile {
                            PowerProfile::CompetitionMax => "COMP MAX",
                            PowerProfile::Auto => "AUTO",
                            PowerProfile::Eco => "ECO",
                        };
                        ui.colored_label(
                            theme::TEXT_PRIMARY,
                            egui::RichText::new(format!("ISDC-PILOT • {} • {:.0} FPS", pwr_lbl, self.fps_ema)).size(12.0),
                        );
                    });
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
                // 1:1 DroneDex Full-Bleed Rounded FPV HUD
                egui::CentralPanel::default()
                    .frame(egui::Frame::none().fill(theme::BG_CANVAS).inner_margin(8.0))
                    .show(ctx, |ui| {
                        let vid_rect = ui.available_rect_before_wrap();
                        ui.allocate_rect(vid_rect, egui::Sense::hover());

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
                            (self.pip_pos_norm[0] + self.pip_size_norm[0]).min(0.98),
                            (self.pip_pos_norm[1] + self.pip_size_norm[1]).min(0.96),
                        ];

                        if self.layout_mode == CameraLayoutMode::Pip && snap.cam2_frame.is_some() {
                            let pip_screen = egui::Rect::from_min_max(
                                egui::pos2(vid_rect.left() + pip_rect_norm[0] * vid_rect.width(), vid_rect.top() + pip_rect_norm[1] * vid_rect.height()),
                                egui::pos2(vid_rect.left() + pip_rect_norm[2] * vid_rect.width(), vid_rect.top() + pip_rect_norm[3] * vid_rect.height()),
                            );
                            let resp = ui.interact(pip_screen, ui.id().with("pip_drag"), egui::Sense::click_and_drag());
                            if resp.dragged() {
                                let d = resp.drag_delta();
                                self.pip_pos_norm[0] = (self.pip_pos_norm[0] + d.x / vid_rect.width().max(1.0)).clamp(0.08, 0.98 - self.pip_size_norm[0]);
                                self.pip_pos_norm[1] = (self.pip_pos_norm[1] + d.y / vid_rect.height().max(1.0)).clamp(0.03, 0.96 - self.pip_size_norm[1]);
                            }
                            if resp.double_clicked() {
                                self.swapped_cams = !self.swapped_cams;
                                let _ = self.cam_swap_tx.send(self.swapped_cams);
                            }
                            if resp.hovered() {
                                ctx.set_cursor_icon(egui::CursorIcon::Grab);
                                let scroll_y = ctx.input(|i| i.raw_scroll_delta.y);
                                if scroll_y.abs() > 0.1 {
                                    self.pip_size_norm[0] = (self.pip_size_norm[0] + scroll_y * 0.0004).clamp(0.14, 0.40);
                                    self.pip_size_norm[1] = (self.pip_size_norm[0] * 1.15).clamp(0.16, 0.44);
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
                        let p = ui.painter();
                        p.add(egui_wgpu::Callback::new_paint_callback(
                            vid_rect,
                            HudPaintCallback {
                                uniforms,
                                cam1_frame: snap.cam1_frame.clone(),
                                cam2_frame: snap.cam2_frame.clone(),
                            },
                        ));
                        p.rect_stroke(vid_rect, 18.0, egui::Stroke::new(1.5_f32, theme::BORDER_HAIRLINE));

                        // 1. LEFT VERTICAL ALTITUDE / AGL RULER (0..25 FT)
                        let ruler_top = vid_rect.top() + 56.0;
                        let ruler_bot = (vid_rect.bottom() - 56.0).max(ruler_top + 120.0);
                        let ruler_x = vid_rect.left() + 54.0;
                        for ft in 0..=25 {
                            let frac = ft as f32 / 25.0;
                            let y = ruler_bot - frac * (ruler_bot - ruler_top);
                            let major = ft % 5 == 0;
                            let tick_w = if major { 16.0 } else { 8.0 };
                            let col = if ft >= 25 {
                                theme::SEMANTIC_CRIT
                            } else if ft >= 22 {
                                theme::SEMANTIC_WARN
                            } else if major {
                                egui::Color32::from_rgba_unmultiplied(245, 248, 252, 230)
                            } else {
                                egui::Color32::from_rgba_unmultiplied(210, 218, 230, 140)
                            };
                            p.line_segment(
                                [egui::pos2(ruler_x, y), egui::pos2(ruler_x + tick_w, y)],
                                egui::Stroke::new(if major { 1.6_f32 } else { 1.0_f32 }, col),
                            );
                            if major {
                                p.text(
                                    egui::pos2(ruler_x - 8.0, y),
                                    egui::Align2::RIGHT_CENTER,
                                    format!("{ft}"),
                                    egui::FontId::monospace(11.0),
                                    col,
                                );
                            }
                        }
                        let agl_clamped = snap.telemetry.agl_ft.clamp(0.0, 25.0);
                        let agl_y = ruler_bot - (agl_clamped / 25.0) * (ruler_bot - ruler_top);
                        let agl_pill_col = if snap.telemetry.agl_ft >= 25.0 {
                            theme::SEMANTIC_CRIT
                        } else if snap.telemetry.agl_ft >= 22.0 {
                            theme::SEMANTIC_WARN
                        } else {
                            theme::ACCENT_LIME
                        };
                        let agl_pill = egui::Rect::from_center_size(egui::pos2(ruler_x - 20.0, agl_y), egui::vec2(48.0, 26.0));
                        p.rect_filled(agl_pill, 7.0, agl_pill_col);
                        p.text(
                            agl_pill.center(),
                            egui::Align2::CENTER_CENTER,
                            format!("{:.1}", snap.telemetry.agl_ft),
                            egui::FontId::monospace(12.5),
                            theme::BG_DOCK,
                        );
                        p.add(egui::Shape::convex_polygon(
                            vec![
                                egui::pos2(ruler_x + 8.0, agl_y),
                                egui::pos2(ruler_x + 15.0, agl_y - 5.0),
                                egui::pos2(ruler_x + 15.0, agl_y + 5.0),
                            ],
                            agl_pill_col,
                            egui::Stroke::NONE,
                        ));

                        // 2. TOP-RIGHT FLOATING BATTERY & DRONE STATUS PILL
                        let top_pill = egui::Rect::from_min_size(
                            egui::pos2(vid_rect.right() - 294.0, vid_rect.top() + 18.0),
                            egui::vec2(276.0, 62.0),
                        );
                        p.rect_filled(top_pill, 16.0, egui::Color32::from_rgba_unmultiplied(11, 13, 17, 195));
                        p.rect_stroke(top_pill, 16.0, egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 28)));
                        p.text(
                            top_pill.min + egui::vec2(16.0, 12.0),
                            egui::Align2::LEFT_TOP,
                            format!("ISDC-2027 • N={} • {}Hz", snap.nodes.len(), snap.panel_hz),
                            egui::FontId::proportional(13.0),
                            theme::TEXT_PRIMARY,
                        );
                        let bat_pct = snap.telemetry.battery_remaining_pct.min(100);
                        let hover_s = predict_hover_seconds_remaining(&snap.telemetry, 0.018, 5200.0);
                        p.text(
                            top_pill.min + egui::vec2(16.0, 34.0),
                            egui::Align2::LEFT_TOP,
                            format!("{bat_pct}%"),
                            egui::FontId::monospace(11.5),
                            theme::TEXT_PRIMARY,
                        );
                        let bar_rect = egui::Rect::from_min_size(top_pill.min + egui::vec2(52.0, 35.0), egui::vec2(124.0, 14.0));
                        p.rect_filled(bar_rect, 5.0, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 28));
                        let fill_w = (bar_rect.width() * (bat_pct as f32 / 100.0)).max(6.0);
                        p.rect_filled(
                            egui::Rect::from_min_size(bar_rect.min, egui::vec2(fill_w, bar_rect.height())),
                            5.0,
                            if bat_pct <= 20 { theme::SEMANTIC_CRIT } else { theme::ACCENT_LIME },
                        );
                        p.text(
                            bar_rect.center() + egui::vec2(0.0, 0.5),
                            egui::Align2::CENTER_CENTER,
                            format!("{:.0}s", hover_s),
                            egui::FontId::monospace(9.5),
                            theme::BG_DOCK,
                        );

                        let ring_c = egui::pos2(top_pill.right() - 34.0, top_pill.center().y);
                        let lora_col = if snap.lora.link_healthy { theme::ACCENT_LIME } else { theme::SEMANTIC_CRIT };
                        p.circle_filled(ring_c, 22.0, theme::BG_ELEVATED);
                        draw_arc(p, ring_c, 22.0, -90.0, -90.0 + 360.0 * (bat_pct as f32 / 100.0), egui::Stroke::new(3.0_f32, lora_col));
                        p.text(
                            ring_c + egui::vec2(0.0, -5.0),
                            egui::Align2::CENTER_CENTER,
                            if snap.lora.link_healthy { "LORA" } else { "TRIG" },
                            egui::FontId::monospace(8.5),
                            lora_col,
                        );
                        p.text(
                            ring_c + egui::vec2(0.0, 6.0),
                            egui::Align2::CENTER_CENTER,
                            format!("{}", snap.lora.rssi_dbm),
                            egui::FontId::monospace(9.0),
                            theme::TEXT_PRIMARY,
                        );

                        // 3. BOTTOM-CENTER FLOATING DIAMOND MINI-MAP / COMPASS (N / E / S / W)
                        let dc = egui::pos2(vid_rect.center().x, vid_rect.bottom() - 88.0);
                        let r_d = 54.0_f32;
                        let diamond = vec![
                            dc + egui::vec2(0.0, -r_d),
                            dc + egui::vec2(r_d, 0.0),
                            dc + egui::vec2(0.0, r_d),
                            dc + egui::vec2(-r_d, 0.0),
                        ];
                        p.add(egui::Shape::convex_polygon(
                            diamond,
                            egui::Color32::from_rgba_unmultiplied(228, 236, 248, 225),
                            egui::Stroke::new(2.0_f32, egui::Color32::WHITE),
                        ));
                        p.circle_stroke(dc, 28.0, egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(70, 95, 130, 110)));
                        p.line_segment([dc + egui::vec2(-22.0, 0.0), dc + egui::vec2(22.0, 0.0)], egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(70, 95, 130, 90)));
                        p.line_segment([dc + egui::vec2(0.0, -22.0), dc + egui::vec2(0.0, 22.0)], egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(70, 95, 130, 90)));

                        // Rotated Drone Icon inside Diamond
                        let yaw = snap.telemetry.yaw_rad;
                        let rot = |v: egui::Vec2| -> egui::Pos2 {
                            dc + egui::vec2(v.x * yaw.cos() - v.y * yaw.sin(), v.x * yaw.sin() + v.y * yaw.cos())
                        };
                        p.add(egui::Shape::convex_polygon(
                            vec![
                                rot(egui::vec2(0.0, -14.0)),
                                rot(egui::vec2(10.0, 10.0)),
                                rot(egui::vec2(0.0, 5.0)),
                                rot(egui::vec2(-10.0, 10.0)),
                            ],
                            theme::BG_DOCK,
                            egui::Stroke::new(1.5_f32, theme::ACCENT_LIME),
                        ));
                        for (lbl, off) in [
                            ("N", egui::vec2(0.0, -r_d - 14.0)),
                            ("E", egui::vec2(r_d + 14.0, 0.0)),
                            ("S", egui::vec2(0.0, r_d + 14.0)),
                            ("W", egui::vec2(-r_d - 14.0, 0.0)),
                        ] {
                            p.text(dc + off, egui::Align2::CENTER_CENTER, lbl, egui::FontId::proportional(14.0), egui::Color32::WHITE);
                        }

                        // 4. BOTTOM-RIGHT CIRCULAR SPEEDOMETER ARC GAUGE
                        let sc = egui::pos2(vid_rect.right() - 102.0, vid_rect.bottom() - 88.0);
                        let sr = 56.0_f32;
                        p.circle_filled(sc, sr, egui::Color32::from_rgba_unmultiplied(11, 13, 17, 130));
                        draw_arc(p, sc, sr - 4.0, 135.0, 405.0, egui::Stroke::new(3.5_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 45)));
                        let speed_kmh = (snap.telemetry.vx_mps * snap.telemetry.vx_mps + snap.telemetry.vy_mps * snap.telemetry.vy_mps).sqrt() * 3.6;
                        let spd_frac = (speed_kmh / 100.0).clamp(0.0, 1.0);
                        if spd_frac > 0.01 {
                            draw_arc(p, sc, sr - 4.0, 135.0, 135.0 + 270.0 * spd_frac, egui::Stroke::new(5.0_f32, theme::ACCENT_LIME));
                        }
                        p.text(sc + egui::vec2(-46.0, 46.0), egui::Align2::CENTER_CENTER, "0", egui::FontId::monospace(10.0), theme::TEXT_PRIMARY);
                        p.text(sc + egui::vec2(0.0, -sr - 10.0), egui::Align2::CENTER_CENTER, "50", egui::FontId::monospace(10.0), theme::TEXT_PRIMARY);
                        p.text(sc + egui::vec2(48.0, 46.0), egui::Align2::CENTER_CENTER, "100", egui::FontId::monospace(10.0), theme::TEXT_PRIMARY);
                        p.text(sc + egui::vec2(0.0, -6.0), egui::Align2::CENTER_CENTER, format!("{speed_kmh:.0}"), egui::FontId::proportional(30.0), egui::Color32::WHITE);
                        p.text(sc + egui::vec2(0.0, 18.0), egui::Align2::CENTER_CENTER, "KM/H", egui::FontId::monospace(10.0), theme::TEXT_PRIMARY);

                        // 5. CAMERA PILLS, 4x LOUPE LABEL & YELLOW CORNER-BRACKET DETECTIONS
                        draw_pill_label(p, egui::pos2(vid_rect.left() + 92.0, vid_rect.top() + 18.0), &format!("CAM 1: {}", snap.cam1_label), theme::SEMANTIC_MESH);
                        if self.layout_mode == CameraLayoutMode::Pip && snap.cam2_frame.is_some() {
                            draw_pill_label(
                                p,
                                egui::pos2(vid_rect.left() + (self.pip_pos_norm[0] + 0.005) * vid_rect.width(), vid_rect.top() + (self.pip_pos_norm[1] + 0.008) * vid_rect.height()),
                                &format!("CAM 2: {}", snap.cam2_label),
                                theme::SEMANTIC_MESH,
                            );
                        }
                        if self.show_loupe && snap.cam1_frame.is_some() && self.layout_mode != CameraLayoutMode::Focus70_30 {
                            draw_pill_label(p, egui::pos2(vid_rect.right() - 294.0, vid_rect.top() + 88.0), &format!("{:.1}x LOUPE", self.vision_cfg.loupe_zoom), theme::SEMANTIC_MESH);
                        }

                        for b in &snap.detections.boxes {
                            let x0 = vid_rect.left() + b.bbox_norm[0] * vid_rect.width();
                            let y0 = vid_rect.top() + b.bbox_norm[1] * vid_rect.height();
                            let x1 = vid_rect.left() + b.bbox_norm[2] * vid_rect.width();
                            let y1 = vid_rect.top() + b.bbox_norm[3] * vid_rect.height();
                            let c_len = ((x1 - x0).min(y1 - y0) * 0.25).clamp(8.0, 20.0);
                            let st = egui::Stroke::new(2.0_f32, theme::SEMANTIC_TARGET);
                            p.line_segment([egui::pos2(x0, y0), egui::pos2(x0 + c_len, y0)], st);
                            p.line_segment([egui::pos2(x0, y0), egui::pos2(x0, y0 + c_len)], st);
                            p.line_segment([egui::pos2(x1, y0), egui::pos2(x1 - c_len, y0)], st);
                            p.line_segment([egui::pos2(x1, y0), egui::pos2(x1, y0 + c_len)], st);
                            p.line_segment([egui::pos2(x0, y1), egui::pos2(x0 + c_len, y1)], st);
                            p.line_segment([egui::pos2(x0, y1), egui::pos2(x0, y1 - c_len)], st);
                            p.line_segment([egui::pos2(x1, y1), egui::pos2(x1 - c_len, y1)], st);
                            p.line_segment([egui::pos2(x1, y1), egui::pos2(x1, y1 - c_len)], st);
                            draw_pill_label(p, egui::pos2(x0, (y0 - 20.0).max(vid_rect.top() + 44.0)), &format!("#{} {} {:.0}%", b.id, b.label, b.confidence * 100.0), theme::SEMANTIC_TARGET);
                        }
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
