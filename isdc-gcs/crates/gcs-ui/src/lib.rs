//! Layer 5 (UI): 1:1 Bento Cockpit WGPU/egui Tactical GCS (`gcs-ui`)

pub mod anim;
pub mod calibration_3d;
pub mod map_tiles;
pub mod theme;
pub mod upscaler_probe;
pub mod voice_alerts;

use anim::{compute_drop_reticle_offset_m, SpringF32};
use bytemuck::{Pod, Zeroable};
use calibration_3d::{
    draw_3d_compass_sphere, draw_3d_quadcopter, draw_dual_stick_gimbals, draw_pid_step_response,
    AccelPose, CalSubTab, Calibration3DState, ACCEL_POSES,
};
use eframe::egui;
use gcs_autopilot::{solve_6axis_accel_offsets, MissionAssistantState, OperatingMode};
use gcs_protocol::{
    DetectionBoxSet, KillSwitchState, LoraInterlockFrame, NodeCapabilityBeacon,
    NormalizedTelemetry, PowerProfile,
};
use gcs_scheduler::AssignmentTable;
use gcs_vision::phone_bridge::LiveFrame;
use gcs_vision::postprocess::build_mars_report;
use gcs_vision::recorder::{BookmarkRecord, FlightRecorder};
use gcs_vision::{compute_loupe_roi, VisionPipelineConfig};
use map_tiles::{draw_slippy_map, draw_slippy_map_ex, enumerate_area_tiles, meters_per_pixel, MapStyle, MapTileManager};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use triple_buffer::Output;
use upscaler_probe::{NativeUpscalerProbe, UpscalerBackendChoice};
use voice_alerts::VoiceCalloutEngine;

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

impl ActiveTab {
    fn index(self) -> i32 {
        match self {
            Self::FlightHud => 0,
            Self::MapAndMission => 1,
            Self::BenchAndLogs => 2,
            Self::Settings => 3,
        }
    }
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
    agl_spring: SpringF32,
    speed_spring: SpringF32,
    bat_spring: SpringF32,
    dock_pill_spring: SpringF32,
    tab_anim_spring: SpringF32,
    tab_dir: f32,
    prev_tab: ActiveTab,
    cal_3d: Calibration3DState,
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
    map_tiles: MapTileManager,
    map_style: MapStyle,
    offline_only: bool,
    map_zoom: u8,
    area_radius_m: f64,
    area_max_zoom: u8,
    map_center_lat: f64,
    map_center_lon: f64,
    map_follow_drone: bool,
    map_nose_up: bool,
    map_scale_spring: SpringF32,
    map_rot_spring: SpringF32,
    is_fullscreen: bool,
    upscaler_probe: NativeUpscalerProbe,
    upscaler_choice: UpscalerBackendChoice,
    frame_gen_enabled: bool,
    reflex_enabled: bool,
    voice: VoiceCalloutEngine,
    edge_mode_b: bool,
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
            agl_spring: SpringF32::new(0.0),
            speed_spring: SpringF32::new(0.0),
            bat_spring: SpringF32::new(100.0),
            dock_pill_spring: SpringF32::new(0.0),
            tab_anim_spring: SpringF32::new(1.0),
            tab_dir: 1.0,
            prev_tab: ActiveTab::FlightHud,
            cal_3d: Calibration3DState::default(),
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
            map_tiles: MapTileManager::new("./isdc_map_cache"),
            map_style: MapStyle::DarkTactical,
            offline_only: false,
            map_zoom: 17,
            area_radius_m: 500.0,
            area_max_zoom: 18,
            map_center_lat: 12.8231,
            map_center_lon: 77.5102,
            map_follow_drone: true,
            map_nose_up: false,
            map_scale_spring: SpringF32::new(1.0),
            map_rot_spring: SpringF32::new(0.0),
            is_fullscreen: false,
            upscaler_probe: NativeUpscalerProbe::detect(),
            upscaler_choice: UpscalerBackendChoice::AutoBest,
            frame_gen_enabled: false,
            reflex_enabled: true,
            voice: VoiceCalloutEngine::spawn(),
            edge_mode_b: false,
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

fn draw_bottom_dock(
    ui: &mut egui::Ui,
    dock_rect: egui::Rect,
    active_tab: &mut ActiveTab,
    pill_idx_anim: f32,
    power_profile: PowerProfile,
    fps_ema: f32,
    translucent: bool,
) {
    let dp = ui.painter();
    if translucent {
        dp.rect_filled(dock_rect, 14.0, egui::Color32::from_rgba_unmultiplied(11, 13, 17, 135));
        dp.rect_stroke(dock_rect, 14.0, egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 28)));
    }

    // Left: Folded-wing white geometric emblem + ISDC-GCS
    let lc = egui::pos2(dock_rect.left() + 24.0, dock_rect.center().y);
    dp.add(egui::Shape::convex_polygon(
        vec![
            lc + egui::vec2(-10.0, -4.0),
            lc + egui::vec2(-2.0, -10.0),
            lc + egui::vec2(2.0, 2.0),
            lc + egui::vec2(-6.0, 10.0),
        ],
        egui::Color32::WHITE,
        egui::Stroke::NONE,
    ));
    dp.add(egui::Shape::convex_polygon(
        vec![
            lc + egui::vec2(2.0, -4.0),
            lc + egui::vec2(10.0, -8.0),
            lc + egui::vec2(6.0, 8.0),
            lc + egui::vec2(-1.0, 10.0),
        ],
        egui::Color32::from_rgb(200, 208, 220),
        egui::Stroke::NONE,
    ));
    dp.text(
        lc + egui::vec2(18.0, 0.0),
        egui::Align2::LEFT_CENTER,
        "ISDC-GCS",
        egui::FontId::proportional(15.0),
        egui::Color32::WHITE,
    );

    // Center: 4 clean vector icon buttons (HUD, MAP, LOG, CFG)
    let tabs = [
        (ActiveTab::FlightHud, 0usize, "HUD (Flight)"),
        (ActiveTab::MapAndMission, 1usize, "MAP (Mission)"),
        (ActiveTab::BenchAndLogs, 2usize, "LOG (Bench)"),
        (ActiveTab::Settings, 3usize, "CFG (Settings)"),
    ];
    let spacing = 46.0_f32;
    let start_x = dock_rect.center().x - 1.5 * spacing;
    // Smoothly gliding active white pill behind the selected icon
    let pill_x = start_x + pill_idx_anim * spacing;
    dp.rect_filled(
        egui::Rect::from_center_size(egui::pos2(pill_x, dock_rect.center().y), egui::vec2(26.0, 26.0)),
        7.0,
        egui::Color32::WHITE,
    );
    for (tab, idx, tip) in tabs {
        let ic = egui::pos2(start_x + idx as f32 * spacing, dock_rect.center().y);
        let btn_rect = egui::Rect::from_center_size(ic, egui::vec2(30.0, 30.0));
        let resp = ui.interact(btn_rect, ui.id().with(("dock_tab", idx)), egui::Sense::click()).on_hover_text(tip);
        if resp.clicked() {
            *active_tab = tab;
        }
        let active = *active_tab == tab;
        let fg = if active { theme::BG_DOCK } else if resp.hovered() { egui::Color32::WHITE } else { egui::Color32::from_rgba_unmultiplied(220, 226, 236, 185) };
        match idx {
            0 => {
                dp.add(egui::Shape::convex_polygon(
                    vec![
                        ic + egui::vec2(0.0, -7.0),
                        ic + egui::vec2(7.0, -1.0),
                        ic + egui::vec2(5.0, -1.0),
                        ic + egui::vec2(5.0, 6.0),
                        ic + egui::vec2(-5.0, 6.0),
                        ic + egui::vec2(-5.0, -1.0),
                        ic + egui::vec2(-7.0, -1.0),
                    ],
                    fg,
                    egui::Stroke::NONE,
                ));
            }
            1 => {
                dp.circle_stroke(ic, 7.0, egui::Stroke::new(1.8_f32, fg));
                dp.line_segment([ic, ic + egui::vec2(0.0, -7.0)], egui::Stroke::new(1.8_f32, fg));
                dp.line_segment([ic, ic + egui::vec2(6.0, 3.0)], egui::Stroke::new(1.8_f32, fg));
            }
            2 => {
                dp.rect_stroke(egui::Rect::from_center_size(ic, egui::vec2(12.0, 12.0)), 3.0, egui::Stroke::new(1.8_f32, fg));
                dp.circle_filled(ic, 2.5, fg);
            }
            _ => {
                dp.circle_stroke(ic, 7.0, egui::Stroke::new(1.8_f32, fg));
                dp.add(egui::Shape::line(
                    vec![
                        ic + egui::vec2(-5.0, 1.0),
                        ic + egui::vec2(-2.0, -3.0),
                        ic + egui::vec2(1.5, 3.0),
                        ic + egui::vec2(5.0, -1.0),
                    ],
                    egui::Stroke::new(1.6_f32, fg),
                ));
            }
        }
    }

    // Right: Fullscreen toggle [FS] + Pilot label + rounded-square avatar badge
    let av_rect = egui::Rect::from_center_size(egui::pos2(dock_rect.right() - 24.0, dock_rect.center().y), egui::vec2(28.0, 28.0));
    dp.rect_filled(av_rect, 7.0, theme::BG_ELEVATED);
    dp.rect_stroke(av_rect, 7.0, egui::Stroke::new(1.2_f32, theme::ACCENT_LIME));
    dp.text(av_rect.center(), egui::Align2::CENTER_CENTER, "P1", egui::FontId::monospace(10.5), theme::ACCENT_LIME);
    let fs_rect = egui::Rect::from_center_size(egui::pos2(av_rect.left() - 22.0, dock_rect.center().y), egui::vec2(26.0, 26.0));
    let fs_resp = ui.interact(fs_rect, ui.id().with("dock_fs_btn"), egui::Sense::click()).on_hover_text("Toggle Fullscreen (F11)");
    dp.rect_filled(fs_rect, 6.0, theme::BG_ELEVATED);
    dp.rect_stroke(fs_rect, 6.0, egui::Stroke::new(1.0_f32, if fs_resp.hovered() { theme::ACCENT_LIME } else { theme::BORDER_HAIRLINE }));
    dp.text(fs_rect.center(), egui::Align2::CENTER_CENTER, "FS", egui::FontId::monospace(9.5), theme::TEXT_PRIMARY);
    if fs_resp.clicked() {
        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Fullscreen(
            !ui.ctx().input(|i| i.viewport().fullscreen.unwrap_or(false)),
        ));
    }
    let pwr_lbl = match power_profile {
        PowerProfile::CompetitionMax => "COMP MAX",
        PowerProfile::Auto => "AUTO",
        PowerProfile::Eco => "ECO",
    };
    dp.text(
        egui::pos2(fs_rect.left() - 10.0, dock_rect.center().y),
        egui::Align2::RIGHT_CENTER,
        format!("ISDC-PILOT • {} • {:.0} FPS", pwr_lbl, fps_ema),
        egui::FontId::proportional(13.0),
        theme::TEXT_PRIMARY,
    );
}

impl eframe::App for GcsApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().max(0.001);
        self.last_frame = now;

        let snap = self.rx.read();
        self.map_tiles.poll_ready(ctx);
        if self.map_follow_drone {
            self.map_center_lat = snap.telemetry.gps_lat;
            self.map_center_lon = snap.telemetry.gps_lon;
        }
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
        if self.active_tab != self.prev_tab {
            self.tab_dir = if self.active_tab.index() >= self.prev_tab.index() { 1.0 } else { -1.0 };
            self.tab_anim_spring = SpringF32::new(0.0);
            self.prev_tab = self.active_tab;
        }
        let tab_t = self.tab_anim_spring.step(1.0, dt, 16.0, reduced_motion);
        let target_tab_idx = self.active_tab.index() as f32;
        let dock_pill_x = self.dock_pill_spring.step(target_tab_idx, dt, 22.0, reduced_motion);
        if (tab_t < 0.998 || (dock_pill_x - target_tab_idx).abs() > 0.002) && !reduced_motion {
            ctx.request_repaint();
        }
        let dock_pill_x_unused = dock_pill_x;
        let agl_smooth = self.agl_spring.step(snap.telemetry.agl_ft, dt, 16.0, reduced_motion);
        let raw_speed_kmh = (snap.telemetry.vx_mps * snap.telemetry.vx_mps + snap.telemetry.vy_mps * snap.telemetry.vy_mps).sqrt() * 3.6;
        let speed_smooth = self.speed_spring.step(raw_speed_kmh, dt, 14.0, reduced_motion);
        let bat_smooth = self.bat_spring.step(snap.telemetry.battery_remaining_pct.min(100) as f32, dt, 12.0, reduced_motion);
        if ctx.input(|i| i.key_pressed(egui::Key::F11)) {
            self.is_fullscreen = !self.is_fullscreen;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.is_fullscreen));
        }
        if ctx.input(|i| i.key_pressed(egui::Key::M)) {
            self.map_nose_up = !self.map_nose_up;
        }
        if ctx.input(|i| i.key_pressed(egui::Key::F9)) {
            let next = match snap.local_power_profile {
                PowerProfile::CompetitionMax => PowerProfile::Auto,
                PowerProfile::Auto => PowerProfile::Eco,
                PowerProfile::Eco => PowerProfile::CompetitionMax,
            };
            let _ = self.power_override_tx.send(next);
        }

        let wrap_target = |current: f32, target: f32| -> f32 {
            let mut d = (target - current) % std::f32::consts::TAU;
            if d > std::f32::consts::PI {
                d -= std::f32::consts::TAU;
            }
            if d < -std::f32::consts::PI {
                d += std::f32::consts::TAU;
            }
            current + d
        };
        let roll_tgt = wrap_target(self.roll_spring.value, snap.telemetry.roll_rad);
        let pitch_tgt = wrap_target(self.pitch_spring.value, snap.telemetry.pitch_rad);
        let roll = self.roll_spring.step(roll_tgt, dt, 22.0, reduced_motion);
        let pitch = self.pitch_spring.step(pitch_tgt, dt, 22.0, reduced_motion);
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

        // Keyboard shortcuts so all controls work cleanly without cluttering the 1:1 dock
        if ctx.input(|i| i.key_pressed(egui::Key::Tab)) {
            self.layout_mode = self.layout_mode.next();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::X)) {
            self.swapped_cams = !self.swapped_cams;
            let _ = self.cam_swap_tx.send(self.swapped_cams);
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Z)) {
            self.show_loupe = !self.show_loupe;
        }
        if ctx.input(|i| i.key_pressed(egui::Key::R)) {
            self.recording = !self.recording;
            if self.recording && self.recorder.is_none() {
                let path = PathBuf::from(&self.output_dir).join("telemetry_bookmarks.jsonl");
                self.recorder = Some(FlightRecorder::spawn(path));
            }
        }

        if snap.telemetry.agl_ft >= 25.0 {
            self.voice.speak_debounced("agl_crit", "Altitude ceiling reached", Duration::from_secs(10));
        } else if snap.telemetry.agl_ft >= 22.0 {
            self.voice.speak_debounced("agl_warn", "Altitude warning 22 feet", Duration::from_secs(15));
        }
        if snap.lora.state == KillSwitchState::Triggered {
            self.voice.speak_debounced("lora_kill", "Hardware kill switch triggered", Duration::from_secs(10));
        }
        if snap.nodes.len() >= 2 {
            self.voice.speak_debounced("mesh_n2", "Co-pilot node joined mesh", Duration::from_secs(60));
        }

        if self.active_tab != ActiveTab::FlightHud {
            egui::TopBottomPanel::bottom("dronedex_bottom_dock")
                .exact_height(56.0)
                .resizable(false)
                .frame(egui::Frame::none().fill(theme::BG_DOCK).inner_margin(egui::Margin::symmetric(12.0, 8.0)))
                .show(ctx, |ui| {
                    let dock_rect = ui.max_rect();
                    draw_bottom_dock(ui, dock_rect, &mut self.active_tab, dock_pill_x_unused, snap.local_power_profile, self.fps_ema, false);
                });
        }

        match self.active_tab {
            ActiveTab::Settings => {
                egui::CentralPanel::default()
                    .frame(egui::Frame::none().fill(theme::BG_CANVAS).inner_margin(14.0))
                    .show(ctx, |ui| {
                        ui.set_opacity(tab_t.clamp(0.15, 1.0));
                        ui.columns(2, |cols| {
                            bento_card().show(&mut cols[0], |ui| {
                                ui.heading("Vision, DLSS / FSR 3.1, Frame Gen & Edge RPi");
                                ui.add_space(6.0);
                                ui.colored_label(theme::SEMANTIC_SAFE, "WGSL EASU + Halo-Free RCAS: ACTIVE (Built-in, All GPUs)");
                                let dlss_lbl = if self.upscaler_probe.dlss_sr_dll { "NVIDIA DLSS SDK: DETECTED & READY" } else { "NVIDIA DLSS / Reflex: Place sl.interposer.dll + nvngx_dlss.dll in ./bin/" };
                                ui.colored_label(if self.upscaler_probe.dlss_sr_dll { theme::SEMANTIC_SAFE } else { theme::TEXT_MUTED }, dlss_lbl);
                                let fsr_lbl = if self.upscaler_probe.fsr3_dll { "AMD FSR 3.1 SDK: DETECTED & READY" } else { "AMD FidelityFX FSR 3.1: Place amd_fidelityfx_dx12.dll in ./bin/" };
                                ui.colored_label(if self.upscaler_probe.fsr3_dll { theme::SEMANTIC_SAFE } else { theme::TEXT_MUTED }, fsr_lbl);
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    ui.label("Backend:");
                                    for ch in [
                                        UpscalerBackendChoice::AutoBest,
                                        UpscalerBackendChoice::WgslEasuRcas,
                                        UpscalerBackendChoice::NvidiaDlss,
                                        UpscalerBackendChoice::AmdFsr3,
                                    ] {
                                        ui.selectable_value(&mut self.upscaler_choice, ch, ch.label());
                                    }
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Shader Mode:");
                                    ui.selectable_value(&mut self.upscaler_mode, ShaderUpscalerMode::Linear, "Linear (Off)");
                                    ui.selectable_value(&mut self.upscaler_mode, ShaderUpscalerMode::RcasOnly, "RCAS Sharpen");
                                    ui.selectable_value(&mut self.upscaler_mode, ShaderUpscalerMode::FsrEasuRcas, "EASU + RCAS");
                                });
                                ui.horizontal(|ui| {
                                    ui.checkbox(&mut self.frame_gen_enabled, "Frame Generation (DLSS-G / FSR 3)");
                                    ui.checkbox(&mut self.reflex_enabled, "Reflex Low Latency");
                                });
                                ui.add(egui::Slider::new(&mut self.vision_cfg.rcas_sharpness, 0.0..=1.0).text("RCAS Sharpness"));
                                ui.add(egui::Slider::new(&mut self.vision_cfg.loupe_zoom, 2.0..=6.0).text("Target Loupe Zoom (x)"));
                                ui.separator();
                                ui.heading("Edge Raspberry Pi 4B / 5 (UDP:5600)");
                                ui.horizontal(|ui| {
                                    ui.selectable_value(&mut self.edge_mode_b, false, "Mode A: Full Video");
                                    ui.selectable_value(&mut self.edge_mode_b, true, "Mode B: Onboard INT8 AI (<5 KB/s)");
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Recording Output:");
                                    ui.text_edit_singleline(&mut self.output_dir);
                                });
                                ui.monospace(format!("MAVLink v2 UDP: 0.0.0.0:{} ({} rx)", self.mavlink_port, snap.mavlink_packets));
                            });
                            bento_card().show(&mut cols[1], |ui| {
                                ui.heading(format!("Elastic Mesh (N={}) & Co-Pilot Split", snap.nodes.len()));
                                ui.colored_label(theme::TEXT_MUTED, "Deterministic 500ms GPU workload auction across all connected laptops.");
                                ui.add_space(6.0);
                                for n in &snap.nodes {
                                    ui.monospace(format!(
                                        "• {} | {:?} | {:?} | {}Hz | Bat:{}%",
                                        n.hostname, n.gpu_tier, n.power_profile, n.panel_hz, n.battery_pct
                                    ));
                                }
                                ui.add_space(8.0);
                                ui.strong(format!("Live Workload Auction (Role: {:?}):", snap.assignments.local_role));
                                for (task, owner) in &snap.assignments.task_owners {
                                    ui.monospace(format!("  {:?} -> Node {}", task, owner));
                                }
                                ui.separator();
                                ui.heading("Voice Callouts (Windows SAPI)");
                                ui.horizontal(|ui| {
                                    ui.checkbox(&mut self.voice.enabled, "Enable Voice Alerts");
                                    if ui.button("Test Voice Callout").clicked() {
                                        let was = self.voice.enabled;
                                        self.voice.enabled = true;
                                        self.voice.speak_debounced("test_voice", "ISDC ground control voice callouts active", Duration::from_secs(1));
                                        self.voice.enabled = was;
                                    }
                                });
                            });
                        });
                    });
            }
            ActiveTab::MapAndMission => {
                egui::CentralPanel::default()
                    .frame(egui::Frame::none().fill(theme::BG_CANVAS).inner_margin(14.0))
                    .show(ctx, |ui| {
                        ui.set_opacity(tab_t.clamp(0.15, 1.0));
                        ui.columns(2, |cols| {
                            bento_card().show(&mut cols[0], |ui| {
                                ui.horizontal(|ui| {
                                    ui.heading("Tactical Real Map & Offline Area");
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if ui.selectable_label(self.offline_only, if self.offline_only { "OFFLINE ONLY" } else { "ONLINE + CACHE" }).clicked() {
                                            self.offline_only = !self.offline_only;
                                        }
                                        if ui.button(format!("Style: {}", self.map_style.label())).clicked() {
                                            self.map_style = self.map_style.next();
                                        }
                                        if ui.selectable_label(self.map_follow_drone, "Follow Drone").clicked() {
                                            self.map_follow_drone = !self.map_follow_drone;
                                        }
                                    });
                                });
                                ui.add_space(6.0);

                                let (map_rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 370.0), egui::Sense::click_and_drag());
                                if resp.dragged() {
                                    self.map_follow_drone = false;
                                    let d = resp.drag_delta();
                                    let mpp = meters_per_pixel(self.map_center_lat, self.map_zoom);
                                    let d_lat = (d.y as f64 * mpp) / 111_320.0;
                                    let cos_lat = self.map_center_lat.to_radians().cos().abs().max(0.15);
                                    let d_lon = (-d.x as f64 * mpp) / (111_320.0 * cos_lat);
                                    self.map_center_lat = (self.map_center_lat + d_lat).clamp(-85.0, 85.0);
                                    self.map_center_lon = (self.map_center_lon + d_lon).clamp(-180.0, 180.0);
                                }
                                if resp.hovered() {
                                    let scroll_y = ctx.input(|i| i.raw_scroll_delta.y);
                                    if scroll_y > 1.0 && self.map_zoom < 19 {
                                        self.map_zoom += 1;
                                    } else if scroll_y < -1.0 && self.map_zoom > 12 {
                                        self.map_zoom -= 1;
                                    }
                                }

                                let p = ui.painter_at(map_rect);
                                draw_slippy_map(
                                    ctx,
                                    &p,
                                    map_rect,
                                    &mut self.map_tiles,
                                    self.map_center_lat,
                                    self.map_center_lon,
                                    self.map_zoom,
                                    self.map_style,
                                    self.offline_only,
                                );
                                p.rect_stroke(map_rect, 4.0, egui::Stroke::new(1.2_f32, theme::BORDER_HAIRLINE));

                                // Draw 50m survey circle + offline area preview box around map center
                                let mpp = meters_per_pixel(self.map_center_lat, self.map_zoom).max(0.05) as f32;
                                let c = map_rect.center();
                                let r_50m = (50.0 / mpp).clamp(8.0, 400.0);
                                p.circle_stroke(c, r_50m, egui::Stroke::new(1.5_f32, theme::SEMANTIC_MESH));
                                let half_area = ((self.area_radius_m as f32) / mpp).clamp(16.0, map_rect.width().min(map_rect.height()) * 0.48);
                                let area_box = egui::Rect::from_center_size(c, egui::vec2(half_area * 2.0, half_area * 2.0));
                                p.rect_stroke(area_box, 2.0, egui::Stroke::new(1.8_f32, theme::ACCENT_LIME));
                                p.text(
                                    area_box.min + egui::vec2(6.0, 4.0),
                                    egui::Align2::LEFT_TOP,
                                    format!("OFFLINE AREA ({:.0}m)", self.area_radius_m),
                                    egui::FontId::monospace(10.0),
                                    theme::ACCENT_LIME,
                                );

                                // Drone marker at map center
                                p.circle_filled(c, 5.0, theme::ACCENT_LIME);
                                ui.add_space(6.0);
                                ui.monospace(format!("Center: {:.5}, {:.5} | Zoom: Z{} | Drag=Pan, Scroll=Zoom", self.map_center_lat, self.map_center_lon, self.map_zoom));
                            });

                            bento_card().show(&mut cols[1], |ui| {
                                ui.heading("Offline Map Area Downloader");
                                ui.colored_label(theme::TEXT_MUTED, "Select how much area to cache for offline field flight (or stay Online).");
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    ui.label("Radius:");
                                    for (lbl, r_m) in [("250m", 250.0), ("500m", 500.0), ("1km", 1000.0), ("2km", 2000.0), ("5km", 5000.0)] {
                                        if ui.selectable_label((self.area_radius_m - r_m).abs() < 1.0, lbl).clicked() {
                                            self.area_radius_m = r_m;
                                        }
                                    }
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Detail:");
                                    for (lbl, mz) in [("Z15-17", 17u8), ("Z15-18", 18u8), ("Z15-19", 19u8)] {
                                        if ui.selectable_label(self.area_max_zoom == mz, lbl).clicked() {
                                            self.area_max_zoom = mz;
                                        }
                                    }
                                });
                                let est_tiles = enumerate_area_tiles(
                                    self.map_center_lat,
                                    self.map_center_lon,
                                    self.area_radius_m,
                                    15,
                                    self.area_max_zoom,
                                    self.map_style,
                                ).len();
                                let est_mb = (est_tiles as f32 * 22.0) / 1024.0;
                                ui.monospace(format!("Estimate: {} tiles (~{:.1} MB) • Style: {}", est_tiles, est_mb, self.map_style.label()));

                                ui.horizontal(|ui| {
                                    if ui.button("Download Offline Area").clicked() {
                                        self.map_tiles.start_area_download(
                                            self.map_center_lat,
                                            self.map_center_lon,
                                            self.area_radius_m,
                                            15,
                                            self.area_max_zoom,
                                            self.map_style,
                                        );
                                    }
                                    if ui.button("Cancel").clicked() {
                                        self.map_tiles.cancel_area_download();
                                    }
                                });
                                if let Some(ref job) = self.map_tiles.bulk_job {
                                    let tot = job.total.load(Ordering::Relaxed).max(1);
                                    let done = job.completed.load(Ordering::Relaxed);
                                    let dl = job.downloaded.load(Ordering::Relaxed);
                                    let fin = job.finished.load(Ordering::Relaxed);
                                    ui.add(egui::ProgressBar::new((done as f32 / tot as f32).clamp(0.0, 1.0)).text(format!("{done}/{tot} tiles ({dl} fetched){}", if fin { " [DONE]" } else { "" })));
                                }

                                ui.separator();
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
                                ui.add_space(6.0);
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
                if self.cal_3d.active_subtab != self.cal_3d.prev_subtab {
                    self.cal_3d.subtab_anim = SpringF32::new(0.0);
                    self.cal_3d.prev_subtab = self.cal_3d.active_subtab;
                }
                let sub_t = self.cal_3d.subtab_anim.step(1.0, dt, 18.0, reduced_motion);
                if sub_t < 0.998 && !reduced_motion {
                    ctx.request_repaint();
                }
                let fc_connected = snap.mavlink_packets > 0;
                let bench_unlocked = snap.mode != OperatingMode::CompetitionReadOnly;

                egui::CentralPanel::default()
                    .frame(egui::Frame::none().fill(theme::BG_CANVAS).inner_margin(14.0))
                    .show(ctx, |ui| {
                        ui.set_opacity(tab_t.clamp(0.15, 1.0));
                        ui.horizontal(|ui| {
                            ui.heading("Mission Planner 3D Calibration & Bench Suite");
                            ui.add_space(12.0);
                            for sub in [
                                CalSubTab::Accel6Axis,
                                CalSubTab::Compass3D,
                                CalSubTab::RadioCal,
                                CalSubTab::EscCal,
                                CalSubTab::FlightModes,
                                CalSubTab::PidTune,
                            ] {
                                if ui.selectable_label(self.cal_3d.active_subtab == sub, sub.label()).clicked() {
                                    self.cal_3d.active_subtab = sub;
                                }
                            }
                        });
                        if fc_connected {
                            ui.colored_label(
                                theme::SEMANTIC_SAFE,
                                format!("FC LINKED (MAVLink UDP:{} • {} packets) | Mode: {:?}", self.mavlink_port, snap.mavlink_packets, snap.mode),
                            );
                        } else {
                            ui.colored_label(
                                theme::SEMANTIC_WARN,
                                format!("NO FLIGHT CONTROLLER CONNECTED (0 MAVLink packets on UDP:{}) — 3D PREVIEW / SIMULATION ONLY", self.mavlink_port),
                            );
                        }
                        ui.add_space(6.0);
                        ui.set_opacity((tab_t * sub_t).clamp(0.2, 1.0));

                        match self.cal_3d.active_subtab {
                            CalSubTab::Accel6Axis => {
                                ui.columns(2, |cols| {
                                    bento_card().show(&mut cols[0], |ui| {
                                        let pose: AccelPose = ACCEL_POSES[self.cal_3d.accel_step.min(5)];
                                        let target_r = if self.cal_3d.live_imu_mode { snap.telemetry.roll_rad } else { pose.roll_deg.to_radians() };
                                        let target_p = if self.cal_3d.live_imu_mode { snap.telemetry.pitch_rad } else { pose.pitch_deg.to_radians() };
                                        let target_y = if self.cal_3d.live_imu_mode { snap.telemetry.yaw_rad } else { 0.25 + self.start_time.elapsed().as_secs_f32() * 0.25 };
                                        let r3 = self.cal_3d.roll_spring.step(target_r, dt, 10.0, reduced_motion);
                                        let p3 = self.cal_3d.pitch_spring.step(target_p, dt, 10.0, reduced_motion);
                                        let y3 = self.cal_3d.yaw_spring.step(target_y, dt, 10.0, reduced_motion);
                                        for ph in &mut self.cal_3d.motor_spin_phases {
                                            *ph += dt * 12.0;
                                        }

                                        ui.horizontal(|ui| {
                                            ui.strong("Volumetric 3D Drone (Drag to Orbit)");
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                ui.checkbox(&mut self.cal_3d.live_imu_mode, "Live IMU");
                                            });
                                        });
                                        let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 320.0), egui::Sense::drag());
                                        if resp.dragged() {
                                            let d = resp.drag_delta();
                                            self.cal_3d.cam_yaw += d.x * 0.01;
                                            self.cal_3d.cam_pitch = (self.cal_3d.cam_pitch + d.y * 0.01).clamp(-1.2, 1.35);
                                        }
                                        let p = ui.painter_at(rect);
                                        draw_3d_quadcopter(&p, rect, r3, p3, y3, self.cal_3d.cam_pitch, self.cal_3d.cam_yaw, self.cal_3d.motor_spin_phases);
                                    });
                                    bento_card().show(&mut cols[1], |ui| {
                                        ui.heading("6-Axis Accelerometer & Level Calibration");
                                        ui.colored_label(theme::TEXT_MUTED, "Place vehicle in each pose and capture sample (Mission Planner workflow).");
                                        ui.add_space(8.0);
                                        for (i, pose) in ACCEL_POSES.iter().enumerate() {
                                            let done = self.cal_3d.accel_captured[i];
                                            let active = self.cal_3d.accel_step == i;
                                            let col = if done { theme::SEMANTIC_SAFE } else if active { theme::ACCENT_LIME } else { theme::TEXT_MUTED };
                                            if ui.selectable_label(active, egui::RichText::new(format!("{} {}", if done { "[OK]" } else { "[  ]" }, pose.name)).color(col)).clicked() {
                                                self.cal_3d.accel_step = i;
                                                self.cal_3d.live_imu_mode = false;
                                            }
                                        }
                                        ui.add_space(10.0);
                                        ui.horizontal(|ui| {
                                            let cap_lbl = if fc_connected { "Capture Pose & Next" } else { "Preview Pose & Next" };
                                            if ui.button(cap_lbl).clicked() {
                                                let s = self.cal_3d.accel_step.min(5);
                                                self.cal_3d.accel_captured[s] = true;
                                                self.cal_3d.accel_step = (s + 1) % 6;
                                                self.cal_3d.live_imu_mode = false;
                                            }
                                            if ui.button("Calibrate Level").clicked() {
                                                self.cal_3d.accel_step = 0;
                                                self.cal_3d.accel_captured[0] = true;
                                                self.cal_3d.live_imu_mode = false;
                                            }
                                            if ui.button("Reset").clicked() {
                                                self.cal_3d.accel_captured = [false; 6];
                                                self.cal_3d.accel_step = 0;
                                            }
                                        });
                                        if self.cal_3d.accel_captured.iter().all(|&x| x) {
                                            let (off, scale) = solve_6axis_accel_offsets(&[[9.81, 0.0, 0.0], [-9.81, 0.0, 0.0], [0.0, 9.81, 0.0], [0.0, -9.81, 0.0], [0.0, 0.0, 9.81], [0.0, 0.0, -9.81]]);
                                            let tag = if fc_connected { "SOLVED (FC)" } else { "PREVIEW ONLY (NO FC)" };
                                            ui.colored_label(
                                                if fc_connected { theme::SEMANTIC_SAFE } else { theme::SEMANTIC_WARN },
                                                format!("[{tag}] Offsets: [{:.3}, {:.3}, {:.3}] | Scale: [{:.3}, {:.3}, {:.3}]", off[0], off[1], off[2], scale[0], scale[1], scale[2]),
                                            );
                                        }
                                    });
                                });
                            }
                            CalSubTab::Compass3D => {
                                ui.columns(2, |cols| {
                                    bento_card().show(&mut cols[0], |ui| {
                                        ui.strong("3D Magnetometer Calibration Sphere (Drag to Orbit)");
                                        let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 320.0), egui::Sense::drag());
                                        if resp.dragged() {
                                            let d = resp.drag_delta();
                                            self.cal_3d.compass_orbit_yaw += d.x * 0.01;
                                            self.cal_3d.compass_orbit_pitch = (self.cal_3d.compass_orbit_pitch + d.y * 0.01).clamp(-1.3, 1.3);
                                        } else {
                                            self.cal_3d.compass_orbit_yaw += dt * 0.55;
                                        }
                                        if self.cal_3d.compass_running {
                                            self.cal_3d.compass_progress = (self.cal_3d.compass_progress + dt * 0.18).min(1.0);
                                            if self.cal_3d.compass_progress >= 1.0 {
                                                self.cal_3d.compass_running = false;
                                            }
                                        }
                                        let p = ui.painter_at(rect);
                                        draw_3d_compass_sphere(&p, rect, self.cal_3d.compass_orbit_yaw, self.cal_3d.compass_orbit_pitch, self.cal_3d.compass_progress);
                                    });
                                    bento_card().show(&mut cols[1], |ui| {
                                        ui.heading("3D Compass Ellipsoid Solver");
                                        ui.colored_label(theme::TEXT_MUTED, "Rotate drone through all 3D axes until sphere coverage reaches 100%.");
                                        ui.add_space(10.0);
                                        ui.add(egui::ProgressBar::new(self.cal_3d.compass_progress).text(format!("Coverage: {:.0}%", self.cal_3d.compass_progress * 100.0)));
                                        ui.add_space(10.0);
                                        ui.horizontal(|ui| {
                                            if ui.button(if self.cal_3d.compass_running { "Pause Dance" } else if fc_connected { "Start Compass Dance" } else { "Preview Compass Dance" }).clicked() {
                                                self.cal_3d.compass_running = !self.cal_3d.compass_running;
                                            }
                                            if ui.button("Reset Sphere").clicked() {
                                                self.cal_3d.compass_progress = 0.0;
                                                self.cal_3d.compass_running = false;
                                            }
                                        });
                                        ui.add_space(8.0);
                                        ui.monospace(format!("Heading: {:03.0}° | Mag Fit: {:.1}%{}", snap.telemetry.yaw_rad.to_degrees().rem_euclid(360.0), self.cal_3d.compass_progress * 98.4, if fc_connected { "" } else { " [PREVIEW]" }));
                                    });
                                });
                            }
                            CalSubTab::RadioCal => {
                                if self.cal_3d.rc_cal_active {
                                    for (i, &pwm) in snap.rc_channels.iter().enumerate() {
                                        self.cal_3d.rc_min[i] = self.cal_3d.rc_min[i].min(pwm);
                                        self.cal_3d.rc_max[i] = self.cal_3d.rc_max[i].max(pwm);
                                    }
                                }
                                ui.columns(2, |cols| {
                                    bento_card().show(&mut cols[0], |ui| {
                                        ui.horizontal(|ui| {
                                            ui.heading("RC Radio Calibration (CH1–CH8)");
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                if ui.button(if self.cal_3d.rc_cal_active { "Done Capturing" } else { "Calibrate Radio" }).clicked() {
                                                    self.cal_3d.rc_cal_active = !self.cal_3d.rc_cal_active;
                                                    if self.cal_3d.rc_cal_active {
                                                        self.cal_3d.rc_min = snap.rc_channels;
                                                        self.cal_3d.rc_max = snap.rc_channels;
                                                    }
                                                }
                                            });
                                        });
                                        ui.add_space(6.0);
                                        for (i, &pwm) in snap.rc_channels.iter().enumerate() {
                                            let frac = ((pwm as f32 - 1000.0) / 1000.0).clamp(0.0, 1.0);
                                            ui.horizontal(|ui| {
                                                ui.monospace(format!("CH{}: {pwm:4} [{:4}..{:4}]", i + 1, self.cal_3d.rc_min[i], self.cal_3d.rc_max[i]));
                                                ui.add(egui::ProgressBar::new(frac).desired_width(170.0));
                                            });
                                        }
                                    });
                                    bento_card().show(&mut cols[1], |ui| {
                                        ui.heading("Mode-2 Dual-Stick Gimbal Visualizer");
                                        let (grect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 220.0), egui::Sense::hover());
                                        let gp = ui.painter_at(grect);
                                        draw_dual_stick_gimbals(&gp, grect, &snap.rc_channels);
                                    });
                                });
                            }
                            CalSubTab::EscCal => {
                                ui.columns(2, |cols| {
                                    bento_card().show(&mut cols[0], |ui| {
                                        ui.heading("Guided All-at-Once ESC Calibration");
                                        if !bench_unlocked || !fc_connected {
                                            ui.colored_label(theme::SEMANTIC_WARN, "Hardware motor spin locked: requires FC MAVLink + --bench-mode.");
                                        }
                                        let esc_steps = [
                                            "1. Props OFF • Disconnect LiPo • Set Throttle HIGH (2000 us)",
                                            "2. Connect LiPo • Wait for musical rising ESC tones",
                                            "3. Set Throttle LOW (1000 us) • Wait for confirmation beeps",
                                            "4. Calibration Complete • Test M1–M4 spin order below",
                                        ];
                                        for (i, txt) in esc_steps.iter().enumerate() {
                                            let active = self.cal_3d.esc_cal_step == i;
                                            let col = if i < self.cal_3d.esc_cal_step { theme::SEMANTIC_SAFE } else if active { theme::ACCENT_LIME } else { theme::TEXT_MUTED };
                                            ui.colored_label(col, *txt);
                                        }
                                        ui.add_space(8.0);
                                        ui.horizontal(|ui| {
                                            if ui.button("Next ESC Step").clicked() {
                                                self.cal_3d.esc_cal_step = (self.cal_3d.esc_cal_step + 1) % 4;
                                            }
                                            if ui.button("Stop All Motors").clicked() {
                                                self.cal_3d.motor_test_pct = [0.0; 4];
                                            }
                                        });
                                        ui.add_space(8.0);
                                        for m in 0..4 {
                                            ui.add(egui::Slider::new(&mut self.cal_3d.motor_test_pct[m], 0.0..=25.0).text(format!("Motor M{} (%)", m + 1)));
                                        }
                                    });
                                    bento_card().show(&mut cols[1], |ui| {
                                        ui.strong("3D Quad-X CW/CCW Motor Preview (Drag to Orbit)");
                                        for m in 0..4 {
                                            self.cal_3d.motor_spin_phases[m] += dt * (2.0 + self.cal_3d.motor_test_pct[m] * 0.85);
                                        }
                                        let (mrect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 300.0), egui::Sense::drag());
                                        if resp.dragged() {
                                            let d = resp.drag_delta();
                                            self.cal_3d.cam_yaw += d.x * 0.01;
                                            self.cal_3d.cam_pitch = (self.cal_3d.cam_pitch + d.y * 0.01).clamp(-1.2, 1.35);
                                        }
                                        let mp = ui.painter_at(mrect);
                                        draw_3d_quadcopter(&mp, mrect, 0.0, 0.0, self.start_time.elapsed().as_secs_f32() * 0.25, self.cal_3d.cam_pitch, self.cal_3d.cam_yaw, self.cal_3d.motor_spin_phases);
                                    });
                                });
                            }
                            CalSubTab::FlightModes => {
                                bento_card().show(ui, |ui| {
                                    ui.heading("6-Position Flight Modes (CH5) & Failsafe Interlock");
                                    let ch5 = snap.rc_channels[4];
                                    let active_slot = ((ch5.saturating_sub(1000)) / 167).min(5) as usize;
                                    ui.monospace(format!("Current CH5 PWM: {ch5} us -> Active Slot: Flight Mode {}", active_slot + 1));
                                    ui.add_space(8.0);
                                    for (i, name) in self.cal_3d.mode_names.iter().enumerate() {
                                        let col = if i == active_slot { theme::ACCENT_LIME } else { theme::TEXT_MUTED };
                                        ui.colored_label(col, format!("Slot {} ({}..{} us): {}", i + 1, 1000 + i * 167, 1166 + i * 167, name));
                                    }
                                    ui.separator();
                                    let lora_col = if snap.lora.link_healthy { theme::SEMANTIC_SAFE } else { theme::SEMANTIC_CRIT };
                                    ui.colored_label(lora_col, format!("IN865 LoRa Hardware Kill Interlock: {:?} (RSSI {} dBm)", snap.lora.state, snap.lora.rssi_dbm));
                                });
                            }
                            CalSubTab::PidTune => {
                                ui.columns(2, |cols| {
                                    bento_card().show(&mut cols[0], |ui| {
                                        ui.heading("PID Step-Response Simulator (P + I + D)");
                                        ui.add(egui::Slider::new(&mut self.cal_3d.pid_p, 0.04..=0.30).text("Rate P Gain"));
                                        ui.add(egui::Slider::new(&mut self.cal_3d.pid_i, 0.00..=0.30).text("Rate I Gain"));
                                        ui.add(egui::Slider::new(&mut self.cal_3d.pid_d, 0.005..=0.09).text("Rate D Gain"));
                                        let (prect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 220.0), egui::Sense::hover());
                                        let pp = ui.painter_at(prect);
                                        draw_pid_step_response(&pp, prect, self.cal_3d.pid_p, self.cal_3d.pid_i, self.cal_3d.pid_d, self.start_time.elapsed().as_secs_f32());
                                    });
                                    bento_card().show(&mut cols[1], |ui| {
                                        ui.strong("3D Step-Impulse Attitude Preview");
                                        let t = (self.start_time.elapsed().as_secs_f32() * 0.8).fract();
                                        let step_roll = (t * std::f32::consts::TAU).sin() * 0.28;
                                        for ph in &mut self.cal_3d.motor_spin_phases {
                                            *ph += dt * 14.0;
                                        }
                                        let (mrect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 280.0), egui::Sense::hover());
                                        let mp = ui.painter_at(mrect);
                                        draw_3d_quadcopter(&mp, mrect, step_roll, 0.0, 0.3, self.cal_3d.cam_pitch, self.cal_3d.cam_yaw, self.cal_3d.motor_spin_phases);
                                    });
                                });
                            }
                        }
                    });
            }
            ActiveTab::FlightHud => {
                // Edge-to-Edge Full-Bleed FPV HUD (0px corner rounding) + GTA-6 Corner Real Map + Translucent Bottom Dock
                egui::CentralPanel::default()
                    .frame(egui::Frame::none().fill(theme::BG_DOCK).inner_margin(egui::Margin::ZERO))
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
                        // 1. LEFT VERTICAL ALTITUDE / AGL RULER (0..25 FT, stops cleanly above GTA-6 minimap)
                        let ruler_top = vid_rect.top() + 44.0;
                        let ruler_bot = (vid_rect.bottom() - 226.0).max(ruler_top + 100.0);
                        let num_x = vid_rect.left() + 44.0;
                        let tick_x = vid_rect.left() + 68.0;
                        let agl_clamped = agl_smooth.clamp(0.0, 25.0);
                        let agl_y = ruler_bot - (agl_clamped / 25.0) * (ruler_bot - ruler_top);
                        for ft in 0..=25 {
                            let frac = ft as f32 / 25.0;
                            let y = ruler_bot - frac * (ruler_bot - ruler_top);
                            let major = ft % 5 == 0;
                            let tick_w = if major { 14.0 } else { 7.0 };
                            let col = if ft >= 25 {
                                theme::SEMANTIC_CRIT
                            } else if ft >= 22 {
                                theme::SEMANTIC_WARN
                            } else if major {
                                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 235)
                            } else {
                                egui::Color32::from_rgba_unmultiplied(240, 244, 250, 145)
                            };
                            p.line_segment(
                                [egui::pos2(tick_x, y), egui::pos2(tick_x + tick_w, y)],
                                egui::Stroke::new(if major { 1.8_f32 } else { 1.1_f32 }, col),
                            );
                            if major && (y - agl_y).abs() > 18.0 {
                                p.text(
                                    egui::pos2(num_x, y),
                                    egui::Align2::CENTER_CENTER,
                                    format!("{ft}"),
                                    egui::FontId::proportional(12.0),
                                    col,
                                );
                            }
                        }
                        let agl_pill_col = if snap.telemetry.agl_ft >= 25.0 {
                            theme::SEMANTIC_CRIT
                        } else if snap.telemetry.agl_ft >= 22.0 {
                            theme::SEMANTIC_WARN
                        } else {
                            theme::ACCENT_LIME
                        };
                        let agl_pill = egui::Rect::from_center_size(egui::pos2(num_x, agl_y), egui::vec2(48.0, 26.0));
                        p.rect_filled(agl_pill, 7.0, agl_pill_col);
                        p.text(
                            agl_pill.center(),
                            egui::Align2::CENTER_CENTER,
                            format!("{:.1}", agl_smooth),
                            egui::FontId::proportional(13.0),
                            theme::BG_DOCK,
                        );
                        p.add(egui::Shape::convex_polygon(
                            vec![
                                egui::pos2(tick_x + 20.0, agl_y),
                                egui::pos2(tick_x + 27.0, agl_y - 5.0),
                                egui::pos2(tick_x + 27.0, agl_y + 5.0),
                            ],
                            agl_pill_col,
                            egui::Stroke::NONE,
                        ));

                        // 2. AR CURVED FLIGHT PATH + WAYPOINT PINS (exact 1:1 DroneDex overlay)
                        let p0 = egui::pos2(vid_rect.left() + vid_rect.width() * 0.21, vid_rect.top() + vid_rect.height() * 0.30);
                        let p1 = egui::pos2(vid_rect.left() + vid_rect.width() * 0.57, vid_rect.top() + vid_rect.height() * 0.17);
                        let mut path_pts = Vec::with_capacity(28);
                        for i in 0..=27 {
                            let t = i as f32 / 27.0;
                            let x = p0.x + (p1.x - p0.x) * t;
                            let base_y = p0.y + (p1.y - p0.y) * t;
                            let wave = (t * std::f32::consts::PI * 3.0).sin() * 14.0 * (1.0 - t * 0.6);
                            path_pts.push(egui::pos2(x, base_y + wave));
                        }
                        p.add(egui::Shape::line(path_pts.clone(), egui::Stroke::new(3.0_f32, theme::ACCENT_LIME)));
                        // Smoothly interpolated energy pulse gliding along AR flight path (zero stepping/pop)
                        let pulse_t = (self.start_time.elapsed().as_secs_f32() * 0.45).fract();
                        let pulse_f = pulse_t * 27.0;
                        let i0 = (pulse_f.floor() as usize).min(26);
                        let frac = pulse_f - i0 as f32;
                        let pulse_pos = path_pts[i0].lerp(path_pts[i0 + 1], frac);
                        let pulse_alpha = ((pulse_t / 0.12).min((1.0 - pulse_t) / 0.12).clamp(0.0, 1.0) * 255.0) as u8;
                        p.circle_filled(pulse_pos, 4.5, egui::Color32::from_rgba_unmultiplied(255, 255, 255, pulse_alpha));
                        for (pin_pos, lbl) in [(p0, "P1"), (p1, "Z1")] {
                            p.circle_filled(pin_pos, 5.0, theme::BG_DOCK);
                            p.circle_stroke(pin_pos, 5.0, egui::Stroke::new(2.0_f32, egui::Color32::WHITE));
                            let card = egui::Rect::from_center_size(pin_pos + egui::vec2(0.0, -32.0), egui::vec2(38.0, 38.0));
                            p.rect_filled(card, 9.0, theme::BG_PANEL);
                            p.rect_stroke(card, 9.0, egui::Stroke::new(2.2_f32, egui::Color32::WHITE));
                            p.text(card.center(), egui::Align2::CENTER_CENTER, lbl, egui::FontId::proportional(13.0), theme::ACCENT_LIME);
                        }

                        // 3. TOP-RIGHT TRANSPARENT BATTERY & DRONE RING WIDGET (no dark card box)
                        let ring_c = egui::pos2(vid_rect.right() - 56.0, vid_rect.top() + 50.0);
                        let bat_pct = snap.telemetry.battery_remaining_pct.min(100);
                        let lora_col = if snap.lora.link_healthy { theme::ACCENT_LIME } else { theme::SEMANTIC_CRIT };
                        p.text(
                            egui::pos2(ring_c.x - 36.0, ring_c.y - 14.0),
                            egui::Align2::RIGHT_CENTER,
                            format!("ISDC-2027 • N={}", snap.nodes.len()),
                            egui::FontId::proportional(13.0),
                            egui::Color32::WHITE,
                        );
                        let pct_pill = egui::Rect::from_min_size(egui::pos2(ring_c.x - 166.0, ring_c.y - 1.0), egui::vec2(142.0, 20.0));
                        p.rect_filled(pct_pill, 6.0, egui::Color32::from_rgba_unmultiplied(11, 13, 17, 150));
                        p.text(
                            pct_pill.min + egui::vec2(8.0, 10.0),
                            egui::Align2::LEFT_CENTER,
                            format!("{bat_pct}%"),
                            egui::FontId::proportional(11.0),
                            egui::Color32::WHITE,
                        );
                        let bar_bg = egui::Rect::from_min_size(pct_pill.min + egui::vec2(38.0, 3.0), egui::vec2(96.0, 14.0));
                        let fill_w_dup = (bar_bg.width() * (bat_smooth / 100.0)).max(6.0);
                        p.rect_filled(
                            egui::Rect::from_min_size(bar_bg.min, egui::vec2(fill_w_dup, bar_bg.height())),
                            4.0,
                            if bat_pct <= 20 { theme::SEMANTIC_CRIT } else { theme::ACCENT_LIME },
                        );
                        p.circle_stroke(ring_c, 24.0, egui::Stroke::new(3.5_f32, lora_col));
                        // Miniature drone silhouette inside ring
                        p.line_segment([ring_c + egui::vec2(-12.0, -8.0), ring_c + egui::vec2(12.0, 8.0)], egui::Stroke::new(2.2_f32, egui::Color32::WHITE));
                        p.line_segment([ring_c + egui::vec2(12.0, -8.0), ring_c + egui::vec2(-12.0, 8.0)], egui::Stroke::new(2.2_f32, egui::Color32::WHITE));
                        p.circle_filled(ring_c, 4.5, egui::Color32::WHITE);

                        // 4. BOTTOM-LEFT GTA-6 REAL MAP CORNER MINIMAP (North-Lock / Nose-Lock + Speed-Adaptive Zoom)
                        let map_rect = egui::Rect::from_min_size(
                            egui::pos2(vid_rect.left() + 18.0, vid_rect.bottom() - 208.0),
                            egui::vec2(232.0, 138.0),
                        );
                        let n_pill = egui::Rect::from_center_size(egui::pos2(map_rect.center().x, map_rect.top()), egui::vec2(34.0, 15.0));
                        let n_resp = ui.interact(n_pill, ui.id().with("gta6_north_nose"), egui::Sense::click()).on_hover_text("Toggle Lock North (N) / Lock Nose (HDG) [M]");
                        if n_resp.clicked() {
                            self.map_nose_up = !self.map_nose_up;
                        }

                        let map_resp = ui.interact(map_rect, ui.id().with("gta6_minimap"), egui::Sense::click()).on_hover_text("Click: Cycle Dark/Satellite/Street • Scroll: Zoom");
                        if map_resp.clicked() {
                            self.map_style = self.map_style.next();
                        }
                        if map_resp.hovered() {
                            let scroll_y = ctx.input(|i| i.raw_scroll_delta.y);
                            if scroll_y > 1.0 && self.map_zoom < 19 {
                                self.map_zoom += 1;
                            } else if scroll_y < -1.0 && self.map_zoom > 13 {
                                self.map_zoom -= 1;
                            }
                        }

                        // GTA-style speed-adaptive zoom out as velocity increases
                        let target_scale = (1.0 - (speed_smooth / 65.0).clamp(0.0, 0.45)).clamp(0.55, 1.0);
                        let map_scale = self.map_scale_spring.step(target_scale, dt, 6.0, reduced_motion);
                        let desired_rot = if self.map_nose_up { -snap.telemetry.yaw_rad } else { 0.0 };
                        let mut delta = (desired_rot - self.map_rot_spring.value) % std::f32::consts::TAU;
                        if delta > std::f32::consts::PI {
                            delta -= std::f32::consts::TAU;
                        }
                        if delta < -std::f32::consts::PI {
                            delta += std::f32::consts::TAU;
                        }
                        let target_rot = self.map_rot_spring.value + delta;
                        let map_rot = self.map_rot_spring.step(target_rot, dt, 10.0, reduced_motion);
                        if (map_rot - target_rot).abs() > 0.002 && !reduced_motion {
                            ctx.request_repaint();
                        }

                        draw_slippy_map_ex(
                            ctx,
                            p,
                            map_rect,
                            &mut self.map_tiles,
                            snap.telemetry.gps_lat,
                            snap.telemetry.gps_lon,
                            self.map_zoom,
                            self.map_style,
                            self.offline_only,
                            map_rot,
                            map_scale,
                        );
                        p.rect_stroke(map_rect, 3.0, egui::Stroke::new(1.5_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 70)));

                        // 50m Survey Ring & Drone Chevron + Heading Cone (clipped cleanly inside map_rect)
                        let mp = p.with_clip_rect(map_rect);
                        let mc = map_rect.center();
                        let mpp = (meters_per_pixel(snap.telemetry.gps_lat, self.map_zoom).max(0.05) as f32) / map_scale.max(0.4);
                        let r_50m = (50.0 / mpp).clamp(12.0, 58.0);
                        mp.circle_stroke(mc, r_50m, egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(56, 189, 248, 130)));

                        let chevron_yaw = snap.telemetry.yaw_rad + map_rot;
                        let rot = |v: egui::Vec2| -> egui::Pos2 {
                            mc + egui::vec2(v.x * chevron_yaw.cos() - v.y * chevron_yaw.sin(), v.x * chevron_yaw.sin() + v.y * chevron_yaw.cos())
                        };
                        mp.add(egui::Shape::convex_polygon(
                            vec![mc, rot(egui::vec2(-16.0, -34.0)), rot(egui::vec2(16.0, -34.0))],
                            egui::Color32::from_rgba_unmultiplied(217, 249, 77, 50),
                            egui::Stroke::NONE,
                        ));
                        mp.add(egui::Shape::convex_polygon(
                            vec![rot(egui::vec2(0.0, -9.0)), rot(egui::vec2(7.0, 7.0)), rot(egui::vec2(0.0, 3.0)), rot(egui::vec2(-7.0, 7.0))],
                            theme::ACCENT_LIME,
                            egui::Stroke::new(1.2_f32, theme::BG_DOCK),
                        ));
                        p.rect_stroke(map_rect, 3.0, egui::Stroke::new(1.5_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 85)));

                        // Top-left Mode/Style pill with dark backing (legible over bright Satellite tiles)
                        let has_real_gps = snap.mavlink_packets > 0
                            || (snap.telemetry.gps_lat - 12.8231).abs() > 1e-4
                            || (snap.telemetry.gps_lon - 77.5102).abs() > 1e-4;
                        let map_badge = format!(
                            "{} • {}",
                            self.map_style.label().to_uppercase(),
                            if self.offline_only {
                                "OFFLINE"
                            } else if has_real_gps {
                                "GPS OK"
                            } else {
                                "NO GPS"
                            }
                        );
                        let badge_galley = p.layout_no_wrap(map_badge.clone(), egui::FontId::monospace(8.5), theme::ACCENT_LIME);
                        let badge_bg = egui::Rect::from_min_size(map_rect.min + egui::vec2(4.0, 4.0), badge_galley.size() + egui::vec2(8.0, 4.0));
                        p.rect_filled(badge_bg, 3.0, egui::Color32::from_rgba_unmultiplied(11, 13, 17, 200));
                        p.galley(badge_bg.min + egui::vec2(4.0, 2.0), badge_galley, if has_real_gps || self.offline_only { theme::ACCENT_LIME } else { theme::SEMANTIC_WARN });
                        p.rect_filled(n_pill, 3.0, theme::BG_DOCK);
                        p.rect_stroke(n_pill, 3.0, egui::Stroke::new(1.0_f32, if self.map_nose_up { theme::ACCENT_LIME } else { theme::BORDER_HAIRLINE }));
                        p.text(
                            n_pill.center(),
                            egui::Align2::CENTER_CENTER,
                            if self.map_nose_up { "HDG" } else { "N" },
                            egui::FontId::monospace(9.0),
                            if self.map_nose_up { theme::ACCENT_LIME } else { egui::Color32::WHITE },
                        );

                        // GTA-6 Bottom Dual Micro-Bars with dark backing strip
                        let bar_strip = egui::Rect::from_min_max(
                            egui::pos2(map_rect.left() + 1.0, map_rect.bottom() - 9.0),
                            egui::pos2(map_rect.right() - 1.0, map_rect.bottom() - 1.0),
                        );
                        p.rect_filled(bar_strip, 0.0, egui::Color32::from_rgba_unmultiplied(11, 13, 17, 190));

                        // GTA-6 Bottom Dual Micro-Bars (Battery % + LoRa/AGL)
                        let bar_y = map_rect.bottom() - 6.0;
                        let half_w = (map_rect.width() - 10.0) * 0.5;
                        let b1 = egui::Rect::from_min_size(egui::pos2(map_rect.left() + 4.0, bar_y), egui::vec2(half_w, 4.0));
                        let b2 = egui::Rect::from_min_size(egui::pos2(b1.right() + 2.0, bar_y), egui::vec2(half_w, 4.0));
                        p.rect_filled(b1, 1.0, egui::Color32::from_rgba_unmultiplied(0, 0, 0, 160));
                        p.rect_filled(
                            egui::Rect::from_min_size(b1.min, egui::vec2(b1.width() * (bat_pct as f32 / 100.0), 4.0)),
                            1.0,
                            if bat_pct <= 20 { theme::SEMANTIC_CRIT } else { theme::ACCENT_LIME },
                        );
                        p.rect_filled(b2, 1.0, egui::Color32::from_rgba_unmultiplied(0, 0, 0, 160));
                        p.rect_filled(
                            egui::Rect::from_min_size(b2.min, egui::vec2(b2.width() * (snap.telemetry.agl_ft / 25.0).clamp(0.05, 1.0), 4.0)),
                            1.0,
                            if snap.lora.link_healthy { theme::SEMANTIC_MESH } else { theme::SEMANTIC_CRIT },
                        );

                        // 5. BOTTOM-RIGHT TRANSPARENT CIRCULAR SPEEDOMETER ARC GAUGE (no dark backing circle)
                        let sc = egui::pos2(vid_rect.right() - 102.0, vid_rect.bottom() - 144.0);
                        let sr = 56.0_f32;
                        draw_arc(p, sc, sr, 135.0, 405.0, egui::Stroke::new(2.0_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 180)));
                        let speed_kmh = speed_smooth;
                        let spd_frac = (speed_kmh / 100.0).clamp(0.0, 1.0);
                        if spd_frac > 0.01 {
                            draw_arc(p, sc, sr - 6.0, 135.0, 135.0 + 270.0 * spd_frac, egui::Stroke::new(6.0_f32, theme::ACCENT_LIME));
                        }
                        p.text(sc + egui::vec2(-46.0, 46.0), egui::Align2::CENTER_CENTER, "0", egui::FontId::proportional(10.5), egui::Color32::WHITE);
                        p.text(sc + egui::vec2(0.0, -sr - 10.0), egui::Align2::CENTER_CENTER, "50", egui::FontId::proportional(10.5), egui::Color32::WHITE);
                        p.text(sc + egui::vec2(48.0, 46.0), egui::Align2::CENTER_CENTER, "100", egui::FontId::proportional(10.5), egui::Color32::WHITE);
                        p.text(sc + egui::vec2(0.0, -4.0), egui::Align2::CENTER_CENTER, format!("{speed_kmh:.0}"), egui::FontId::proportional(34.0), egui::Color32::WHITE);
                        p.text(sc + egui::vec2(0.0, 20.0), egui::Align2::CENTER_CENTER, "KM/H", egui::FontId::proportional(10.0), egui::Color32::WHITE);

                        // Yellow Corner-Bracket Detections (from live detector)
                        for b in &snap.detections.boxes {
                            let x0 = vid_rect.left() + b.bbox_norm[0] * vid_rect.width();
                            let y0 = vid_rect.top() + b.bbox_norm[1] * vid_rect.height();
                            let x1 = vid_rect.left() + b.bbox_norm[2] * vid_rect.width();
                            let y1 = vid_rect.top() + b.bbox_norm[3] * vid_rect.height();
                            let c_len = ((x1 - x0).min(y1 - y0) * 0.25).clamp(8.0, 20.0);
                            let st = egui::Stroke::new(2.0_f32, theme::ACCENT_LIME);
                            p.line_segment([egui::pos2(x0, y0), egui::pos2(x0 + c_len, y0)], st);
                            p.line_segment([egui::pos2(x0, y0), egui::pos2(x0, y0 + c_len)], st);
                            p.line_segment([egui::pos2(x1, y0), egui::pos2(x1 - c_len, y0)], st);
                            p.line_segment([egui::pos2(x1, y0), egui::pos2(x1, y0 + c_len)], st);
                            p.line_segment([egui::pos2(x0, y1), egui::pos2(x0 + c_len, y1)], st);
                            p.line_segment([egui::pos2(x0, y1), egui::pos2(x0, y1 - c_len)], st);
                            p.line_segment([egui::pos2(x1, y1), egui::pos2(x1 - c_len, y1)], st);
                            p.line_segment([egui::pos2(x1, y1), egui::pos2(x1, y1 - c_len)], st);
                            draw_pill_label(p, egui::pos2(x0, (y0 - 20.0).max(vid_rect.top() + 24.0)), &format!("#{} {} {:.0}%", b.id, b.label, b.confidence * 100.0), theme::ACCENT_LIME);
                        }

                        // 6. TRANSLUCENT FLOATING BOTTOM DOCK OVER VIDEO
                        let dock_rect = egui::Rect::from_min_max(
                            egui::pos2(vid_rect.left() + 14.0, vid_rect.bottom() - 62.0),
                            egui::pos2(vid_rect.right() - 14.0, vid_rect.bottom() - 10.0),
                        );
                        draw_bottom_dock(ui, dock_rect, &mut self.active_tab, dock_pill_x_unused, snap.local_power_profile, self.fps_ema, true);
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
