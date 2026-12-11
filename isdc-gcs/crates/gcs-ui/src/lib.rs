//! Layer 5 (UI): Adaptive 30-240 Hz WGPU/egui Tactical Cockpit (`gcs-ui`)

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
use gcs_vision::{compute_loupe_roi, VisionPipelineConfig};
use std::time::Instant;
use triple_buffer::Output;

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
    target_box: [f32; 4],
    show_loupe: f32,
    alert_level: f32,
    _pad0: f32,
    _pad1: f32,
}

struct HudShaderResources {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
}

impl HudShaderResources {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ISDC HUD WGSL Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/hud_pipeline.wgsl").into()),
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("HUD Uniforms"),
            size: std::mem::size_of::<HudShaderUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HUD BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("HUD BG"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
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
            bind_group,
            uniform_buffer,
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum ActiveTab {
    FlightHud,
    MissionAssistant,
    BenchAndLogs,
}

pub struct GcsApp {
    rx: Output<HudSnapshot>,
    power_override_tx: std::sync::mpsc::Sender<PowerProfile>,
    start_time: Instant,
    last_frame: Instant,
    roll_spring: SpringF32,
    pitch_spring: SpringF32,
    reticle_x_spring: SpringF32,
    reticle_y_spring: SpringF32,
    mission: MissionAssistantState,
    vision_cfg: VisionPipelineConfig,
    active_tab: ActiveTab,
    fps_ema: f32,
}

impl GcsApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        rx: Output<HudSnapshot>,
        power_override_tx: std::sync::mpsc::Sender<PowerProfile>,
    ) -> Self {
        theme::apply_tactical_theme(&cc.egui_ctx);
        if let Some(rs) = cc.wgpu_render_state.as_ref() {
            let res = HudShaderResources::new(&rs.device, rs.target_format);
            rs.renderer
                .write()
                .callback_resources
                .insert(res);
        }
        Self {
            rx,
            power_override_tx,
            start_time: Instant::now(),
            last_frame: Instant::now(),
            roll_spring: SpringF32::new(0.0),
            pitch_spring: SpringF32::new(0.0),
            reticle_x_spring: SpringF32::new(0.0),
            reticle_y_spring: SpringF32::new(0.0),
            mission: MissionAssistantState::default(),
            vision_cfg: VisionPipelineConfig::default(),
            active_tab: ActiveTab::FlightHud,
            fps_ema: 60.0,
        }
    }
}

impl eframe::App for GcsApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().max(0.0005);
        self.last_frame = now;
        self.fps_ema = self.fps_ema * 0.92 + (1.0 / dt) * 0.08;

        // Wait-free read from TripleBuffer (0 mutexes!)
        let snap = self.rx.read().clone();
        let reduced_motion = snap.local_power_profile == PowerProfile::Eco;

        // F9 cycles Power Profile Override (CompetitionMax <-> Auto <-> Eco)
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

        // Top Bar: AGL Ceiling, Role, Power Toggle, Tabs
        egui::TopBottomPanel::top("top_cockpit_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.strong("ISDC-GCS");
                ui.separator();

                let agl = snap.telemetry.agl_ft;
                let (agl_col, agl_tag) = if agl >= 25.0 {
                    (theme::SEMANTIC_CRIT, "CEILING EXCEEDED!")
                } else if agl >= 22.0 {
                    (theme::SEMANTIC_WARN, "CEILING WARN")
                } else {
                    (theme::SEMANTIC_SAFE, "AGL OK")
                };
                ui.colored_label(
                    agl_col,
                    egui::RichText::new(format!("AGL {agl:04.1} FT [{agl_tag}]"))
                        .monospace()
                        .strong(),
                );
                ui.separator();

                ui.colored_label(
                    theme::SEMANTIC_MESH,
                    format!("{} | {} Hz | {:.0} FPS", snap.assignments.local_role.label(), snap.panel_hz, self.fps_ema),
                );
                ui.separator();

                if ui.button(format!("PWR: {} (F9)", snap.local_power_profile.label())).clicked() {
                    let next = match snap.local_power_profile {
                        PowerProfile::CompetitionMax => PowerProfile::Auto,
                        PowerProfile::Auto => PowerProfile::Eco,
                        PowerProfile::Eco => PowerProfile::CompetitionMax,
                    };
                    let _ = self.power_override_tx.send(next);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.selectable_value(&mut self.active_tab, ActiveTab::BenchAndLogs, "Bench & Logs");
                    ui.selectable_value(&mut self.active_tab, ActiveTab::MissionAssistant, "Mission");
                    ui.selectable_value(&mut self.active_tab, ActiveTab::FlightHud, "Flight HUD");
                });
            });
        });

        // Multi-Laptop Adaptive Sidebar: auto-hidden for PilotPrimary in N>=2, visible for Solo / CoPilot
        let show_sidebar = snap.assignments.local_role != MeshTopologyRole::PilotPrimary
            || self.active_tab != ActiveTab::FlightHud;

        if show_sidebar {
            egui::SidePanel::left("mesh_and_mission_panel")
                .default_width(270.0)
                .show(ctx, |ui| {
                    ui.heading("Elastic Mesh Nodes");
                    for n in &snap.nodes {
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                ui.colored_label(theme::SEMANTIC_MESH, &n.hostname);
                                ui.label(format!("({})", n.gpu_tier.label()));
                            });
                            ui.label(format!("{} | {}% Bat | {}", n.power_profile.label(), n.battery_pct, n.panel_hz));
                        });
                    }
                    ui.separator();
                    ui.heading("Legal Mission Assistant");
                    ui.label(format!("Science Zones: {:?}", self.mission.zone_samples));
                    if ui.button("Bookmark Zone 1").clicked() {
                        self.mission.record_zone_sample(1);
                    }
                    if ui.button("Bookmark Zone 2").clicked() {
                        self.mission.record_zone_sample(2);
                    }
                    if ui.button("Bookmark Zone 3").clicked() {
                        self.mission.record_zone_sample(3);
                    }
                });
        }

        // Main Viewport: Custom WGSL Shader + Floating Tactical Badges
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(theme::BG_CANVAS))
            .show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                let loupe_roi = compute_loupe_roi(&snap.detections, self.vision_cfg.loupe_zoom)
                    .unwrap_or([0.375, 0.375, 0.625, 0.625]);
                let alert_level = if snap.telemetry.agl_ft >= 25.0 || snap.lora.state == KillSwitchState::Triggered {
                    2.0
                } else if snap.telemetry.agl_ft >= 22.0 || snap.peer_lost_banner.is_some() {
                    1.0
                } else {
                    0.0
                };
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
                    target_box: [0.0; 4],
                    show_loupe: if snap.assignments.local_role != MeshTopologyRole::PilotPrimary { 1.0 } else { 0.0 },
                    alert_level,
                    _pad0: 0.0,
                    _pad1: 0.0,
                };

                let cb = egui_wgpu::Callback::new_paint_callback(
                    rect,
                    HudPaintCallback { uniforms },
                );
                ui.painter().add(cb);

                // Bottom-Right Telemetry & Battery Sag Pill (O(1) Glanceable)
                let hover_sec = predict_hover_seconds_remaining(&snap.telemetry, 0.018, 5200.0);
                egui::Area::new(egui::Id::new("telem_pill"))
                    .anchor(egui::Align2::RIGHT_BOTTOM, [-14.0, -14.0])
                    .show(ctx, |ui| {
                        egui::Frame::none()
                            .fill(egui::Color32::from_rgba_unmultiplied(18, 24, 33, 225))
                            .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE))
                            .inner_margin(10.0)
                            .rounding(4.0)
                            .show(ui, |ui| {
                                ui.colored_label(
                                    theme::TEXT_PRIMARY,
                                    egui::RichText::new(format!(
                                        "BAT {}S {:.2}V ({:.0}s hover) | RC-FIRST",
                                        snap.telemetry.battery_cells,
                                        snap.telemetry.battery_v,
                                        hover_sec
                                    ))
                                    .monospace(),
                                );
                                let ks_col = if snap.lora.link_healthy {
                                    theme::SEMANTIC_SAFE
                                } else {
                                    theme::SEMANTIC_CRIT
                                };
                                ui.colored_label(
                                    ks_col,
                                    egui::RichText::new(format!(
                                        "IN865 {:.1}MHz | RSSI {}dBm | {:?}",
                                        snap.lora.freq_mhz, snap.lora.rssi_dbm, snap.lora.state
                                    ))
                                    .monospace(),
                                );
                            });
                    });
            });

        if snap.local_power_profile == PowerProfile::Eco {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        } else {
            ctx.request_repaint();
        }
    }
}

struct HudPaintCallback {
    uniforms: HudShaderUniforms,
}

impl egui_wgpu::CallbackTrait for HudPaintCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(res) = resources.get::<HudShaderResources>() {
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
