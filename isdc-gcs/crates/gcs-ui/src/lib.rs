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
use gcs_vision::phone_bridge::LiveFrame;
use gcs_vision::{compute_loupe_roi, VisionPipelineConfig};
use std::sync::Arc;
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
    pub active_camera_label: String,
    pub live_frame: Option<Arc<LiveFrame>>,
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
    has_live_video: f32,
    _pad1: f32,
}

struct HudShaderResources {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    cam_tex: wgpu::Texture,
    cam_size: (u32, u32),
    last_seq: u64,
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
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Cam Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let cam_tex = Self::create_cam_texture(device, 4, 4);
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bind_group = Self::create_bind_group(device, &bgl, &uniform_buffer, &cam_tex, &sampler);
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
            cam_tex,
            cam_size: (4, 4),
            last_seq: 0,
        }
    }

    fn create_cam_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Live Camera Frame"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn create_bind_group(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        cam_tex: &wgpu::Texture,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        let view = cam_tex.create_view(&wgpu::TextureViewDescriptor::default());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("HUD BG"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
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
    cam_switch_tx: std::sync::mpsc::Sender<u8>,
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
    selected_cam: u8,
}

impl GcsApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        rx: Output<HudSnapshot>,
        power_override_tx: std::sync::mpsc::Sender<PowerProfile>,
        cam_switch_tx: std::sync::mpsc::Sender<u8>,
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
            cam_switch_tx,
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
            selected_cam: 1,
        }
    }
}

impl eframe::App for GcsApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().max(0.0005);
        self.last_frame = now;
        self.fps_ema = self.fps_ema * 0.92 + (1.0 / dt) * 0.08;

        let snap = self.rx.read().clone();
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
                    format!("{} | {} | {:.0} FPS", snap.assignments.local_role.label(), snap.active_camera_label, self.fps_ema),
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

                if ui.button(if self.selected_cam == 1 { "CAM: PHONE/NADIR" } else { "CAM: LAPTOP/FPV" }).clicked() {
                    self.selected_cam = if self.selected_cam == 1 { 0 } else { 1 };
                    let _ = self.cam_switch_tx.send(self.selected_cam);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.selectable_value(&mut self.active_tab, ActiveTab::BenchAndLogs, "Bench & Logs");
                    ui.selectable_value(&mut self.active_tab, ActiveTab::MissionAssistant, "Mission");
                    ui.selectable_value(&mut self.active_tab, ActiveTab::FlightHud, "Flight HUD");
                });
            });
        });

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
                            ui.label(format!("{} | {}% Bat | {} Hz", n.power_profile.label(), n.battery_pct, n.panel_hz));
                        });
                    }
                    ui.separator();
                    ui.heading("Live Detections");
                    ui.label(format!("Inference: {:.1} ms | {} boxes", snap.detections.inference_ms, snap.detections.boxes.len()));
                    for b in &snap.detections.boxes {
                        ui.colored_label(
                            theme::SEMANTIC_TARGET,
                            format!("#{} {} ({:.0}%)", b.id, b.label, b.confidence * 100.0),
                        );
                    }
                    ui.separator();
                    ui.heading("Legal Mission Assistant");
                    ui.label(format!("Science Zones: {:?}", self.mission.zone_samples));
                    if ui.button("Bookmark Zone 1").clicked() { self.mission.record_zone_sample(1); }
                    if ui.button("Bookmark Zone 2").clicked() { self.mission.record_zone_sample(2); }
                    if ui.button("Bookmark Zone 3").clicked() { self.mission.record_zone_sample(3); }
                });
        }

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
                let has_live_video = if snap.live_frame.is_some() { 1.0 } else { 0.0 };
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
                    has_live_video,
                    _pad1: 0.0,
                };

                let cb = egui_wgpu::Callback::new_paint_callback(
                    rect,
                    HudPaintCallback {
                        uniforms,
                        live_frame: snap.live_frame.clone(),
                    },
                );
                ui.painter().add(cb);

                // Draw live detection bounding boxes over the video viewport
                for b in &snap.detections.boxes {
                    let x0 = rect.left() + b.bbox_norm[0] * rect.width();
                    let y0 = rect.top() + b.bbox_norm[1] * rect.height();
                    let x1 = rect.left() + b.bbox_norm[2] * rect.width();
                    let y1 = rect.top() + b.bbox_norm[3] * rect.height();
                    let box_rect = egui::Rect::from_min_max(egui::pos2(x0, y0), egui::pos2(x1, y1));
                    ui.painter().rect_stroke(box_rect, 2.0, egui::Stroke::new(2.0_f32, theme::SEMANTIC_TARGET));
                    ui.painter().text(
                        egui::pos2(x0 + 4.0, (y0 - 16.0).max(rect.top() + 4.0)),
                        egui::Align2::LEFT_TOP,
                        format!("#{} {} {:.0}%", b.id, b.label, b.confidence * 100.0),
                        egui::FontId::monospace(12.0),
                        theme::SEMANTIC_TARGET,
                    );
                }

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
                                        "BAT {}S {:.2}V ({:.0}s) | VIBE {:.2} | GPS {:.4},{:.4}",
                                        snap.telemetry.battery_cells,
                                        snap.telemetry.battery_v,
                                        hover_sec,
                                        snap.telemetry.vibration_peak,
                                        snap.telemetry.gps_lat,
                                        snap.telemetry.gps_lon,
                                    ))
                                    .monospace(),
                                );
                                let ks_col = if snap.lora.link_healthy { theme::SEMANTIC_SAFE } else { theme::SEMANTIC_CRIT };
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
    live_frame: Option<Arc<LiveFrame>>,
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
            if let Some(ref f) = self.live_frame {
                if f.seq != res.last_seq && f.width > 0 && f.height > 0 {
                    if res.cam_size != (f.width, f.height) {
                        res.cam_tex = HudShaderResources::create_cam_texture(device, f.width, f.height);
                        res.bind_group = HudShaderResources::create_bind_group(
                            device,
                            &res.bgl,
                            &res.uniform_buffer,
                            &res.cam_tex,
                            &res.sampler,
                        );
                        res.cam_size = (f.width, f.height);
                    }
                    queue.write_texture(
                        wgpu::ImageCopyTexture {
                            texture: &res.cam_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        &f.rgba,
                        wgpu::ImageDataLayout {
                            offset: 0,
                            bytes_per_row: Some(4 * f.width),
                            rows_per_image: Some(f.height),
                        },
                        wgpu::Extent3d {
                            width: f.width,
                            height: f.height,
                            depth_or_array_layers: 1,
                        },
                    );
                    res.last_seq = f.seq;
                }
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
