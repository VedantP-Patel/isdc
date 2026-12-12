//! Mission Planner-Grade 3D Calibration Visualizers (6-Axis Accel, 3D Compass Sphere, Quad-X Motor Spin)

use crate::anim::SpringF32;
use crate::theme;
use eframe::egui;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalSubTab {
    Accel6Axis,
    Compass3D,
    RadioAndEsc,
}

impl CalSubTab {
    pub fn label(self) -> &'static str {
        match self {
            Self::Accel6Axis => "6-Axis Accel (3D)",
            Self::Compass3D => "3D Compass Sphere",
            Self::RadioAndEsc => "Radio & ESC Motors",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AccelPose {
    pub name: &'static str,
    pub roll_deg: f32,
    pub pitch_deg: f32,
}

pub const ACCEL_POSES: [AccelPose; 6] = [
    AccelPose { name: "1. LEVEL", roll_deg: 0.0, pitch_deg: 0.0 },
    AccelPose { name: "2. LEFT SIDE", roll_deg: -90.0, pitch_deg: 0.0 },
    AccelPose { name: "3. RIGHT SIDE", roll_deg: 90.0, pitch_deg: 0.0 },
    AccelPose { name: "4. NOSE DOWN", roll_deg: 0.0, pitch_deg: -90.0 },
    AccelPose { name: "5. NOSE UP", roll_deg: 0.0, pitch_deg: 90.0 },
    AccelPose { name: "6. ON BACK", roll_deg: 180.0, pitch_deg: 0.0 },
];

pub struct Calibration3DState {
    pub active_subtab: CalSubTab,
    pub live_imu_mode: bool,
    pub accel_step: usize,
    pub accel_captured: [bool; 6],
    pub roll_spring: SpringF32,
    pub pitch_spring: SpringF32,
    pub yaw_spring: SpringF32,
    pub compass_running: bool,
    pub compass_progress: f32,
    pub compass_orbit_yaw: f32,
    pub compass_orbit_pitch: f32,
    pub motor_test_pct: [f32; 4],
    pub motor_spin_phase: f32,
}

impl Default for Calibration3DState {
    fn default() -> Self {
        Self {
            active_subtab: CalSubTab::Accel6Axis,
            live_imu_mode: false,
            accel_step: 0,
            accel_captured: [false; 6],
            roll_spring: SpringF32::new(0.0),
            pitch_spring: SpringF32::new(0.0),
            yaw_spring: SpringF32::new(0.35),
            compass_running: false,
            compass_progress: 0.0,
            compass_orbit_yaw: 0.4,
            compass_orbit_pitch: 0.35,
            motor_test_pct: [0.0; 4],
            motor_spin_phase: 0.0,
        }
    }
}

#[inline]
fn project_3d(pt: [f32; 3], roll: f32, pitch: f32, yaw: f32, center: egui::Pos2, scale: f32) -> (egui::Pos2, f32) {
    let (sr, cr) = roll.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sy, cy) = yaw.sin_cos();

    // Rotate X (roll)
    let y1 = pt[1] * cr - pt[2] * sr;
    let z1 = pt[1] * sr + pt[2] * cr;
    let x1 = pt[0];

    // Rotate Y (pitch)
    let x2 = x1 * cp + z1 * sp;
    let z2 = -x1 * sp + z1 * cp;
    let y2 = y1;

    // Rotate Z (yaw)
    let x3 = x2 * cy - y2 * sy;
    let y3 = x2 * sy + y2 * cy;
    let z3 = z2;

    let persp = 3.6 / (3.6 - z3 * 0.65).max(0.6);
    (egui::pos2(center.x + x3 * scale * persp, center.y - y3 * scale * persp), z3)
}

/// Draws a 3D Quadcopter wireframe + RGB body axes + spinning rotors smoothly animated in 3D space.
pub fn draw_3d_quadcopter(
    p: &egui::Painter,
    rect: egui::Rect,
    roll: f32,
    pitch: f32,
    yaw: f32,
    spin_phase: f32,
) {
    p.rect_filled(rect, 10.0, theme::BG_CANVAS);
    p.rect_stroke(rect, 10.0, egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE));

    let c = rect.center();
    let scale = rect.width().min(rect.height()) * 0.34;

    // Reference 3D horizon grid
    for i in -3..=3 {
        let g = i as f32 * 0.45;
        let (a0, _) = project_3d([-1.35, g, -0.7], 0.35, 0.0, 0.3, c, scale);
        let (a1, _) = project_3d([1.35, g, -0.7], 0.35, 0.0, 0.3, c, scale);
        p.line_segment([a0, a1], egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(56, 189, 248, 22)));
        let (b0, _) = project_3d([g, -1.35, -0.7], 0.35, 0.0, 0.3, c, scale);
        let (b1, _) = project_3d([g, 1.35, -0.7], 0.35, 0.0, 0.3, c, scale);
        p.line_segment([b0, b1], egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(56, 189, 248, 22)));
    }

    // 3D Body Axes (X=Red Forward, Y=Green Right, Z=Blue Up)
    let (orig, _) = project_3d([0.0, 0.0, 0.0], roll, pitch, yaw, c, scale);
    for (axis, col, lbl) in [
        ([0.95, 0.0, 0.0], theme::SEMANTIC_CRIT, "X"),
        ([0.0, 0.95, 0.0], theme::SEMANTIC_SAFE, "Y"),
        ([0.0, 0.0, 0.95], theme::SEMANTIC_MESH, "Z"),
    ] {
        let (tip, _) = project_3d(axis, roll, pitch, yaw, c, scale);
        p.line_segment([orig, tip], egui::Stroke::new(2.0_f32, col));
        p.text(tip, egui::Align2::CENTER_CENTER, lbl, egui::FontId::monospace(10.0), col);
    }

    // Quad-X Frame Arms & Rotors
    let arms = [
        ([0.75, 0.75, 0.05], "M1", theme::ACCENT_LIME),
        ([-0.75, -0.75, 0.05], "M2", theme::SEMANTIC_MESH),
        ([-0.75, 0.75, 0.05], "M3", theme::ACCENT_LIME),
        ([0.75, -0.75, 0.05], "M4", theme::SEMANTIC_MESH),
    ];
    for (arm, m_lbl, col) in arms {
        let (end_p, _) = project_3d(arm, roll, pitch, yaw, c, scale);
        p.line_segment([orig, end_p], egui::Stroke::new(3.5_f32, theme::TEXT_PRIMARY));
        // Rotor disc ring in 3D
        let mut ring = Vec::with_capacity(21);
        for k in 0..=20 {
            let a = (k as f32 / 20.0) * std::f32::consts::TAU;
            let (rp, _) = project_3d(
                [arm[0] + a.cos() * 0.34, arm[1] + a.sin() * 0.34, arm[2] + 0.06],
                roll,
                pitch,
                yaw,
                c,
                scale,
            );
            ring.push(rp);
        }
        p.add(egui::Shape::line(ring, egui::Stroke::new(1.5_f32, col)));
        // Spinning blade
        let (b0, _) = project_3d(
            [arm[0] + spin_phase.cos() * 0.30, arm[1] + spin_phase.sin() * 0.30, arm[2] + 0.06],
            roll,
            pitch,
            yaw,
            c,
            scale,
        );
        let (b1, _) = project_3d(
            [arm[0] - spin_phase.cos() * 0.30, arm[1] - spin_phase.sin() * 0.30, arm[2] + 0.06],
            roll,
            pitch,
            yaw,
            c,
            scale,
        );
        p.line_segment([b0, b1], egui::Stroke::new(2.0_f32, col));
        p.text(end_p + egui::vec2(0.0, -14.0), egui::Align2::CENTER_CENTER, m_lbl, egui::FontId::monospace(9.5), col);
    }

    // Center fuselage & nose arrow
    let (nose, _) = project_3d([0.45, 0.0, 0.08], roll, pitch, yaw, c, scale);
    let (left, _) = project_3d([-0.28, -0.18, 0.04], roll, pitch, yaw, c, scale);
    let (right, _) = project_3d([-0.28, 0.18, 0.04], roll, pitch, yaw, c, scale);
    p.add(egui::Shape::convex_polygon(
        vec![nose, right, left],
        theme::ACCENT_LIME,
        egui::Stroke::new(1.5_f32, theme::BG_DOCK),
    ));
}

/// Draws Mission Planner-style 3D Magnetometer Calibration Sphere with animated sample coverage.
pub fn draw_3d_compass_sphere(
    p: &egui::Painter,
    rect: egui::Rect,
    orbit_yaw: f32,
    orbit_pitch: f32,
    progress: f32,
) {
    p.rect_filled(rect, 10.0, theme::BG_CANVAS);
    p.rect_stroke(rect, 10.0, egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE));

    let c = rect.center();
    let scale = rect.width().min(rect.height()) * 0.38;

    // Latitude / Longitude wireframe rings
    for lat_deg in [-45.0f32, 0.0, 45.0] {
        let lat = lat_deg.to_radians();
        let mut pts = Vec::with_capacity(33);
        for i in 0..=32 {
            let lon = (i as f32 / 32.0) * std::f32::consts::TAU;
            let (pt, _) = project_3d(
                [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()],
                orbit_pitch,
                0.0,
                orbit_yaw,
                c,
                scale,
            );
            pts.push(pt);
        }
        p.add(egui::Shape::line(pts, egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(132, 140, 154, 45))));
    }

    // 96 Fibonacci-sphere magnetometer samples (lit up progressively as compass_progress increases)
    let total_pts = 96usize;
    let lit_pts = ((total_pts as f32) * progress.clamp(0.0, 1.0)).round() as usize;
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());

    let mut depth_sorted = Vec::with_capacity(total_pts);
    for i in 0..total_pts {
        let y = 1.0 - (i as f32 / (total_pts - 1) as f32) * 2.0;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * i as f32;
        let (pos, z) = project_3d([theta.cos() * r, y, theta.sin() * r], orbit_pitch, 0.0, orbit_yaw, c, scale);
        depth_sorted.push((z, pos, i < lit_pts));
    }
    depth_sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

    for (z, pos, lit) in depth_sorted {
        let alpha = ((z + 1.2) / 2.2).clamp(0.25, 1.0);
        let col = if lit {
            egui::Color32::from_rgba_unmultiplied(217, 249, 77, (alpha * 255.0) as u8)
        } else {
            egui::Color32::from_rgba_unmultiplied(56, 189, 248, (alpha * 95.0) as u8)
        };
        p.circle_filled(pos, if lit { 3.4 } else { 2.0 }, col);
    }
}
