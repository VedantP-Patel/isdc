// WGPU Shader Pass: Live Camera / Mars Terrain + RCAS Sharpening + 4x Target Loupe + SDF Vector HUD

struct HudUniforms {
    time_sec: f32,
    width: f32,
    height: f32,
    roll_rad: f32,
    pitch_rad: f32,
    reticle_dx_norm: f32,
    reticle_dy_norm: f32,
    rcas_sharpness: f32,
    loupe_roi: vec4<f32>, // [x0, y0, x1, y1]
    target_box: vec4<f32>,
    show_loupe: f32,
    alert_level: f32, // 0 = safe, 1 = amber, 2 = red critical
    has_live_video: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> u: HudUniforms;
@group(0) @binding(1) var cam_tex: texture_2d<f32>;
@group(0) @binding(2) var cam_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var out: VsOut;
    let x = f32(i32(idx) & 1);
    let y = f32(i32(idx >> 1) & 1);
    out.pos = vec4<f32>(x * 4.0 - 1.0, 1.0 - y * 4.0, 0.0, 1.0);
    out.uv = vec2<f32>(x * 2.0, y * 2.0);
    return out;
}

fn terrain_sample(uv: vec2<f32>, t: f32) -> vec3<f32> {
    if (u.has_live_video > 0.5) {
        return textureSampleLevel(cam_tex, cam_samp, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    }
    let p = (uv - 0.5) * vec2<f32>(3.2, 1.8) + vec2<f32>(t * 0.03, t * 0.015);
    let n1 = sin(p.x * 12.0 + cos(p.y * 9.0)) * 0.5 + 0.5;
    let n2 = cos(p.x * 31.0 - p.y * 27.0) * 0.5 + 0.5;
    let base = vec3<f32>(0.22, 0.11, 0.08) + vec3<f32>(0.10, 0.05, 0.03) * (n1 * 0.7 + n2 * 0.3);
    let d_pad = length(uv - vec2<f32>(0.50 + sin(t * 0.45) * 0.08, 0.50));
    let pad = smoothstep(0.055, 0.048, d_pad);
    return mix(base, vec3<f32>(0.88, 0.44, 0.14), pad * 0.85);
}

fn rcas_sharpen(uv: vec2<f32>, t: f32, sharp: f32) -> vec3<f32> {
    let texel = vec2<f32>(1.0 / max(u.width, 1.0), 1.0 / max(u.height, 1.0));
    let c = terrain_sample(uv, t);
    let n = terrain_sample(uv + vec2<f32>(0.0, -texel.y), t);
    let s = terrain_sample(uv + vec2<f32>(0.0, texel.y), t);
    let e = terrain_sample(uv + vec2<f32>(texel.x, 0.0), t);
    let w = terrain_sample(uv + vec2<f32>(-texel.x, 0.0), t);
    let high_pass = c * 4.0 - (n + s + e + w);
    return clamp(c + high_pass * (sharp * 0.35), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let uv = clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let aspect = u.width / max(u.height, 1.0);
    var col = rcas_sharpen(uv, u.time_sec, u.rcas_sharpness);

    // 4x Auto-Zoom Target Loupe (top-right PiP inset)
    if (u.show_loupe > 0.5) {
        let pip_min = vec2<f32>(0.74, 0.12);
        let pip_max = vec2<f32>(0.97, 0.42);
        if (all(uv >= pip_min) && all(uv <= pip_max)) {
            let local_uv = (uv - pip_min) / (pip_max - pip_min);
            let roi_uv = mix(u.loupe_roi.xy, u.loupe_roi.zw, local_uv);
            col = rcas_sharpen(roi_uv, u.time_sec, u.rcas_sharpness * 1.35);
            let border = min(min(uv.x - pip_min.x, pip_max.x - uv.x), min(uv.y - pip_min.y, pip_max.y - uv.y));
            if (border < 0.003) {
                col = vec3<f32>(0.13, 0.83, 0.93);
            }
        }
    }

    // SDF Artificial Horizon & Drift-Compensated 30cm Drop Reticle
    let p = vec2<f32>((uv.x - 0.5) * aspect, uv.y - 0.5);
    let c_r = cos(u.roll_rad);
    let s_r = sin(u.roll_rad);
    let rp = vec2<f32>(p.x * c_r - p.y * s_r, p.x * s_r + p.y * c_r) + vec2<f32>(0.0, u.pitch_rad * 0.45);
    let d_horizon = min(
        sd_segment(rp, vec2<f32>(-0.24, 0.0), vec2<f32>(-0.07, 0.0)),
        sd_segment(rp, vec2<f32>(0.07, 0.0), vec2<f32>(0.24, 0.0))
    );
    let horizon_alpha = 1.0 - smoothstep(0.0015, 0.0035, d_horizon);
    col = mix(col, vec3<f32>(0.06, 0.73, 0.51), horizon_alpha * 0.9);

    // 30 cm Drop Reticle (amber ring)
    let drop_center = vec2<f32>(u.reticle_dx_norm * aspect, u.reticle_dy_norm);
    let d_ring = abs(length(p - drop_center) - 0.048);
    let ring_alpha = 1.0 - smoothstep(0.0015, 0.0035, d_ring);
    col = mix(col, vec3<f32>(0.96, 0.62, 0.04), ring_alpha * 0.95);

    // Edge-only progressive warning glow (never obscures FPV center)
    if (u.alert_level > 0.5) {
        let edge_dist = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
        let edge_mask = 1.0 - smoothstep(0.0, 0.045, edge_dist);
        let pulse = 0.5 + 0.5 * sin(u.time_sec * 12.56);
        let alert_col = select(vec3<f32>(0.96, 0.62, 0.04), vec3<f32>(0.94, 0.27, 0.27), u.alert_level > 1.5);
        col = mix(col, alert_col, edge_mask * (0.25 + 0.45 * pulse));
    }

    return vec4<f32>(col, 1.0);
}
