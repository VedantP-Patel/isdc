// WGPU Shader Pass: Simultaneous Dual-Camera + WGSL FSR-EASU + RCAS + 4x Loupe + Tactical SDF HUD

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
    show_loupe: f32,
    alert_level: f32,     // 0 = safe, 1 = amber, 2 = red critical
    has_cam1: f32,
    has_cam2: f32,
    layout_mode: f32,     // 0 = PiP, 1 = Split 50/50, 2 = Single
    upscaler_mode: f32,   // 0 = Linear, 1 = RCAS, 2 = FSR-EASU + RCAS
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> u: HudUniforms;
@group(0) @binding(1) var cam1_tex: texture_2d<f32>;
@group(0) @binding(2) var cam2_tex: texture_2d<f32>;
@group(0) @binding(3) var cam_samp: sampler;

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

fn mars_fallback(uv: vec2<f32>, t: f32) -> vec3<f32> {
    let p = (uv - 0.5) * vec2<f32>(3.2, 1.8) + vec2<f32>(t * 0.03, t * 0.015);
    let n1 = sin(p.x * 12.0 + cos(p.y * 9.0)) * 0.5 + 0.5;
    let n2 = cos(p.x * 31.0 - p.y * 27.0) * 0.5 + 0.5;
    return vec3<f32>(0.14, 0.09, 0.08) + vec3<f32>(0.08, 0.04, 0.03) * (n1 * 0.7 + n2 * 0.3);
}

fn cover_uv(uv: vec2<f32>, box_aspect: f32, tex_dims: vec2<u32>) -> vec2<f32> {
    let tex_aspect = f32(max(tex_dims.x, 1u)) / f32(max(tex_dims.y, 1u));
    var out_uv = uv;
    if (box_aspect > tex_aspect) {
        let scale = tex_aspect / box_aspect;
        out_uv.y = (uv.y - 0.5) * scale + 0.5;
    } else {
        let scale = box_aspect / tex_aspect;
        out_uv.x = (uv.x - 0.5) * scale + 0.5;
    }
    return clamp(out_uv, vec2<f32>(0.001), vec2<f32>(0.999));
}

fn fsr_easu_rcas(tex: texture_2d<f32>, tuv: vec2<f32>, dims: vec2<u32>, sharp: f32) -> vec3<f32> {
    let c = textureSampleLevel(tex, cam_samp, tuv, 0.0).rgb;
    if (u.upscaler_mode < 0.5) {
        return c;
    }
    let texel = 1.0 / vec2<f32>(max(dims, vec2<u32>(1u)));
    let n = textureSampleLevel(tex, cam_samp, tuv + vec2<f32>(0.0, -texel.y), 0.0).rgb;
    let s = textureSampleLevel(tex, cam_samp, tuv + vec2<f32>(0.0, texel.y), 0.0).rgb;
    let e = textureSampleLevel(tex, cam_samp, tuv + vec2<f32>(texel.x, 0.0), 0.0).rgb;
    let w = textureSampleLevel(tex, cam_samp, tuv + vec2<f32>(-texel.x, 0.0), 0.0).rgb;

    var base = c;
    if (u.upscaler_mode > 1.5) {
        // Edge-Adaptive Spatial Upscaling (EASU-style directional Lanczos blend)
        let nw = textureSampleLevel(tex, cam_samp, tuv + vec2<f32>(-texel.x, -texel.y), 0.0).rgb;
        let ne = textureSampleLevel(tex, cam_samp, tuv + vec2<f32>(texel.x, -texel.y), 0.0).rgb;
        let sw = textureSampleLevel(tex, cam_samp, tuv + vec2<f32>(-texel.x, texel.y), 0.0).rgb;
        let se = textureSampleLevel(tex, cam_samp, tuv + vec2<f32>(texel.x, texel.y), 0.0).rgb;
        let grad_x = abs(dot(e - w, vec3<f32>(0.299, 0.587, 0.114)));
        let grad_y = abs(dot(s - n, vec3<f32>(0.299, 0.587, 0.114)));
        let dir_blend = select(0.5 * (n + s), 0.5 * (e + w), grad_y > grad_x);
        let diag = 0.25 * (nw + ne + sw + se);
        base = mix(c, mix(dir_blend, diag, 0.25), 0.28);
    }

    // RCAS (Robust Contrast Adaptive Sharpening) with anti-ringing clamp
    let mn = min(c, min(min(n, s), min(e, w)));
    let mx = max(c, max(max(n, s), max(e, w)));
    let high_pass = base * 4.0 - (n + s + e + w);
    return clamp(base + high_pass * (sharp * 0.28), mn, mx);
}

fn sample_cam1(uv: vec2<f32>, box_aspect: f32, sharp: f32) -> vec3<f32> {
    if (u.has_cam1 < 0.5) {
        return mars_fallback(uv, u.time_sec);
    }
    let dims = textureDimensions(cam1_tex);
    let tuv = cover_uv(uv, box_aspect, dims);
    return fsr_easu_rcas(cam1_tex, tuv, dims, sharp);
}

fn sample_cam2(uv: vec2<f32>, box_aspect: f32, sharp: f32) -> vec3<f32> {
    if (u.has_cam2 < 0.5) {
        return vec3<f32>(0.06, 0.08, 0.11);
    }
    let dims = textureDimensions(cam2_tex);
    let tuv = cover_uv(uv, box_aspect, dims);
    return fsr_easu_rcas(cam2_tex, tuv, dims, sharp);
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
    var col = vec3<f32>(0.04, 0.06, 0.08);

    if (u.layout_mode > 0.5 && u.layout_mode < 1.5) {
        if (uv.x < 0.499) {
            col = sample_cam1(vec2<f32>(uv.x * 2.0, uv.y), aspect * 0.5, u.rcas_sharpness);
        } else if (uv.x > 0.501) {
            col = sample_cam2(vec2<f32>((uv.x - 0.5) * 2.0, uv.y), aspect * 0.5, u.rcas_sharpness);
        } else {
            col = vec3<f32>(0.22, 0.74, 0.97);
        }
    } else {
        col = sample_cam1(uv, aspect, u.rcas_sharpness);
        if (u.layout_mode < 0.5 && u.has_cam2 > 0.5) {
            let pip_min = vec2<f32>(0.018, 0.69);
            let pip_max = vec2<f32>(0.278, 0.97);
            if (all(uv >= pip_min) && all(uv <= pip_max)) {
                let local_uv = (uv - pip_min) / (pip_max - pip_min);
                let pip_aspect = aspect * ((pip_max.x - pip_min.x) / (pip_max.y - pip_min.y));
                col = sample_cam2(local_uv, pip_aspect, u.rcas_sharpness);
                let border = min(min(uv.x - pip_min.x, pip_max.x - uv.x), min(uv.y - pip_min.y, pip_max.y - uv.y));
                if (border < 0.0022) {
                    col = vec3<f32>(0.22, 0.74, 0.97);
                }
            }
        }
    }

    // 4x Auto-Zoom Target Loupe (Top-Right)
    if (u.show_loupe > 0.5 && u.has_cam1 > 0.5) {
        let l_min = vec2<f32>(0.76, 0.08);
        let l_max = vec2<f32>(0.98, 0.36);
        if (all(uv >= l_min) && all(uv <= l_max)) {
            let local_uv = (uv - l_min) / (l_max - l_min);
            let roi_uv = mix(u.loupe_roi.xy, u.loupe_roi.zw, local_uv);
            col = sample_cam1(roi_uv, aspect, u.rcas_sharpness * 1.4);
            let border = min(min(uv.x - l_min.x, l_max.x - uv.x), min(uv.y - l_min.y, l_max.y - uv.y));
            if (border < 0.0022) {
                col = vec3<f32>(0.13, 0.83, 0.93);
            }
        }
    }

    // Tactical SDF Artificial Horizon + Center Boresight + Pitch Ticks
    let p = vec2<f32>((uv.x - 0.5) * aspect, uv.y - 0.5);
    let c_r = cos(u.roll_rad);
    let s_r = sin(u.roll_rad);
    let rp = vec2<f32>(p.x * c_r - p.y * s_r, p.x * s_r + p.y * c_r) + vec2<f32>(0.0, u.pitch_rad * 0.35);

    let d_h = min(
        sd_segment(rp, vec2<f32>(-0.22, 0.0), vec2<f32>(-0.06, 0.0)),
        sd_segment(rp, vec2<f32>(0.06, 0.0), vec2<f32>(0.22, 0.0))
    );
    let d_p1 = min(
        sd_segment(rp, vec2<f32>(-0.10, 0.08), vec2<f32>(-0.04, 0.08)),
        sd_segment(rp, vec2<f32>(0.04, 0.08), vec2<f32>(0.10, 0.08))
    );
    let d_p2 = min(
        sd_segment(rp, vec2<f32>(-0.10, -0.08), vec2<f32>(-0.04, -0.08)),
        sd_segment(rp, vec2<f32>(0.04, -0.08), vec2<f32>(0.10, -0.08))
    );
    let hud_a = 1.0 - smoothstep(0.0012, 0.0028, min(d_h, min(d_p1, d_p2)));
    col = mix(col, vec3<f32>(0.06, 0.82, 0.55), hud_a * 0.88);

    // Fixed Center Boresight Chevron
    let d_bore = min(
        sd_segment(p, vec2<f32>(-0.025, 0.015), vec2<f32>(0.0, 0.0)),
        sd_segment(p, vec2<f32>(0.0, 0.0), vec2<f32>(0.025, 0.015))
    );
    col = mix(col, vec3<f32>(0.95, 0.97, 1.0), (1.0 - smoothstep(0.0012, 0.0028, d_bore)) * 0.92);

    // Wind-Compensated 30 cm Drop Reticle + Crosshair Ticks
    let dc = vec2<f32>(u.reticle_dx_norm * aspect, u.reticle_dy_norm);
    let d_ring = abs(length(p - dc) - 0.042);
    let d_rtick = min(
        sd_segment(p - dc, vec2<f32>(-0.056, 0.0), vec2<f32>(-0.032, 0.0)),
        sd_segment(p - dc, vec2<f32>(0.032, 0.0), vec2<f32>(0.056, 0.0))
    );
    col = mix(col, vec3<f32>(0.96, 0.62, 0.04), (1.0 - smoothstep(0.0012, 0.0028, min(d_ring, d_rtick))) * 0.92);

    // Progressive Edge-Only Warning Pulse
    if (u.alert_level > 0.5) {
        let edge_dist = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
        let edge_mask = 1.0 - smoothstep(0.0, 0.04, edge_dist);
        let pulse = 0.5 + 0.5 * sin(u.time_sec * 12.56);
        let alert_col = select(vec3<f32>(0.96, 0.62, 0.04), vec3<f32>(0.94, 0.27, 0.27), u.alert_level > 1.5);
        col = mix(col, alert_col, edge_mask * (0.25 + 0.45 * pulse));
    }

    return vec4<f32>(col, 1.0);
}
