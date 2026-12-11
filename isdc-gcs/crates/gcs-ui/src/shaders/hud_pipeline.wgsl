// WGPU Shader Pass: 6 Dual-Cam Layouts + 12-Tap Sub-Texel EASU + Luma-Adaptive RCAS + Early-Out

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
    pip_rect: vec4<f32>,  // [x0, y0, x1, y1]
    show_loupe: f32,
    alert_level: f32,
    has_cam1: f32,
    has_cam2: f32,
    layout_mode: f32,     // 0=PiP, 1=SplitH, 2=SplitV, 3=Focus70/30, 4=Cam1Only, 5=Cam2Only
    upscaler_mode: f32,   // 0=Linear, 1=RCAS, 2=12-Tap EASU+RCAS
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
    _pad4: f32,
    _pad5: f32,
    _pad6: f32,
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
        out_uv.y = (uv.y - 0.5) * (tex_aspect / box_aspect) + 0.5;
    } else {
        out_uv.x = (uv.x - 0.5) * (box_aspect / tex_aspect) + 0.5;
    }
    return clamp(out_uv, vec2<f32>(0.001), vec2<f32>(0.999));
}

fn catmull_weight(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1.0) {
        return 1.5 * ax * ax * ax - 2.5 * ax * ax + 1.0;
    } else if (ax < 2.0) {
        return -0.5 * ax * ax * ax + 2.5 * ax * ax - 4.0 * ax + 2.0;
    }
    return 0.0;
}

fn fsr_easu_rcas(tex: texture_2d<f32>, tuv: vec2<f32>, dims: vec2<u32>, sharp: f32) -> vec3<f32> {
    if (u.upscaler_mode < 0.5 || sharp <= 0.01) {
        return textureSampleLevel(tex, cam_samp, tuv, 0.0).rgb;
    }
    let fdims = vec2<f32>(max(dims, vec2<u32>(1u)));
    let texel = 1.0 / fdims;

    // 4-neighbor taps for RCAS & gradient
    let c = textureSampleLevel(tex, cam_samp, tuv, 0.0).rgb;
    let n = textureSampleLevel(tex, cam_samp, tuv + vec2<f32>(0.0, -texel.y), 0.0).rgb;
    let s = textureSampleLevel(tex, cam_samp, tuv + vec2<f32>(0.0, texel.y), 0.0).rgb;
    let e = textureSampleLevel(tex, cam_samp, tuv + vec2<f32>(texel.x, 0.0), 0.0).rgb;
    let w = textureSampleLevel(tex, cam_samp, tuv + vec2<f32>(-texel.x, 0.0), 0.0).rgb;

    var base = c;
    if (u.upscaler_mode > 1.5) {
        // Sub-texel Catmull-Rom 12-tap directional EASU reconstruction
        let tc = tuv * fdims - 0.5;
        let base_tc = floor(tc);
        let f = tc - base_tc;
        let center_uv = (base_tc + 0.5) * texel;

        let p00 = textureSampleLevel(tex, cam_samp, center_uv, 0.0).rgb;
        let p10 = textureSampleLevel(tex, cam_samp, center_uv + vec2<f32>(texel.x, 0.0), 0.0).rgb;
        let p01 = textureSampleLevel(tex, cam_samp, center_uv + vec2<f32>(0.0, texel.y), 0.0).rgb;
        let p11 = textureSampleLevel(tex, cam_samp, center_uv + vec2<f32>(texel.x, texel.y), 0.0).rgb;

        let pm10 = textureSampleLevel(tex, cam_samp, center_uv + vec2<f32>(-texel.x, 0.0), 0.0).rgb;
        let p20 = textureSampleLevel(tex, cam_samp, center_uv + vec2<f32>(2.0 * texel.x, 0.0), 0.0).rgb;
        let p0m1 = textureSampleLevel(tex, cam_samp, center_uv + vec2<f32>(0.0, -texel.y), 0.0).rgb;
        let p02 = textureSampleLevel(tex, cam_samp, center_uv + vec2<f32>(0.0, 2.0 * texel.y), 0.0).rgb;

        let wx0 = catmull_weight(f.x + 1.0);
        let wx1 = catmull_weight(f.x);
        let wx2 = catmull_weight(f.x - 1.0);
        let wx3 = catmull_weight(f.x - 2.0);
        let wy0 = catmull_weight(f.y + 1.0);
        let wy1 = catmull_weight(f.y);
        let wy2 = catmull_weight(f.y - 1.0);
        let wy3 = catmull_weight(f.y - 2.0);

        let row_x = (pm10 * wx0 + p00 * wx1 + p10 * wx2 + p20 * wx3) / max(wx0 + wx1 + wx2 + wx3, 0.001);
        let col_y = (p0m1 * wy0 + p00 * wy1 + p01 * wy2 + p02 * wy3) / max(wy0 + wy1 + wy2 + wy3, 0.001);
        let diag = mix(mix(p00, p10, f.x), mix(p01, p11, f.x), f.y);
        base = clamp(mix(diag, 0.5 * (row_x + col_y), 0.65), min(min(p00, p10), min(p01, p11)), max(max(p00, p10), max(p01, p11)));
    }

    // Luma-adaptive RCAS: sharpens soft detail while protecting already-crisp edges
    let luma_w = vec3<f32>(0.299, 0.587, 0.114);
    let local_contrast = abs(dot(n - s, luma_w)) + abs(dot(e - w, luma_w));
    let adaptive = sharp * mix(0.95, 0.45, clamp(local_contrast * 1.5, 0.0, 1.0));
    let mn = min(c, min(min(n, s), min(e, w))) * 0.88;
    let mx = max(c, max(max(n, s), max(e, w))) * 1.12;
    let high_pass = base * 4.0 - (n + s + e + w);
    return clamp(base + high_pass * adaptive, mn, mx);
}

fn sample_cam1(uv: vec2<f32>, box_aspect: f32, sharp: f32) -> vec3<f32> {
    if (u.has_cam1 < 0.5) {
        return mars_fallback(uv, u.time_sec);
    }
    let dims = textureDimensions(cam1_tex);
    return fsr_easu_rcas(cam1_tex, cover_uv(uv, box_aspect, dims), dims, sharp);
}

fn sample_cam2(uv: vec2<f32>, box_aspect: f32, sharp: f32, fast_pip: bool) -> vec3<f32> {
    if (u.has_cam2 < 0.5) {
        return vec3<f32>(0.06, 0.08, 0.11);
    }
    let dims = textureDimensions(cam2_tex);
    let tuv = cover_uv(uv, box_aspect, dims);
    if (fast_pip) {
        return textureSampleLevel(cam2_tex, cam_samp, tuv, 0.0).rgb;
    }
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
    let m = i32(u.layout_mode + 0.5);
    var col = vec3<f32>(0.04, 0.06, 0.08);
    var in_overlay = false;

    // Early-out 1: 4x Auto-Zoom Target Loupe (exact camera-space ROI without double cover_uv)
    if (u.show_loupe > 0.5 && u.has_cam1 > 0.5 && m != 3 && m != 5) {
        let l_min = vec2<f32>(0.76, 0.08);
        let l_max = vec2<f32>(0.98, 0.36);
        if (all(uv >= l_min) && all(uv <= l_max)) {
            in_overlay = true;
            let border = min(min(uv.x - l_min.x, l_max.x - uv.x), min(uv.y - l_min.y, l_max.y - uv.y));
            if (border < 0.0022) {
                col = vec3<f32>(0.13, 0.83, 0.93);
            } else {
                let local_uv = (uv - l_min) / (l_max - l_min);
                let roi_uv = clamp(mix(u.loupe_roi.xy, u.loupe_roi.zw, local_uv), vec2<f32>(0.001), vec2<f32>(0.999));
                let dims = textureDimensions(cam1_tex);
                col = fsr_easu_rcas(cam1_tex, roi_uv, dims, u.rcas_sharpness * 1.25);
            }
        }
    }

    // Early-out 2: Google Meet-style Draggable PiP (fast 1-tap bilinear)
    if (!in_overlay && m == 0 && u.has_cam2 > 0.5) {
        let pip_min = u.pip_rect.xy;
        let pip_max = u.pip_rect.zw;
        if (all(uv >= pip_min) && all(uv <= pip_max)) {
            in_overlay = true;
            let border = min(min(uv.x - pip_min.x, pip_max.x - uv.x), min(uv.y - pip_min.y, pip_max.y - uv.y));
            if (border < 0.0022) {
                col = vec3<f32>(0.22, 0.74, 0.97);
            } else {
                let local_uv = (uv - pip_min) / max(pip_max - pip_min, vec2<f32>(0.01));
                let pip_aspect = aspect * ((pip_max.x - pip_min.x) / max(pip_max.y - pip_min.y, 0.01));
                col = sample_cam2(local_uv, pip_aspect, u.rcas_sharpness, true);
            }
        }
    }

    // Main background pass (only runs when not occluded by PiP or Loupe!)
    if (!in_overlay) {
        if (m == 1) {
            if (uv.x < 0.499) {
                col = sample_cam1(vec2<f32>(uv.x * 2.0, uv.y), aspect * 0.5, u.rcas_sharpness);
            } else if (uv.x > 0.501) {
                col = sample_cam2(vec2<f32>((uv.x - 0.5) * 2.0, uv.y), aspect * 0.5, u.rcas_sharpness, false);
            } else {
                col = vec3<f32>(0.22, 0.74, 0.97);
            }
        } else if (m == 2) {
            if (uv.y < 0.498) {
                col = sample_cam1(vec2<f32>(uv.x, uv.y * 2.0), aspect * 2.0, u.rcas_sharpness);
            } else if (uv.y > 0.502) {
                col = sample_cam2(vec2<f32>(uv.x, (uv.y - 0.5) * 2.0), aspect * 2.0, u.rcas_sharpness, false);
            } else {
                col = vec3<f32>(0.22, 0.74, 0.97);
            }
        } else if (m == 3) {
            if (uv.x < 0.699) {
                col = sample_cam1(vec2<f32>(uv.x / 0.7, uv.y), aspect * 0.7, u.rcas_sharpness);
            } else if (uv.x > 0.701) {
                col = sample_cam2(vec2<f32>((uv.x - 0.7) / 0.3, uv.y), aspect * 0.3, u.rcas_sharpness, false);
            } else {
                col = vec3<f32>(0.22, 0.74, 0.97);
            }
        } else if (m == 5) {
            col = sample_cam2(uv, aspect, u.rcas_sharpness, false);
        } else {
            col = sample_cam1(uv, aspect, u.rcas_sharpness);
        }

        // Tactical SDF Artificial Horizon + Center Boresight + Drop Reticle
        let p = vec2<f32>((uv.x - 0.5) * aspect, uv.y - 0.5);
        if (abs(p.x) < 0.34 && abs(p.y) < 0.34) {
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

            let d_bore = min(
                sd_segment(p, vec2<f32>(-0.025, 0.015), vec2<f32>(0.0, 0.0)),
                sd_segment(p, vec2<f32>(0.0, 0.0), vec2<f32>(0.025, 0.015))
            );
            col = mix(col, vec3<f32>(0.95, 0.97, 1.0), (1.0 - smoothstep(0.0012, 0.0028, d_bore)) * 0.92);

            let dc = vec2<f32>(u.reticle_dx_norm * aspect, u.reticle_dy_norm);
            let d_ring = abs(length(p - dc) - 0.042);
            let d_rtick = min(
                sd_segment(p - dc, vec2<f32>(-0.056, 0.0), vec2<f32>(-0.032, 0.0)),
                sd_segment(p - dc, vec2<f32>(0.032, 0.0), vec2<f32>(0.056, 0.0))
            );
            col = mix(col, vec3<f32>(0.96, 0.62, 0.04), (1.0 - smoothstep(0.0012, 0.0028, min(d_ring, d_rtick))) * 0.92);
        }
    }

    if (u.alert_level > 0.5) {
        let edge_dist = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
        let edge_mask = 1.0 - smoothstep(0.0, 0.04, edge_dist);
        let pulse = 0.5 + 0.5 * sin(u.time_sec * 12.56);
        let alert_col = select(vec3<f32>(0.96, 0.62, 0.04), vec3<f32>(0.94, 0.27, 0.27), u.alert_level > 1.5);
        col = mix(col, alert_col, edge_mask * (0.25 + 0.45 * pulse));
    }

    return vec4<f32>(col, 1.0);
}
