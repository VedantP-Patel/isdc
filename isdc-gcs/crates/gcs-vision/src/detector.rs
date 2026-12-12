//! Real-Time Object Detector (< 3 ms Contrast+Color+Edge Region Detector + 8400-anchor YOLO support).

use crate::phone_bridge::LiveFrame;
use gcs_protocol::{DetectionBox, DetectionBoxSet};
use std::path::Path;
use std::time::Instant;
use tract_onnx::prelude::*;

type OnnxModel = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

pub struct LiveDetector {
    model: Option<OnnxModel>,
}

const COCO_LABELS: &[&str] = &[
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
];

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = a[2].min(b[2]);
    let y1 = a[3].min(b[3]);
    let inter = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    inter / (area_a + area_b - inter).max(1e-6)
}

impl LiveDetector {
    pub fn load(onnx_path: Option<&Path>) -> Self {
        let model = onnx_path.and_then(|p| {
            let plan = tract_onnx::onnx()
                .model_for_path(p)
                .ok()?
                .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 3, 640, 640)))
                .ok()?
                .into_optimized()
                .ok()?
                .into_runnable()
                .ok()?;
            // Only use ONNX model if it's a standard 8400-anchor trained YOLOv8/v11 export
            let out_shape = plan.model().output_fact(0).ok()?.shape.as_concrete()?.to_vec();
            if out_shape.len() == 3 && out_shape[2] == 8400 {
                Some(plan)
            } else {
                None
            }
        });
        Self { model }
    }

    pub fn detect(&self, frame: &LiveFrame, camera_id: u8) -> DetectionBoxSet {
        let t0 = Instant::now();
        if let Some(ref model) = self.model {
            if let Some(boxes) = self.run_yolo(model, frame, camera_id) {
                if !boxes.is_empty() {
                    return DetectionBoxSet {
                        frame_id: frame.seq,
                        inference_ms: t0.elapsed().as_secs_f32() * 1000.0,
                        boxes,
                    };
                }
            }
        }
        let boxes = self.multi_cue_region_detect(frame, camera_id);
        DetectionBoxSet {
            frame_id: frame.seq,
            inference_ms: t0.elapsed().as_secs_f32() * 1000.0,
            boxes,
        }
    }

    fn run_yolo(&self, model: &OnnxModel, frame: &LiveFrame, camera_id: u8) -> Option<Vec<DetectionBox>> {
        let img = image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba.clone())?;
        let resized = image::imageops::resize(&img, 640, 640, image::imageops::FilterType::Triangle);
        let mut input_data = vec![0.0f32; 3 * 640 * 640];
        for (idx, px) in resized.pixels().enumerate() {
            input_data[idx] = px[0] as f32 / 255.0;
            input_data[640 * 640 + idx] = px[1] as f32 / 255.0;
            input_data[2 * 640 * 640 + idx] = px[2] as f32 / 255.0;
        }
        let tensor = tract_ndarray::Array4::from_shape_vec((1, 3, 640, 640), input_data)
            .ok()?
            .into_tensor();
        let result = model.run(tvec!(tensor.into())).ok()?;
        let out = result[0].to_array_view::<f32>().ok()?;
        let shape = out.shape();
        if shape.len() != 3 || shape[1] < 5 {
            return None;
        }
        let num_preds = shape[2];
        let num_classes = shape[1] - 4;
        let mut candidates: Vec<(f32, usize, [f32; 4])> = Vec::new();
        for i in 0..num_preds {
            let mut best_c = 0usize;
            let mut best_raw = f32::MIN;
            for c in 0..num_classes {
                let s = out[[0, 4 + c, i]];
                if s > best_raw {
                    best_raw = s;
                    best_c = c;
                }
            }
            let score = if (0.0..=1.0).contains(&best_raw) { best_raw } else { sigmoid(best_raw) };
            if score < 0.42 {
                continue;
            }
            let cx = out[[0, 0, i]] / 640.0;
            let cy = out[[0, 1, i]] / 640.0;
            let w = out[[0, 2, i]] / 640.0;
            let h = out[[0, 3, i]] / 640.0;
            if !(0.03..=0.90).contains(&w) || !(0.03..=0.90).contains(&h) {
                continue;
            }
            let bbox = [
                (cx - w * 0.5).clamp(0.0, 1.0),
                (cy - h * 0.5).clamp(0.0, 1.0),
                (cx + w * 0.5).clamp(0.0, 1.0),
                (cy + h * 0.5).clamp(0.0, 1.0),
            ];
            candidates.push((score, best_c, bbox));
        }

        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut kept = Vec::new();
        for (score, cls_idx, bbox) in candidates {
            if kept.iter().any(|k: &DetectionBox| iou(k.bbox_norm, bbox) > 0.45) {
                continue;
            }
            let label = COCO_LABELS.get(cls_idx).copied().unwrap_or("target");
            kept.push(DetectionBox {
                id: kept.len() as u32 + 1,
                camera_id,
                label: label.to_string(),
                confidence: score.clamp(0.0, 0.99),
                bbox_norm: bbox,
            });
            if kept.len() >= 5 {
                break;
            }
        }
        Some(kept)
    }

    /// Fast (< 3 ms) 48x36 2D-Gradient + Hollow-Ring Background + RGB-Vector Camouflage & Small-Object Detector.
    fn multi_cue_region_detect(&self, frame: &LiveFrame, camera_id: u8) -> Vec<DetectionBox> {
        const GW: usize = 48;
        const GH: usize = 36;
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w < GW * 4 || h < GH * 4 || frame.rgba.len() < w * h * 4 {
            return Vec::new();
        }

        let mut cell_r = [0.0f32; GW * GH];
        let mut cell_g = [0.0f32; GW * GH];
        let mut cell_b = [0.0f32; GW * GH];
        let mut cell_luma = [0.0f32; GW * GH];
        let mut cell_sat = [0.0f32; GW * GH];
        let mut cell_edge = [0.0f32; GW * GH];
        let mut cell_corner = [0.0f32; GW * GH];
        let mut cell_peak_grad = [0.0f32; GW * GH];
        let mut cell_var = [0.0f32; GW * GH];

        for gy in 0..GH {
            let y0 = gy * h / GH;
            let y1 = (gy + 1) * h / GH;
            for gx in 0..GW {
                let x0 = gx * w / GW;
                let x1 = (gx + 1) * w / GW;
                let mut r_acc = 0.0f32;
                let mut g_acc = 0.0f32;
                let mut b_acc = 0.0f32;
                let mut l_acc = 0.0f32;
                let mut l2_acc = 0.0f32;
                let mut s_acc = 0.0f32;
                let mut e_acc = 0.0f32;
                let mut c_acc = 0.0f32;
                let mut max_grad = 0.0f32;
                let mut cnt = 0.0f32;
                for y in (y0..y1).step_by(2) {
                    let row = y * w;
                    let row_up = y.saturating_sub(2) * w;
                    for x in (x0..x1).step_by(2) {
                        let off = (row + x) * 4;
                        let r = frame.rgba[off] as f32 / 255.0;
                        let g = frame.rgba[off + 1] as f32 / 255.0;
                        let b = frame.rgba[off + 2] as f32 / 255.0;
                        let l = 0.299 * r + 0.587 * g + 0.114 * b;

                        let off_l = (row + x.saturating_sub(2)) * 4;
                        let l_left = (0.299 * frame.rgba[off_l] as f32
                            + 0.587 * frame.rgba[off_l + 1] as f32
                            + 0.114 * frame.rgba[off_l + 2] as f32)
                            / 255.0;
                        let off_u = (row_up + x) * 4;
                        let l_up = (0.299 * frame.rgba[off_u] as f32
                            + 0.587 * frame.rgba[off_u + 1] as f32
                            + 0.114 * frame.rgba[off_u + 2] as f32)
                            / 255.0;
                        let gx_val = (l - l_left).abs();
                        let gy_val = (l - l_up).abs();
                        let grad = gx_val + gy_val;
                        let corner = gx_val.min(gy_val);

                        r_acc += r;
                        g_acc += g;
                        b_acc += b;
                        l_acc += l;
                        l2_acc += l * l;
                        s_acc += r.max(g).max(b) - r.min(g).min(b);
                        e_acc += grad;
                        c_acc += corner;
                        if grad > max_grad {
                            max_grad = grad;
                        }
                        cnt += 1.0;
                    }
                }
                let idx = gy * GW + gx;
                let inv = 1.0 / cnt.max(1.0);
                let mean_l = l_acc * inv;
                cell_r[idx] = r_acc * inv;
                cell_g[idx] = g_acc * inv;
                cell_b[idx] = b_acc * inv;
                cell_luma[idx] = mean_l;
                cell_sat[idx] = s_acc * inv;
                cell_edge[idx] = e_acc * inv;
                cell_corner[idx] = c_acc * inv;
                cell_peak_grad[idx] = max_grad;
                cell_var[idx] = ((l2_acc * inv) - mean_l * mean_l).max(0.0).sqrt();
            }
        }

        // Hollow 7x7 outer-ring background subtraction (excludes 3x3 core so small targets don't dilute bg)
        let mut active = [false; GW * GH];
        let mut score_grid = [0.0f32; GW * GH];
        let mut local_bg = [0.0f32; GW * GH];
        let mut camo_flag = [false; GW * GH];

        for gy in 0..GH {
            for gx in 0..GW {
                let mut sum_r = 0.0f32;
                let mut sum_g = 0.0f32;
                let mut sum_b = 0.0f32;
                let mut sum_l = 0.0f32;
                let mut sum_e = 0.0f32;
                let mut sum_v = 0.0f32;
                let mut n_cnt = 0.0f32;
                for dy in -3isize..=3 {
                    for dx in -3isize..=3 {
                        if dx.abs() <= 1 && dy.abs() <= 1 {
                            continue;
                        }
                        let nx = gx as isize + dx;
                        let ny = gy as isize + dy;
                        if nx >= 0 && nx < GW as isize && ny >= 0 && ny < GH as isize {
                            let nidx = ny as usize * GW + nx as usize;
                            sum_r += cell_r[nidx];
                            sum_g += cell_g[nidx];
                            sum_b += cell_b[nidx];
                            sum_l += cell_luma[nidx];
                            sum_e += cell_edge[nidx];
                            sum_v += cell_var[nidx];
                            n_cnt += 1.0;
                        }
                    }
                }
                let idx = gy * GW + gx;
                let inv = 1.0 / n_cnt.max(1.0);
                let bg_r = sum_r * inv;
                let bg_g = sum_g * inv;
                let bg_b = sum_b * inv;
                let bg_l = sum_l * inv;
                let bg_e = sum_e * inv;
                let bg_v = sum_v * inv;
                local_bg[idx] = bg_l;

                let d_luma = (cell_luma[idx] - bg_l).abs();
                let d_chroma = ((cell_r[idx] - bg_r).powi(2)
                    + (cell_g[idx] - bg_g).powi(2)
                    + (cell_b[idx] - bg_b).powi(2))
                .sqrt();
                let d_edge = (cell_edge[idx] - bg_e).max(0.0);
                let d_var = (cell_var[idx] - bg_v).max(0.0);
                let peak_g = cell_peak_grad[idx];
                let corner_2d = cell_corner[idx];

                // Weight 2D cornerness heavily so 1D wall/ceiling lines don't false-trigger
                let sc = d_luma * 1.6 + d_chroma * 1.4 + d_edge * 2.5 + corner_2d * 8.0 + d_var * 3.0 + peak_g * 0.45;
                score_grid[idx] = sc;

                let is_camo = d_luma < 0.08 && (corner_2d > 0.012 || d_var > 0.025 || d_chroma > 0.06);
                camo_flag[idx] = is_camo;

                let small_crisp = peak_g > 0.24
                    && (d_luma > 0.07 || d_chroma > 0.085 || cell_var[idx] > 0.030)
                    && corner_2d > 0.011;
                let strong_2d = sc > 0.50
                    && (cell_var[idx] > 0.036
                        || d_luma > 0.18
                        || cell_sat[idx] > 0.30
                        || corner_2d > 0.025);
                if (gx > 0 && gx + 1 < GW && gy > 0 && gy + 1 < GH) && (strong_2d || small_crisp) {
                    active[idx] = true;
                }
            }
        }

        // 8-connected clustering so textured objects don't fragment into multiple boxes
        let mut visited = [false; GW * GH];
        let mut boxes = Vec::new();
        for sy in 0..GH {
            for sx in 0..GW {
                let sidx = sy * GW + sx;
                if !active[sidx] || visited[sidx] {
                    continue;
                }
                let mut stack = vec![(sx, sy)];
                visited[sidx] = true;
                let (mut min_x, mut max_x) = (sx, sx);
                let (mut min_y, mut max_y) = (sy, sy);
                let mut peak = 0.0f32;
                let mut peak_grad = 0.0f32;
                let mut luma_sum = 0.0f32;
                let mut bg_sum = 0.0f32;
                let mut sat_sum = 0.0f32;
                let mut camo_votes = 0usize;
                let mut cells = 0usize;

                while let Some((cx, cy)) = stack.pop() {
                    let idx = cy * GW + cx;
                    peak = peak.max(score_grid[idx]);
                    peak_grad = peak_grad.max(cell_peak_grad[idx]);
                    luma_sum += cell_luma[idx];
                    bg_sum += local_bg[idx];
                    sat_sum += cell_sat[idx];
                    if camo_flag[idx] {
                        camo_votes += 1;
                    }
                    cells += 1;
                    min_x = min_x.min(cx);
                    max_x = max_x.max(cx);
                    min_y = min_y.min(cy);
                    max_y = max_y.max(cy);

                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = cx as isize + dx;
                            let ny = cy as isize + dy;
                            if nx >= 0 && nx < GW as isize && ny >= 0 && ny < GH as isize {
                                let nidx = ny as usize * GW + nx as usize;
                                if active[nidx] && !visited[nidx] {
                                    visited[nidx] = true;
                                    stack.push((nx as usize, ny as usize));
                                }
                            }
                        }
                    }
                }

                let min_cells = if peak_grad > 0.18 { 1 } else { 2 };
                if cells >= min_cells && cells <= (GW * GH) / 3 {
                    let pad_x = 0.012_f32;
                    let pad_y = 0.012_f32;
                    let bbox = [
                        (min_x as f32 / GW as f32 - pad_x).clamp(0.0, 1.0),
                        (min_y as f32 / GH as f32 - pad_y).clamp(0.0, 1.0),
                        ((max_x + 1) as f32 / GW as f32 + pad_x).clamp(0.0, 1.0),
                        ((max_y + 1) as f32 / GH as f32 + pad_y).clamp(0.0, 1.0),
                    ];
                    let avg_l = luma_sum / cells as f32;
                    let avg_bg = bg_sum / cells as f32;
                    let avg_s = sat_sum / cells as f32;
                    let label = if cells <= 3 {
                        "small_target"
                    } else if avg_s > 0.35 {
                        "color_target"
                    } else if camo_votes * 2 >= cells {
                        "camo_object"
                    } else if (avg_l - avg_bg).abs() < 0.07 {
                        "textured_object"
                    } else if avg_l > avg_bg + 0.07 {
                        "bright_object"
                    } else {
                        "dark_object"
                    };
                    let conf = (0.50 + peak * 0.55 + (cells as f32).sqrt() * 0.025).clamp(0.52, 0.95);
                    if let Some(existing) = boxes.iter_mut().find(|b: &&mut DetectionBox| iou(b.bbox_norm, bbox) > 0.15) {
                        existing.bbox_norm = [
                            existing.bbox_norm[0].min(bbox[0]),
                            existing.bbox_norm[1].min(bbox[1]),
                            existing.bbox_norm[2].max(bbox[2]),
                            existing.bbox_norm[3].max(bbox[3]),
                        ];
                        existing.confidence = existing.confidence.max(conf);
                    } else {
                        boxes.push(DetectionBox {
                            id: boxes.len() as u32 + 1,
                            camera_id,
                            label: label.to_string(),
                            confidence: conf,
                            bbox_norm: bbox,
                        });
                    }
                }
            }
        }

        boxes.retain(|b| b.confidence >= 0.62);
        boxes.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        boxes.truncate(5);
        for (i, b) in boxes.iter_mut().enumerate() {
            b.id = (i + 1) as u32;
        }
        boxes
    }
}

/// Temporal IoU smoother that eliminates frame-to-frame bounding box & 4x Loupe flicker.
#[derive(Default)]
pub struct TemporalBoxSmoother {
    tracks: Vec<(DetectionBox, u8)>,
}

impl TemporalBoxSmoother {
    pub fn new() -> Self {
        Self { tracks: Vec::new() }
    }

    pub fn smooth(&mut self, curr: Vec<DetectionBox>) -> Vec<DetectionBox> {
        let mut used_prev = vec![false; self.tracks.len()];
        let mut next_tracks: Vec<(DetectionBox, u8)> = Vec::new();

        for mut c in curr {
            let mut best_idx = None;
            let mut best_iou = 0.18_f32;
            for (idx, (prev, _)) in self.tracks.iter().enumerate() {
                if used_prev[idx] || prev.camera_id != c.camera_id {
                    continue;
                }
                let ov = iou(prev.bbox_norm, c.bbox_norm);
                if ov > best_iou {
                    best_iou = ov;
                    best_idx = Some(idx);
                }
            }
            if let Some(idx) = best_idx {
                used_prev[idx] = true;
                let prev = &self.tracks[idx].0;
                for k in 0..4 {
                    c.bbox_norm[k] = 0.65 * prev.bbox_norm[k] + 0.35 * c.bbox_norm[k];
                }
                c.confidence = (0.65 * prev.confidence + 0.35 * c.confidence).clamp(0.50, 0.99);
            }
            next_tracks.push((c, 3));
        }

        // Hysteresis hold: keep unmatched boxes for up to 3 frames so brief 1-frame dropouts don't flicker
        for (idx, (mut prev, ttl)) in self.tracks.drain(..).enumerate() {
            if !used_prev[idx] && ttl > 1 {
                prev.confidence = (prev.confidence * 0.92).max(0.50);
                next_tracks.push((prev, ttl - 1));
            }
        }

        next_tracks.sort_by(|a, b| b.0.confidence.total_cmp(&a.0.confidence));
        next_tracks.truncate(8);
        for (i, (b, _)) in next_tracks.iter_mut().enumerate() {
            b.id = (i + 1) as u32;
        }
        self.tracks = next_tracks;
        self.tracks.iter().map(|(b, _)| b.clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_smoother_blends_and_holds_hysteresis() {
        let mut sm = TemporalBoxSmoother::new();
        let b1 = DetectionBox {
            id: 1,
            camera_id: 0,
            label: "small_target".into(),
            confidence: 0.80,
            bbox_norm: [0.20, 0.20, 0.30, 0.30],
        };
        let r1 = sm.smooth(vec![b1]);
        assert_eq!(r1.len(), 1);

        let b2 = DetectionBox {
            id: 1,
            camera_id: 0,
            label: "small_target".into(),
            confidence: 0.90,
            bbox_norm: [0.24, 0.24, 0.34, 0.34],
        };
        let r2 = sm.smooth(vec![b2]);
        assert!((r2[0].bbox_norm[0] - 0.214).abs() < 1e-3);

        // 1-frame dropout should be held by hysteresis
        let r3 = sm.smooth(vec![]);
        assert_eq!(r3.len(), 1);
    }

    #[test]
    fn detects_small_wall_bulb_and_camo_patch() {
        let w = 960u32;
        let h = 540u32;
        // Uniform off-white wall background
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 205;
            px[1] = 208;
            px[2] = 185;
            px[3] = 255;
        }

        // 1) Small 20x20 bright white bulb on off-white wall at (620, 170)
        for y in 170..190u32 {
            for x in 620..640u32 {
                let off = ((y * w + x) * 4) as usize;
                rgba[off] = 252;
                rgba[off + 1] = 252;
                rgba[off + 2] = 248;
            }
        }

        // 2) Same-average-luma camouflaged textured object at (220..300, 300..360)
        for y in 300..360u32 {
            for x in 220..300u32 {
                let off = ((y * w + x) * 4) as usize;
                let delta: i16 = if ((x + y) / 4) % 2 == 0 { 28 } else { -28 };
                rgba[off] = (205 + delta).clamp(0, 255) as u8;
                rgba[off + 1] = (208 + delta).clamp(0, 255) as u8;
                rgba[off + 2] = (185 + delta).clamp(0, 255) as u8;
            }
        }

        let frame = LiveFrame {
            width: w,
            height: h,
            rgba,
            seq: 1,
        };
        let det = LiveDetector::load(None);
        let res = det.detect(&frame, 1);
        assert!(res.boxes.len() >= 2, "expected small bulb + camo patch, got {:?}", res.boxes);
        assert!(
            res.boxes.iter().any(|b| b.bbox_norm[0] < 0.68 && b.bbox_norm[2] > 0.63 && b.bbox_norm[1] < 0.36 && b.bbox_norm[3] > 0.30),
            "small bulb not detected: {:?}",
            res.boxes
        );
    }
}
