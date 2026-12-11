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

    /// Fast (< 3 ms) 24x18 Local-Neighborhood Contrast + Color-Saturation + Edge region detector.
    fn multi_cue_region_detect(&self, frame: &LiveFrame, camera_id: u8) -> Vec<DetectionBox> {
        const GW: usize = 24;
        const GH: usize = 18;
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w < GW * 4 || h < GH * 4 || frame.rgba.len() < w * h * 4 {
            return Vec::new();
        }

        let mut cell_luma = [0.0f32; GW * GH];
        let mut cell_sat = [0.0f32; GW * GH];
        let mut cell_edge = [0.0f32; GW * GH];
        let mut cell_var = [0.0f32; GW * GH];

        for gy in 0..GH {
            let y0 = gy * h / GH;
            let y1 = (gy + 1) * h / GH;
            for gx in 0..GW {
                let x0 = gx * w / GW;
                let x1 = (gx + 1) * w / GW;
                let mut l_acc = 0.0f32;
                let mut l2_acc = 0.0f32;
                let mut s_acc = 0.0f32;
                let mut e_acc = 0.0f32;
                let mut prev_l = 0.0f32;
                let mut cnt = 0.0f32;
                for y in (y0..y1).step_by(3) {
                    let row = y * w;
                    for x in (x0..x1).step_by(3) {
                        let off = (row + x) * 4;
                        let r = frame.rgba[off] as f32 / 255.0;
                        let g = frame.rgba[off + 1] as f32 / 255.0;
                        let b = frame.rgba[off + 2] as f32 / 255.0;
                        let l = 0.299 * r + 0.587 * g + 0.114 * b;
                        l_acc += l;
                        l2_acc += l * l;
                        s_acc += r.max(g).max(b) - r.min(g).min(b);
                        if cnt > 0.0 {
                            e_acc += (l - prev_l).abs();
                        }
                        prev_l = l;
                        cnt += 1.0;
                    }
                }
                let idx = gy * GW + gx;
                let mean_l = l_acc / cnt.max(1.0);
                cell_luma[idx] = mean_l;
                cell_sat[idx] = s_acc / cnt.max(1.0);
                cell_edge[idx] = e_acc / cnt.max(1.0);
                cell_var[idx] = ((l2_acc / cnt.max(1.0)) - mean_l * mean_l).max(0.0).sqrt();
            }
        }

        // Local 5x5 neighborhood contrast + edge/variance excess (detects same-color & camo objects!)
        let mut active = [false; GW * GH];
        let mut score_grid = [0.0f32; GW * GH];
        let mut local_bg = [0.0f32; GW * GH];

        for gy in 0..GH {
            for gx in 0..GW {
                let mut sum_l = 0.0f32;
                let mut sum_s = 0.0f32;
                let mut sum_e = 0.0f32;
                let mut sum_v = 0.0f32;
                let mut n_cnt = 0.0f32;
                for dy in -2isize..=2 {
                    for dx in -2isize..=2 {
                        let nx = gx as isize + dx;
                        let ny = gy as isize + dy;
                        if nx >= 0 && nx < GW as isize && ny >= 0 && ny < GH as isize {
                            let nidx = ny as usize * GW + nx as usize;
                            sum_l += cell_luma[nidx];
                            sum_s += cell_sat[nidx];
                            sum_e += cell_edge[nidx];
                            sum_v += cell_var[nidx];
                            n_cnt += 1.0;
                        }
                    }
                }
                let idx = gy * GW + gx;
                let bg_l = sum_l / n_cnt.max(1.0);
                let bg_s = sum_s / n_cnt.max(1.0);
                let bg_e = sum_e / n_cnt.max(1.0);
                let bg_v = sum_v / n_cnt.max(1.0);
                local_bg[idx] = bg_l;

                let d_luma = (cell_luma[idx] - bg_l).abs();
                let d_sat = (cell_sat[idx] - bg_s).max(0.0);
                let d_edge = (cell_edge[idx] - bg_e).max(0.0);
                let d_var = (cell_var[idx] - bg_v).max(0.0);
                let sc = d_luma * 1.5 + d_sat * 1.2 + d_edge * 4.5 + d_var * 3.5;
                score_grid[idx] = sc;
                // Fires on either color/luma contrast OR same-color structural edge/variance!
                if sc > 0.24 && (cell_edge[idx] > 0.020 || cell_sat[idx] > 0.22 || d_var > 0.018) {
                    active[idx] = true;
                }
            }
        }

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
                let mut luma_sum = 0.0f32;
                let mut bg_sum = 0.0f32;
                let mut sat_sum = 0.0f32;
                let mut cells = 0usize;

                while let Some((cx, cy)) = stack.pop() {
                    let idx = cy * GW + cx;
                    peak = peak.max(score_grid[idx]);
                    luma_sum += cell_luma[idx];
                    bg_sum += local_bg[idx];
                    sat_sum += cell_sat[idx];
                    cells += 1;
                    min_x = min_x.min(cx);
                    max_x = max_x.max(cx);
                    min_y = min_y.min(cy);
                    max_y = max_y.max(cy);

                    for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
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

                if cells >= 4 && cells <= (GW * GH) / 3 {
                    let pad_x = 0.015_f32;
                    let pad_y = 0.015_f32;
                    let bbox = [
                        (min_x as f32 / GW as f32 - pad_x).clamp(0.0, 1.0),
                        (min_y as f32 / GH as f32 - pad_y).clamp(0.0, 1.0),
                        ((max_x + 1) as f32 / GW as f32 + pad_x).clamp(0.0, 1.0),
                        ((max_y + 1) as f32 / GH as f32 + pad_y).clamp(0.0, 1.0),
                    ];
                    let avg_l = luma_sum / cells as f32;
                    let avg_bg = bg_sum / cells as f32;
                    let avg_s = sat_sum / cells as f32;
                    let label = if avg_s > 0.35 {
                        "color_target"
                    } else if (avg_l - avg_bg).abs() < 0.07 {
                        "textured_object"
                    } else if avg_l > avg_bg + 0.07 {
                        "bright_object"
                    } else {
                        "dark_object"
                    };
                    let conf = (0.52 + peak * 0.75).clamp(0.52, 0.96);
                    // Merge if overlapping with an existing box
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

        boxes.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        boxes.truncate(5);
        for (i, b) in boxes.iter_mut().enumerate() {
            b.id = (i + 1) as u32;
        }
        boxes
    }
}
