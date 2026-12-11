//! Real-Time Object Detector (`stage1_search.onnx` via `tract-onnx` + NMS + saliency fallback).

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
            tract_onnx::onnx()
                .model_for_path(p)
                .ok()?
                .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 3, 640, 640)))
                .ok()?
                .into_optimized()
                .ok()?
                .into_runnable()
                .ok()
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
        let boxes = self.saliency_fallback(frame, camera_id);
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
        let stride = (num_preds / 8400).max(1);

        let mut candidates: Vec<(f32, usize, [f32; 4])> = Vec::new();
        for i in (0..num_preds).step_by(stride) {
            let mut best_c = 0usize;
            let mut best_raw = f32::MIN;
            for c in 0..num_classes {
                let s = out[[0, 4 + c, i]];
                if s > best_raw {
                    best_raw = s;
                    best_c = c;
                }
            }
            // Handle both probability-space [0,1] and raw logit outputs cleanly
            let score = if (0.0..=1.0).contains(&best_raw) {
                best_raw
            } else {
                sigmoid(best_raw)
            };
            if score < 0.45 {
                continue;
            }

            let raw_cx = out[[0, 0, i]];
            let raw_cy = out[[0, 1, i]];
            let raw_w = out[[0, 2, i]];
            let raw_h = out[[0, 3, i]];
            let scale = if raw_w > 2.0 || raw_h > 2.0 { 640.0 } else { 1.0 };
            let cx = raw_cx / scale;
            let cy = raw_cy / scale;
            let w = raw_w / scale;
            let h = raw_h / scale;

            // Reject degenerate 0x0 or full-frame noise boxes
            if !(0.03..=0.90).contains(&w) || !(0.03..=0.90).contains(&h) {
                continue;
            }
            let x0 = (cx - w * 0.5).clamp(0.0, 1.0);
            let y0 = (cy - h * 0.5).clamp(0.0, 1.0);
            let x1 = (cx + w * 0.5).clamp(0.0, 1.0);
            let y1 = (cy + h * 0.5).clamp(0.0, 1.0);
            if x1 - x0 < 0.03 || y1 - y0 < 0.03 {
                continue;
            }
            candidates.push((score, best_c, [x0, y0, x1, y1]));
        }

        // Greedy IoU Non-Maximum Suppression (NMS)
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

    fn saliency_fallback(&self, frame: &LiveFrame, camera_id: u8) -> Vec<DetectionBox> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w < 16 || h < 16 || frame.rgba.len() < w * h * 4 {
            return Vec::new();
        }
        let mut best_score = 0.0f32;
        let mut best_cell = (0usize, 0usize);
        for gy in 1..7 {
            for gx in 1..7 {
                let px = (gx * w / 8) + (w / 16);
                let py = (gy * h / 8) + (h / 16);
                let off = (py * w + px) * 4;
                let r = frame.rgba[off] as f32;
                let g = frame.rgba[off + 1] as f32;
                let b = frame.rgba[off + 2] as f32;
                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let sat = (max_c - min_c) / 255.0;
                if sat > best_score {
                    best_score = sat;
                    best_cell = (gx, gy);
                }
            }
        }
        if best_score > 0.45 {
            let x0 = best_cell.0 as f32 / 8.0;
            let y0 = best_cell.1 as f32 / 8.0;
            vec![DetectionBox {
                id: 1,
                camera_id,
                label: "salient_target".to_string(),
                confidence: best_score.clamp(0.45, 0.95),
                bbox_norm: [x0, y0, (x0 + 0.14).min(1.0), (y0 + 0.16).min(1.0)],
            }]
        } else {
            Vec::new()
        }
    }
}
