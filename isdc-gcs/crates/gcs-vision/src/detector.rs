//! Real-Time Object Detector (`stage1_search.onnx` via `tract-onnx` + saliency fallback).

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
                return DetectionBoxSet {
                    frame_id: frame.seq,
                    inference_ms: t0.elapsed().as_secs_f32() * 1000.0,
                    boxes,
                };
            }
        }
        // Fast Mars-cone / high-contrast saliency fallback if ONNX model not loaded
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
        let mut boxes = Vec::new();
        let stride = (num_preds / 8400).max(1);
        for i in (0..num_preds).step_by(stride) {
            let mut best_c = 0usize;
            let mut best_score = 0.0f32;
            for c in 0..num_classes {
                let s = out[[0, 4 + c, i]];
                if s > best_score {
                    best_score = s;
                    best_c = c;
                }
            }
            if best_score > 0.38 {
                let cx = out[[0, 0, i]] / 640.0;
                let cy = out[[0, 1, i]] / 640.0;
                let w = out[[0, 2, i]] / 640.0;
                let h = out[[0, 3, i]] / 640.0;
                let label = COCO_LABELS.get(best_c).copied().unwrap_or("target");
                boxes.push(DetectionBox {
                    id: boxes.len() as u32 + 1,
                    camera_id,
                    label: label.to_string(),
                    confidence: best_score.clamp(0.0, 0.99),
                    bbox_norm: [
                        (cx - w * 0.5).clamp(0.0, 1.0),
                        (cy - h * 0.5).clamp(0.0, 1.0),
                        (cx + w * 0.5).clamp(0.0, 1.0),
                        (cy + h * 0.5).clamp(0.0, 1.0),
                    ],
                });
                if boxes.len() >= 6 {
                    break;
                }
            }
        }
        Some(boxes)
    }

    fn saliency_fallback(&self, frame: &LiveFrame, camera_id: u8) -> Vec<DetectionBox> {
        // Scan 8x8 grid for high-saturation orange/yellow/cyan competition targets
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w < 16 || h < 16 || frame.rgba.len() < w * h * 4 {
            return Vec::new();
        }
        let mut best_score = 0.0f32;
        let mut best_cell = (0usize, 0usize);
        for gy in 0..8 {
            for gx in 0..8 {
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
        if best_score > 0.42 {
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
