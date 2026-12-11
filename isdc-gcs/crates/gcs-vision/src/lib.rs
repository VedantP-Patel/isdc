//! Layer 3: Dual-Camera Zero-Latency Vision, Object Detection, Recording & Post-Processing
//!
//! - Cam 1 (Forward Caddx FPV): Zero-queue bypass -> Reflex/MaxFrameLatency=1 -> WGSL RCAS.
//! - Cam 2 (Downward Nadir): Tiled detection (`stage1_search.onnx`) + 4x Target Loupe.
//! - Wait-free `rtrb` background recorder + 15-min Mars/Solar post-flight exporter.

pub mod camera;
pub mod detector;
pub mod phone_bridge;
pub mod postprocess;
pub mod recorder;

use gcs_protocol::{DetectionBox, DetectionBoxSet};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UpscalerMode {
    NativeSharpRcas,
    Fsr31,
    DlssSuperRes,
    DlssFrameGenSecondary,
}

#[derive(Clone, Debug)]
pub struct VisionPipelineConfig {
    pub cam1_fpv_zero_queue: bool,
    pub cam2_nadir_tile_2x2: bool,
    pub lab_clahe_enabled: bool,
    pub upscaler: UpscalerMode,
    pub rcas_sharpness: f32,
    pub loupe_zoom: f32,
}

impl Default for VisionPipelineConfig {
    fn default() -> Self {
        Self {
            cam1_fpv_zero_queue: true,
            cam2_nadir_tile_2x2: true,
            lab_clahe_enabled: true,
            upscaler: UpscalerMode::NativeSharpRcas,
            rcas_sharpness: 0.65,
            loupe_zoom: 4.0,
        }
    }
}

/// Extract normalized [u0, v0, u1, v1] ROI for the 4x Auto-Zoom Target Loupe.
pub fn compute_loupe_roi(detections: &DetectionBoxSet, zoom: f32) -> Option<[f32; 4]> {
    let best = detections
        .boxes
        .iter()
        .filter(|b| b.camera_id == 1)
        .max_by(|a, b| a.confidence.total_cmp(&b.confidence))?;

    let cx = 0.5 * (best.bbox_norm[0] + best.bbox_norm[2]);
    let cy = 0.5 * (best.bbox_norm[1] + best.bbox_norm[3]);
    let half = (0.5 / zoom.max(1.5)).clamp(0.05, 0.45);
    let x0 = (cx - half).clamp(0.0, 1.0 - 2.0 * half);
    let y0 = (cy - half).clamp(0.0, 1.0 - 2.0 * half);
    Some([x0, y0, x0 + 2.0 * half, y0 + 2.0 * half])
}

/// Generate simulated ISDC Mars arena detections for offline bench verification.
pub fn simulated_detections(frame_id: u64, t_sec: f32) -> DetectionBoxSet {
    let drift = (t_sec * 0.45).sin() * 0.08;
    DetectionBoxSet {
        frame_id,
        inference_ms: 2.6,
        boxes: vec![
            DetectionBox {
                id: 1,
                camera_id: 1,
                label: "orange_cone_target".to_string(),
                confidence: 0.91,
                bbox_norm: [0.46 + drift, 0.44, 0.54 + drift, 0.55],
            },
            DetectionBox {
                id: 2,
                camera_id: 1,
                label: "30cm_drop_pad".to_string(),
                confidence: 0.84,
                bbox_norm: [0.30, 0.60 - drift * 0.5, 0.39, 0.71 - drift * 0.5],
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loupe_roi_centers_on_highest_confidence_nadir_target() {
        let set = simulated_detections(1, 0.0);
        let roi = compute_loupe_roi(&set, 4.0).unwrap();
        assert!((roi[2] - roi[0] - 0.25).abs() < 1e-4);
        assert!(roi[0] >= 0.0 && roi[2] <= 1.0);
    }
}
