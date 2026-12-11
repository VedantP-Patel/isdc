//! Laptop Built-in Webcam Capture (`nokhwa` Windows MediaFoundation, 1280x720@30fps).

use crate::phone_bridge::LiveFrame;
use nokhwa::pixel_format::RgbAFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType, Resolution};
use nokhwa::Camera;
use std::sync::{Arc, Mutex};
use std::thread;

pub fn spawn_laptop_webcam(index: u32) -> Arc<Mutex<Option<LiveFrame>>> {
    let latest = Arc::new(Mutex::new(None));
    let out = Arc::clone(&latest);

    thread::Builder::new()
        .name("gcs-laptop-webcam".to_string())
        .spawn(move || {
            let hd_req = RequestedFormat::new::<RgbAFormat>(
                RequestedFormatType::HighestResolution(Resolution::new(1280, 720)),
            );
            let fallback_req = RequestedFormat::new::<RgbAFormat>(
                RequestedFormatType::AbsoluteHighestFrameRate,
            );
            let mut cam = Camera::new(CameraIndex::Index(index), hd_req)
                .or_else(|_| Camera::new(CameraIndex::Index(index), fallback_req))
                .ok();
            let Some(ref mut cam) = cam else { return };
            if cam.open_stream().is_err() {
                return;
            }
            let mut seq = 0u64;
            loop {
                if let Ok(frame) = cam.frame() {
                    if let Ok(decoded) = frame.decode_image::<RgbAFormat>() {
                        let (w, h) = decoded.dimensions();
                        seq += 1;
                        if let Ok(mut guard) = latest.lock() {
                            *guard = Some(LiveFrame {
                                width: w,
                                height: h,
                                rgba: decoded.into_raw(),
                                seq,
                            });
                        }
                    }
                    thread::sleep(std::time::Duration::from_millis(20));
                } else {
                    thread::sleep(std::time::Duration::from_millis(12));
                }
            }
        })
        .ok();

    out
}
