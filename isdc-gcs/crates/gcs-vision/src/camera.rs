//! Laptop Built-in Webcam Capture (`nokhwa` Windows MediaFoundation).

use crate::phone_bridge::LiveFrame;
use nokhwa::pixel_format::RgbAFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType};
use nokhwa::Camera;
use std::sync::{Arc, Mutex};
use std::thread;

pub fn spawn_laptop_webcam(index: u32) -> Arc<Mutex<Option<LiveFrame>>> {
    let latest = Arc::new(Mutex::new(None));
    let out = Arc::clone(&latest);

    thread::Builder::new()
        .name("gcs-laptop-webcam".to_string())
        .spawn(move || {
            let requested = RequestedFormat::new::<RgbAFormat>(
                RequestedFormatType::AbsoluteHighestFrameRate,
            );
            let Ok(mut cam) = Camera::new(CameraIndex::Index(index), requested) else {
                return;
            };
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
                } else {
                    thread::sleep(std::time::Duration::from_millis(10));
                }
            }
        })
        .ok();

    out
}
