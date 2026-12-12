//! Laptop Built-in Webcam Capture (`nokhwa` Windows MediaFoundation, max native FPS/res).

use crate::phone_bridge::LiveFrame;
use nokhwa::pixel_format::RgbAFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType};
use nokhwa::Camera;
use std::sync::{Arc, Mutex};
use std::thread;

pub fn spawn_laptop_webcam(index: u32) -> Arc<Mutex<Option<Arc<LiveFrame>>>> {
    let latest = Arc::new(Mutex::new(None));
    let out = Arc::clone(&latest);

    thread::Builder::new()
        .name("gcs-laptop-webcam".to_string())
        .spawn(move || {
            let hd_fps_req = RequestedFormat::new::<RgbAFormat>(
                RequestedFormatType::HighestFrameRate(30),
            );
            let max_fps_req = RequestedFormat::new::<RgbAFormat>(
                RequestedFormatType::AbsoluteHighestFrameRate,
            );
            let mut cam = Camera::new(CameraIndex::Index(index), hd_fps_req)
                .or_else(|_| Camera::new(CameraIndex::Index(index), max_fps_req))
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
                        let arc_frame = Arc::new(LiveFrame {
                            width: w,
                            height: h,
                            rgba: decoded.into_raw(),
                            seq,
                        });
                        if let Ok(mut guard) = latest.lock() {
                            *guard = Some(arc_frame);
                        }
                    }
                } else {
                    thread::sleep(std::time::Duration::from_millis(4));
                }
            }
        })
        .ok();

    out
}
