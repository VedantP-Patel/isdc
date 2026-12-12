//! Edge Raspberry Pi 4B / 5 Live UDP Receiver & Mode A/B RF Switcher (`0.0.0.0:5600`)

use crate::phone_bridge::LiveFrame;
use gcs_protocol::{DetectionBox, DetectionBoxSet};
use serde::Deserialize;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Debug, Deserialize)]
pub struct EdgeModeBPayload {
    pub silicon: Option<String>,
    pub seq: Option<u64>,
    pub boxes: Vec<EdgeBox>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct EdgeBox {
    pub label: String,
    pub conf: f32,
    pub bbox: [f32; 4],
}

pub struct EdgeRpiLink {
    pub latest_frame: Arc<Mutex<Option<Arc<LiveFrame>>>>,
    pub latest_boxes: Arc<Mutex<Option<DetectionBoxSet>>>,
    pub last_peer: Arc<Mutex<Option<SocketAddr>>>,
    pub packets_rx: Arc<AtomicU64>,
    pub mode_b_active: bool,
    ctrl_sock: Option<UdpSocket>,
}

impl EdgeRpiLink {
    pub fn spawn(bind_port: u16) -> Self {
        let latest_frame = Arc::new(Mutex::new(None));
        let latest_boxes = Arc::new(Mutex::new(None));
        let last_peer = Arc::new(Mutex::new(None));
        let packets_rx = Arc::new(AtomicU64::new(0));

        let f_ref = Arc::clone(&latest_frame);
        let b_ref = Arc::clone(&latest_boxes);
        let p_ref = Arc::clone(&last_peer);
        let c_ref = Arc::clone(&packets_rx);

        let sock = UdpSocket::bind(("0.0.0.0", bind_port)).ok();
        let ctrl_sock = sock.as_ref().and_then(|s| s.try_clone().ok());

        if let Some(s) = sock {
            let _ = s.set_nonblocking(true);
            std::thread::Builder::new()
                .name("isdc-edge-rpi-rx".into())
                .spawn(move || {
                    let mut buf = vec![0u8; 65536];
                    let mut seq = 1u64;
                    loop {
                        match s.recv_from(&mut buf) {
                            Ok((len, peer)) => {
                                c_ref.fetch_add(1, Ordering::Relaxed);
                                if let Ok(mut pg) = p_ref.lock() {
                                    *pg = Some(peer);
                                }
                                let pkt = &buf[..len];
                                // Mode B compact JSON detections
                                if pkt.starts_with(b"{") {
                                    if let Ok(payload) = serde_json::from_slice::<EdgeModeBPayload>(pkt) {
                                        let boxes = payload
                                            .boxes
                                            .into_iter()
                                            .enumerate()
                                            .map(|(i, b)| DetectionBox {
                                                id: (i + 1) as u32,
                                                camera_id: 1,
                                                label: b.label,
                                                confidence: b.conf.clamp(0.0, 0.99),
                                                bbox_norm: b.bbox,
                                            })
                                            .collect();
                                        if let Ok(mut bg) = b_ref.lock() {
                                            *bg = Some(DetectionBoxSet {
                                                frame_id: payload.seq.unwrap_or(seq),
                                                inference_ms: 0.2,
                                                boxes,
                                            });
                                        }
                                    }
                                } else if pkt.len() > 16 && pkt[0] == 0xFF && pkt[1] == 0xD8 {
                                    // Direct JPEG frame from RPi Mode A/B stream
                                    if let Ok(img) = image::load_from_memory(pkt) {
                                        let rgba = img.to_rgba8();
                                        let (w, h) = rgba.dimensions();
                                        seq += 1;
                                        if let Ok(mut fg) = f_ref.lock() {
                                            *fg = Some(Arc::new(LiveFrame {
                                                width: w,
                                                height: h,
                                                rgba: rgba.into_raw(),
                                                seq,
                                            }));
                                        }
                                    }
                                }
                            }
                            Err(_) => std::thread::sleep(std::time::Duration::from_millis(4)),
                        }
                    }
                })
                .ok();
        }

        Self {
            latest_frame,
            latest_boxes,
            last_peer,
            packets_rx,
            mode_b_active: false,
            ctrl_sock,
        }
    }

    pub fn set_rf_mode(&mut self, mode_b: bool) {
        self.mode_b_active = mode_b;
        let cmd = if mode_b { b"ISDC_EDGE_MODE_B" as &[u8] } else { b"ISDC_EDGE_MODE_A" as &[u8] };
        if let (Some(ref s), Ok(peer_guard)) = (&self.ctrl_sock, self.last_peer.lock()) {
            if let Some(peer) = *peer_guard {
                let _ = s.send_to(cmd, peer);
            }
        }
        let _ = Instant::now();
    }
}
