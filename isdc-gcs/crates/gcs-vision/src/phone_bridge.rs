//! Zero-APK USB/Wi-Fi Phone Bridge (`adb reverse tcp:8088 tcp:8088`).
//! Serves an HTML5/JS sensor + rear-camera streamer at `http://localhost:8088`
//! and ingests JPEG video + IMU/GPS/Battery frames over WebSocket.

use serde::Deserialize;
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;

#[derive(Clone, Debug, Default, Deserialize)]
pub struct PhoneSensorPacket {
    pub roll_deg: f32,
    pub pitch_deg: f32,
    pub yaw_deg: f32,
    pub ax: f32,
    pub ay: f32,
    pub az: f32,
    pub lat: Option<f64>,
    pub lon: Option<f64>,
    pub alt_m: Option<f32>,
    pub battery_pct: Option<u8>,
    pub charging: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct LiveFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub seq: u64,
}

pub struct PhoneBridgeState {
    pub latest_sensors: Mutex<Option<PhoneSensorPacket>>,
    pub latest_frame: Mutex<Option<LiveFrame>>,
    pub connected: Mutex<bool>,
}

impl Default for PhoneBridgeState {
    fn default() -> Self {
        Self {
            latest_sensors: Mutex::new(None),
            latest_frame: Mutex::new(None),
            connected: Mutex::new(false),
        }
    }
}

const PHONE_HTML: &str = r#"<!doctype html>
<html>
<head>
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>ISDC Phone Sensor + Nadir Cam</title>
<style>
  body { background:#0b0f14; color:#e8eef5; font-family:monospace; margin:0; padding:14px; }
  button { width:100%; padding:16px; font-size:18px; background:#10b981; color:#06120d; border:none; border-radius:6px; font-weight:bold; }
  #stats { margin-top:10px; font-size:13px; line-height:1.5; color:#38bdf8; }
  video { width:100%; max-height:240px; margin-top:10px; border:1px solid #222b38; border-radius:4px; background:#000; }
</style>
</head>
<body>
  <button id="btn">START PHONE CAMERA &amp; ALL SENSORS</button>
  <div id="stats">Status: Ready (USB/Wi-Fi)</div>
  <video id="vid" autoplay playsinline muted></video>
  <canvas id="cvs" width="1280" height="720" style="display:none"></canvas>
<script>
const btn = document.getElementById('btn');
const stats = document.getElementById('stats');
const vid = document.getElementById('vid');
const cvs = document.getElementById('cvs');
const ctx = cvs.getContext('2d');
let sensor = { roll_deg:0, pitch_deg:0, yaw_deg:0, ax:0, ay:0, az:9.8, lat:null, lon:null, alt_m:null, battery_pct:null, charging:null };

btn.onclick = async () => {
  btn.disabled = true;
  btn.innerText = "STREAMING TO ISDC-GCS...";
  const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(wsProto + '//' + location.host + '/ws');
  ws.binaryType = 'arraybuffer';

  if (typeof DeviceOrientationEvent !== 'undefined' && DeviceOrientationEvent.requestPermission) {
    try { await DeviceOrientationEvent.requestPermission(); } catch(e){}
  }
  window.addEventListener('deviceorientation', e => {
    sensor.yaw_deg = e.alpha || 0;
    sensor.pitch_deg = e.beta || 0;
    sensor.roll_deg = e.gamma || 0;
  });
  window.addEventListener('devicemotion', e => {
    const a = e.accelerationIncludingGravity || e.acceleration;
    if (a) { sensor.ax = a.x || 0; sensor.ay = a.y || 0; sensor.az = a.z || 0; }
  });
  if (navigator.geolocation) {
    navigator.geolocation.watchPosition(p => {
      sensor.lat = p.coords.latitude;
      sensor.lon = p.coords.longitude;
      sensor.alt_m = p.coords.altitude;
    }, ()=>{}, { enableHighAccuracy:true });
  }
  if (navigator.getBattery) {
    navigator.getBattery().then(b => {
      const upd = () => { sensor.battery_pct = Math.round(b.level*100); sensor.charging = b.charging; };
      upd(); b.addEventListener('levelchange', upd); b.addEventListener('chargingchange', upd);
    });
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
      audio: false
    });
    vid.srcObject = stream;
    const sendVideoFrame = () => {
      if (ws.readyState === 1 && vid.readyState >= 2) {
        const vw = vid.videoWidth || 1280;
        const vh = vid.videoHeight || 720;
        if (cvs.width !== vw || cvs.height !== vh) { cvs.width = vw; cvs.height = vh; }
        ctx.drawImage(vid, 0, 0, vw, vh);
        cvs.toBlob(blob => {
          if (blob && ws.readyState === 1) blob.arrayBuffer().then(b => ws.send(b));
          if (vid.requestVideoFrameCallback) vid.requestVideoFrameCallback(sendVideoFrame);
          else setTimeout(sendVideoFrame, 33);
        }, 'image/jpeg', 0.85);
      } else {
        setTimeout(sendVideoFrame, 33);
      }
    };
    if (vid.requestVideoFrameCallback) vid.requestVideoFrameCallback(sendVideoFrame);
    else setTimeout(sendVideoFrame, 33);
  } catch (err) { stats.innerText = "Cam err: " + err; }

  setInterval(() => {
    if (ws.readyState === 1) {
      ws.send(JSON.stringify(sensor));
      stats.innerText = `720p | R:${sensor.roll_deg.toFixed(1)} P:${sensor.pitch_deg.toFixed(1)} Y:${sensor.yaw_deg.toFixed(1)} | Acc:(${sensor.ax.toFixed(1)},${sensor.ay.toFixed(1)},${sensor.az.toFixed(1)}) | Bat:${sensor.battery_pct ?? '--'}%`;
    }
  }, 20);
};
</script>
</body>
</html>"#;

pub fn setup_adb_reverse_and_open(port: u16) {
    let _ = Command::new("adb")
        .args(["reverse", &format!("tcp:{port}"), &format!("tcp:{port}")])
        .status();
    let _ = Command::new("adb")
        .args([
            "shell",
            "am",
            "start",
            "-a",
            "android.intent.action.VIEW",
            "-d",
            &format!("http://localhost:{port}"),
        ])
        .status();
}

pub fn spawn_phone_bridge(port: u16) -> Arc<PhoneBridgeState> {
    let state = Arc::new(PhoneBridgeState::default());
    let state_srv = Arc::clone(&state);

    thread::Builder::new()
        .name("gcs-phone-bridge".to_string())
        .spawn(move || {
            let Ok(listener) = TcpListener::bind(("0.0.0.0", port)) else {
                return;
            };
            for stream in listener.incoming().flatten() {
                let st = Arc::clone(&state_srv);
                thread::spawn(move || handle_client(stream, st));
            }
        })
        .ok();

    state
}

fn handle_client(mut stream: TcpStream, state: Arc<PhoneBridgeState>) {
    let mut peek_buf = [0u8; 64];
    let Ok(n) = stream.peek(&mut peek_buf) else { return };
    let head = String::from_utf8_lossy(&peek_buf[..n]);

    if head.starts_with("GET /ws") {
        let Ok(mut ws) = tungstenite::accept(stream) else { return };
        if let Ok(mut c) = state.connected.lock() {
            *c = true;
        }
        let mut seq = 0u64;
        while let Ok(msg) = ws.read() {
            match msg {
                tungstenite::Message::Text(txt) => {
                    if let Ok(pkt) = serde_json::from_str::<PhoneSensorPacket>(&txt) {
                        if let Ok(mut s) = state.latest_sensors.lock() {
                            *s = Some(pkt);
                        }
                    }
                }
                tungstenite::Message::Binary(bin) => {
                    if let Ok(img) = image::load_from_memory(&bin) {
                        let rgba = img.to_rgba8();
                        let (width, height) = rgba.dimensions();
                        seq += 1;
                        if let Ok(mut f) = state.latest_frame.lock() {
                            *f = Some(LiveFrame {
                                width,
                                height,
                                rgba: rgba.into_raw(),
                                seq,
                            });
                        }
                    }
                }
                tungstenite::Message::Close(_) => break,
                _ => {}
            }
        }
        if let Ok(mut c) = state.connected.lock() {
            *c = false;
        }
        return;
    }

    // Standard HTTP GET /
    let mut drain = [0u8; 1024];
    let _ = std::io::Read::read(&mut stream, &mut drain);
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        PHONE_HTML.len(),
        PHONE_HTML
    );
    let _ = stream.write_all(resp.as_bytes());
}
