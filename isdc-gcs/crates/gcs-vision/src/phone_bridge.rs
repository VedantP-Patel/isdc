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
    pub speed_mps: Option<f32>,
    pub gps_fix: Option<bool>,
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
  <button id="btn">START SMOOTH 540p30 STREAM</button>
  <button id="hdBtn" style="margin-top:8px;background:#1a222e;color:#38bdf8;border:1px solid #222b38;padding:10px;font-size:14px;">MODE: 540p30 FAST (Tap for 720p20)</button>
  <div id="stats">Status: Ready (USB/Wi-Fi)</div>
  <video id="vid" autoplay playsinline muted></video>
  <canvas id="cvs" width="960" height="540" style="display:none"></canvas>
<script>
const btn = document.getElementById('btn');
const hdBtn = document.getElementById('hdBtn');
const stats = document.getElementById('stats');
const vid = document.getElementById('vid');
const cvs = document.getElementById('cvs');
const ctx = cvs.getContext('2d', { alpha: false });
let hdMode = false;
hdBtn.onclick = () => {
  hdMode = !hdMode;
  hdBtn.innerText = hdMode ? "MODE: 720p20 HD (Tap for 540p30)" : "MODE: 540p30 FAST (Tap for 720p20)";
};
let sensor = { roll_deg:0, pitch_deg:0, yaw_deg:0, ax:0, ay:0, az:9.8, lat:null, lon:null, alt_m:null, speed_mps:null, gps_fix:false, battery_pct:null, charging:null };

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
    const a = e.alpha || 0, b = e.beta || 0, g = e.gamma || 0;
    let dy = ((a - sensor.yaw_deg + 540) % 360) - 180;
    sensor.yaw_deg = (sensor.yaw_deg + dy * 0.35 + 360) % 360;
    sensor.pitch_deg = sensor.pitch_deg * 0.65 + b * 0.35;
    sensor.roll_deg = sensor.roll_deg * 0.65 + g * 0.35;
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
      sensor.speed_mps = p.coords.speed;
      sensor.gps_fix = true;
    }, () => { sensor.gps_fix = false; }, { enableHighAccuracy:true, maximumAge:500, timeout:5000 });
  }
  if (navigator.getBattery) {
    navigator.getBattery().then(b => {
      const upd = () => { sensor.battery_pct = Math.round(b.level*100); sensor.charging = b.charging; };
      upd(); b.addEventListener('levelchange', upd); b.addEventListener('chargingchange', upd);
    });
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 960 }, height: { ideal: 540 }, frameRate: { ideal: 30 } },
      audio: false
    });
    vid.srcObject = stream;
    let lastSend = 0;
    const sendVideoFrame = (now) => {
      const minGap = hdMode ? 50 : 33; // 30 fps fast 540p or 20 fps 720p
      if (ws.readyState === 1 && vid.readyState >= 2 && ws.bufferedAmount < 131072 && (now - lastSend) >= minGap) {
        lastSend = now;
        const tw = hdMode ? 1280 : 960;
        const th = hdMode ? 720 : 540;
        if (cvs.width !== tw || cvs.height !== th) { cvs.width = tw; cvs.height = th; }
        ctx.drawImage(vid, 0, 0, tw, th);
        cvs.toBlob(blob => {
          if (blob && ws.readyState === 1 && ws.bufferedAmount < 131072) {
            blob.arrayBuffer().then(b => ws.send(b));
          }
          if (vid.requestVideoFrameCallback) vid.requestVideoFrameCallback(sendVideoFrame);
          else setTimeout(() => sendVideoFrame(performance.now()), minGap);
        }, 'image/jpeg', hdMode ? 0.84 : 0.80);
      } else {
        if (vid.requestVideoFrameCallback) vid.requestVideoFrameCallback(sendVideoFrame);
        else setTimeout(() => sendVideoFrame(performance.now()), 33);
      }
    };
    if (vid.requestVideoFrameCallback) vid.requestVideoFrameCallback(sendVideoFrame);
    else setTimeout(() => sendVideoFrame(performance.now()), 50);
  } catch (err) { stats.innerText = "Cam err: " + err; }

  setInterval(() => {
    if (ws.readyState === 1 && ws.bufferedAmount < 16384) {
      ws.send(JSON.stringify(sensor));
      stats.innerText = `${hdMode ? '720p' : '480p'} | GPS:${sensor.gps_fix ? 'OK' : 'NO_FIX'} | R:${sensor.roll_deg.toFixed(1)} P:${sensor.pitch_deg.toFixed(1)} | Bat:${sensor.battery_pct ?? '--'}%`;
    }
  }, 66);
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
