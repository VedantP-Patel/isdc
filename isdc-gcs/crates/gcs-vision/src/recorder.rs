//! Wait-free `rtrb` ring-buffer background flight recorder (`recorder.rs`).
//! Guarantees zero disk-I/O stalls on the 30-240 Hz render thread.

use gcs_protocol::NormalizedTelemetry;
use rtrb::{Consumer, Producer, RingBuffer};
use serde::Serialize;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::thread;

#[derive(Clone, Debug, Serialize)]
pub struct BookmarkRecord {
    pub timestamp_ms: u64,
    pub label: String,
    pub agl_ft: f32,
    pub gps_lat: f64,
    pub gps_lon: f64,
    pub esp_temp_c: Option<f32>,
    pub esp_humidity_pct: Option<f32>,
    pub esp_pressure_hpa: Option<f32>,
}

impl BookmarkRecord {
    pub fn from_telemetry(timestamp_ms: u64, label: &str, t: &NormalizedTelemetry) -> Self {
        Self {
            timestamp_ms,
            label: label.to_string(),
            agl_ft: t.agl_ft,
            gps_lat: t.gps_lat,
            gps_lon: t.gps_lon,
            esp_temp_c: t.esp_temp_c,
            esp_humidity_pct: t.esp_humidity_pct,
            esp_pressure_hpa: t.esp_pressure_hpa,
        }
    }
}

pub struct FlightRecorder {
    tx: Producer<BookmarkRecord>,
}

impl FlightRecorder {
    pub fn spawn(output_jsonl: PathBuf) -> Self {
        let (tx, mut rx): (Producer<BookmarkRecord>, Consumer<BookmarkRecord>) = RingBuffer::new(256);
        thread::Builder::new()
            .name("gcs-flight-recorder".to_string())
            .spawn(move || {
                if let Some(parent) = output_jsonl.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let mut file = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&output_jsonl)
                    .ok();
                loop {
                    while let Ok(rec) = rx.pop() {
                        if let Some(ref mut f) = file {
                            if let Ok(line) = serde_json::to_string(&rec) {
                                let _ = writeln!(f, "{line}");
                            }
                        }
                    }
                    thread::sleep(std::time::Duration::from_millis(25));
                }
            })
            .ok();
        Self { tx }
    }

    pub fn push_bookmark(&mut self, rec: BookmarkRecord) -> bool {
        self.tx.push(rec).is_ok()
    }
}
