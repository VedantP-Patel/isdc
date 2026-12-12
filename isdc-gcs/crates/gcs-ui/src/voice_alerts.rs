//! Non-Blocking Local Voice Callout Synthesizer (Windows SAPI / Piper-compatible queue)

use std::collections::HashMap;
use std::process::Command;
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub struct VoiceCalloutEngine {
    tx: mpsc::Sender<String>,
    last_spoken: HashMap<&'static str, Instant>,
    pub enabled: bool,
}

impl VoiceCalloutEngine {
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::Builder::new()
            .name("isdc-voice-tts".into())
            .spawn(move || {
                while let Ok(phrase) = rx.recv() {
                    let safe = phrase.replace('\'', "");
                    let script = format!(
                        "Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')"
                    );
                    let _ = Command::new("powershell")
                        .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &script])
                        .status();
                }
            })
            .ok();
        Self {
            tx,
            last_spoken: HashMap::new(),
            enabled: false,
        }
    }

    pub fn speak_debounced(&mut self, key: &'static str, phrase: &str, cooldown: Duration) {
        if !self.enabled {
            return;
        }
        let now = Instant::now();
        if let Some(prev) = self.last_spoken.get(key) {
            if now.duration_since(*prev) < cooldown {
                return;
            }
        }
        self.last_spoken.insert(key, now);
        let _ = self.tx.send(phrase.to_string());
    }
}
