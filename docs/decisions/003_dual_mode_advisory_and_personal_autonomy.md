# ADR 003: Dual-Mode Isolation (ISDC Manual Advisory vs. Personal Autonomous) & Universal Hardware Adaptation

**Date:** 09 December 2026  
**Status:** ACCEPTED

---

## 1. Context
- The official [ISDC-2027-Rulebook.pdf](file:///c:/Users/Vedan/Downloads/ISDC-2027-Rulebook.pdf) (`Preface, p. 2`) explicitly states that **fully autonomous operations are not permitted** and only manually controlled drones may compete.
- Simultaneously, the team requires full autonomous mission capability for personal R&D and SITL testing across the same custom hardware (**Pixhawk 6C Mini ArduCopter**, **RPi 4B/5 8 GB**, **USB Nadir + Caddx FPV**, **ESP LoRa**, **4S/6S LiPo**).

## 2. Decision
1. **Hard Package Separation:**
   - All shared perception and hardware drivers live in `isdc_core/` and competition advisory tools live in `isdc_competition/`. Both are scanned by `tests/test_no_flight_controller_write.py` and `scripts/preflight.py` to prove **zero flight-controller write paths**.
   - All MAVLink `GUIDED` actuation lives strictly inside `isdc_autonomous/`, gated by `allow_fc_actuation: true` + `--confirm-not-isdc-competition`, with `< 22 ft` altitude clamping and immediate **RC-mode-switch yield**.
2. **Universal Auto-Adapting Hardware Layer (`isdc_core/hardware/`):**
   - `BatteryMonitor` (`battery_cells: "auto"`) detects `3S/4S/6S` packs automatically and enforces per-cell thresholds so moving from `4S` to `6S` requires zero code edits.
   - `DualCameraCapture` handles persistent `/dev/v4l/by-id/*` USB UVC (`MJPG`, `BUFFERSIZE=1`), `picamera2`, and RTSP/MJPEG streams uniformly.
   - `MAVLinkTelemetryReader` (`connection_string: "auto"`) probes `TELEM2` UART, USB-C, and SITL UDP passively via `recv_match()` only.
