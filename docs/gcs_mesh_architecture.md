# ISDC 2027 Elastic $N \ge 1$ Peer Mesh GCS (`isdc-gcs`)

## 1. Overview
Every ground laptop runs the exact same self-contained native binary (`isdc-gcs.exe`), automatically scaling across:
- **$N = 1$ (Solo Laptop):** Unified Cockpit with full-bleed Primary Video, Secondary PiP, 4x Target Loupe, and collapsible Science/Tech Mission Assistant.
- **$N = 2$ (Pilot + Co-Pilot):** Pilot laptop auto-collapses into a zero-clutter Flight HUD (`< 8 KB/s` bounding boxes from Co-Pilot); Co-Pilot laptop promotes Downward Nadir AI, 4x DLSS/FSR3/RCAS Loupe, 3D Survey Map, and Mission Checklists.
- **$N \ge 3$ (Squadron Cluster):** Tiered GPU/iGPU split across Pilot HUD, Nadir AI/Map, and `.bin`/`.ulg` Telemetry Plotter + Piper TTS.

## 2. Five-Layer Engineering Stack
| Layer | Crate / Module | Responsibility |
|---|---|---|
| **0. Protocol** | `crates/gcs-protocol` | 8-byte `bytemuck::Pod` `WireHeader`, capability beacons, telemetry, LoRa interlock frames. |
| **1. Multipath Mesh** | `crates/gcs-mesh` | Per-NIC `socket2` multicast (`239.255.42.99:42099`) for APIPA `169.254.x.x` + Wi-Fi, $O(1)$ 256-slot sliding bitmask dedup. |
| **2. Scheduler** | `crates/gcs-scheduler` | Win32 `GetSystemPowerStatus` probe, 3-way `PowerProfile`, deterministic 500 ms workload auction. |
| **3. Vision & Post-Proc** | `crates/gcs-vision` | Dual-cam split priority (FPV zero-queue vs Nadir 48×36 2D-corner/camo AI + `TemporalBoxSmoother` IoU tracking + clickable 4x loupe), USB Phone Bridge (`adb reverse tcp:8088`), wait-free `rtrb` recorder + `.srt` telemetry subtitles, Mars/Solar post-processing. |
| **4. Edge RPi** | `edge-rpi/` | `/proc/device-tree/model` silicon probe (`v4l2h264enc` on RPi 4B vs NEON `x264enc` + FEC on RPi 5), Mode A/B RF switching. |
| **5. UI, Map, Autopilot, LoRa** | `gcs-ui`, `gcs-autopilot`, `gcs-lora-bridge`, `firmware/` | Edge-to-edge WGPU/egui HUD with Compute SVGF À-Trous denoise/deblock (`hud_compute.wgsl`), Patch-SAD + bilateral optical flow, Full-Res YCoCg variance-clipped TSR (`1×/1.5×/2×`), `LS1/Anime4K-CNN/EWA/RCAS` upscalers (`hud_upscale.wgsl`), `2×–4×/Panel Sync` FG, `B` Compare Wipe, 16-tap Bicubic Loupe, Compass Tape, `-o-` Velocity Vector, Kiroshi lock, Safe RTH ring, corner minimap & offline downloader, Survey/Corridor/Orbit/Facade + `QGC WPL 110`/`.plan` planner, Mission Planner XML param dictionary, Live MAVLink Inspector, `.bin`/`.ulg` DataFlash scanner, IN865 SX1262 kill switch. |

## 3. RC-First & ISDC 2027 Competition Safety
- Primary flight control is via the **physical Radio Controller (RC Transmitter)**.
- `--competition-mode` (default) enforces **0 Flight Controller write paths**; `RC_CHANNELS` AUX switches trigger hands-free zone bookmarks and drop reticle toggles passively.
- `--bench-mode` unlocks pit-stop `.toml` parameter delta-flashing, 6-axis calibration, and ESC motor tests, gated by the **IN865 (`865.2 MHz`) Dual-ESP32 + SX1262 LoRa Kill Switch**.

## 4. Adaptive Power & Display Pacing (`F9` / `--power-profile`)
- **`Competition Max` (`max`):** Forces native panel refresh (`60–240 Hz`), `MaxFrameLatency=1`, and `1.0x` scheduler score even on battery for 20–30 min competition rounds.
- **`Auto`:** Scales automatically with AC power, panel Hz, and Windows Battery Saver (`SystemStatusFlag`).
- **`Eco`:** Caps UI to `30 Hz` event-driven repaint and sheds heavy compute to AC peers.

## 5. Fresh Laptop Setup & Launch
See [isdc-gcs/README.md](../isdc-gcs/README.md) for `setup-laptop.ps1` (auto-installs Rust/GCC/Firewall rules) and 1-click `start-gcs.bat` / `start-gcs.ps1`.
