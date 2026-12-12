# ISDC 2027 Unified Drone Software Stack

**Competition:** SPROS International Space Drone Challenge (ISDC) 2027  
**Finals:** February 1–2, 2027 | Dayananda Sagar University, Bengaluru South  
**Arena:** Sproscape (Simulated Mars terrain: red-brown soil, craters, rocks, rifts)  
**Hardware Baseline:** Custom `< 2 kg` Quadcopter | **Pixhawk 6C Mini (ArduCopter)** | **Raspberry Pi 4B / 5 (8 GB)** | **USB UVC Nadir + Caddx Forward FPV** | **ESP LoRa Wireless** | **4S / 6S LiPo**

---

## 1. Dual-Mode Architecture & Competition Safety Isolation

Per the official ISDC 2027 Rulebook (`Preface, p. 2`), *"Fully autonomous operations are not permitted this year, and only manually controlled drones may be used."*  
This repository supports **both** your competition workflow and personal R&D autonomy while keeping them **physically isolated**:

| Mode | Package | Flight Control Access | Purpose |
| :--- | :--- | :--- | :--- |
| **ISDC 2027 Competition Mode** | `isdc_core/` + `isdc_competition/` | **0 Write Paths (Strictly Read-Only)** | Manual pilot + Dual-Camera Advisory HUD, mandatory constant surface elevation (`<= 25 ft`), Science/Tech bookmarks, ESP atmospheric logging, and 15-min presentation exports. |
| **Personal Autonomous Mode** *(NOT for ISDC)* | `isdc_autonomous/` | ArduCopter `GUIDED` commands | Personal R&D & ArduPilot SITL execution of Science & Tech missions, `< 22 ft` altitude clamp, `4S/6S` auto-cell low-battery RTL, and instant RC mode-switch yield. |

Automated safety guard [test_no_flight_controller_write.py](tests/test_no_flight_controller_write.py) and [preflight.py](scripts/preflight.py) scan `isdc_core/` and `isdc_competition/` before every run to guarantee **zero** FC write commands exist in competition code.

---

## 2. Unified Repository Structure

```text
isdc/
├── configs/
│   ├── hardware.yaml                # Auto-probing RPi 4B/5 8GB, 4S/6S, USB+Caddx, Pixhawk, ESP LoRa
│   ├── competition_advisory.yaml    # ISDC 2027 Competition Mode settings
│   ├── autonomous_personal.yaml     # Personal Autonomous Mode (NOT for ISDC)
│   ├── requirements.yaml            # Official ISDC 2027 Rulebook constraints
│   └── runtime.yaml / thresholds.yaml / data.yaml / train.yaml
├── isdc_core/                       # Shared strictly read-only core
│   ├── perception/                  # Quality filter, tiler, Stage 1 search/fusion, Stage 2 WGS 84 identify
│   └── hardware/                    # DualCameraCapture, ReadOnly MAVLinkReader, ESPSensorBridge, BatteryMonitor
├── isdc-gcs/                        # Self-contained Rust + WGPU Compute/TSR + egui Elastic Mesh GCS (`isdc-gcs.exe`)
├── isdc_competition/                # ISDC 2027 Competition Mode (0 FC writes)
│   ├── pipeline.py                  # Dual-camera Nadir+FPV pipeline & event bookmarking
│   ├── pilot_hud.py                 # Constant AGL <=25ft, PiP/Split HUD, 30cm drop reticle, ESP/Battery badges
│   └── mission_exporter.py          # 15-min presentation JSON + Markdown with NASA Mars comparison
├── isdc_autonomous/                 # Isolated Personal Autonomy (NOT for ISDC competition)
│   ├── arducopter_commander.py      # GUIDED MAVLink commander + ceiling clamp + RC override yield
│   ├── science_mission.py           # Autonomous 3-zone 10/15/20ft sampling + visual drop centering + RTL
│   └── tech_mission.py              # Autonomous solar panel clean pass + 50m survey + RTL
├── esp_firmware/                    # ESP32/ESP8266 LoRa node JSON protocol & sketch scaffold
├── sim_ros2/                        # ROS 2 + Gazebo Sim arena, SDF drone models & CAD (.STEP / .STL)
├── deploy/                          # Raspberry Pi Bookworm installer & <60s systemd service
├── scripts/                         # Unified CLI runners, preflight, hw_discovery, offline_install
├── tests/                           # Safety guard, perception, hardware, dual-cam & autonomy test suites
└── docs/                            # Architecture, requirements, assumptions, risks, ADRs, RPi guide
```

---

## 3. Quickstart Commands

### Pre-Flight Safety Guard & Full Automated Tests
```powershell
python scripts/preflight.py
python -m pytest tests -v
```

### Mode 1: ISDC 2027 Competition Mode (Manual + Advisory Assistant)
```powershell
# Offline bench simulation on Windows (webcam/fallback + mock telemetry):
python scripts/run_isdc_competition.py --mock-telemetry --mission-profile science --layout pip

# Live onboard Raspberry Pi headless logging + optional local LAN HUD stream (port 8080):
python scripts/run_isdc_competition.py --headless --stream-hud --post-flight-rescan
```
- **Interactive Hotkeys:** `1` / `2` / `3` (bookmark Science Zone 1–3), `b` / `a` (Solar Before / After photo), `d` (toggle `30 cm` drop reticle), `c` / `r` (confirm/reject candidate), `w` / `s` (adjust mock altitude), `q` or `ESC` (save evidence + 15-min Mars presentation pack + solar diff & 50 m map).

### Mode 2: Personal Autonomous Mode (Personal R&D / SITL ONLY)
```powershell
# Dry-run state machine & MAVLink command log verification:
python scripts/run_isdc_autonomous.py --mission science --confirm-not-isdc-competition --dry-run
python scripts/run_isdc_autonomous.py --mission tech --confirm-not-isdc-competition --dry-run
```

### Simulations, Benchmarks & Gazebo 3D Arena
```powershell
# Unified end-to-end stress + Science/Tech + fault-drill simulation:
python scripts/run_full_simulation.py

# Proxy flight & synthetic dataset benchmarks:
python scripts/benchmark_proxy_flight.py
python scripts/benchmark_baselines.py
python scripts/run_mock_mission.py
python isdc_core/perception/benchmarks/benchmark_suite.py
```
For **ROS 2 + Gazebo 3D simulation (`sim_ros2/`)** commands and a plain-language explanation of every file across Python, C++, SDF, and ESP Arduino code, see [docs/simulation_and_gazebo_guide.md](docs/simulation_and_gazebo_guide.md).

---

## 4. Documentation Index

- [Architecture & Isolation](docs/architecture.md)
- [Elastic N>=1 Peer Mesh GCS Architecture](docs/gcs_mesh_architecture.md)
- [Simulation, Gazebo & Multi-Language Code Guide](docs/simulation_and_gazebo_guide.md)
- [ROS 2 & Gazebo Workspace README](sim_ros2/README.md)
- [Requirements Specification (ISDC 2027 Aligned)](docs/requirements.md)
- [Hardware Baseline & Assumptions](docs/assumptions.md)
- [Risk Register & Mitigations](docs/risks.md)
- [Raspberry Pi 4B/5 Setup, Operation & Troubleshooting Guide](docs/rpi_setup_and_troubleshooting.md)
- [Automated Test & Validation Log](docs/test-log.md)
- [Architecture Decision Records (ADRs)](docs/decisions/001_best_configuration_baseline.md)
