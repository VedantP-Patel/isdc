# System Architecture — Unified ISDC 2027 Drone Stack

## 1. Mission Context & Dual-Mode Design

At **ISDC 2027** (Dayananda Sagar University, Bengaluru South, Feb 1–2, 2027), teams compete inside the simulated Martian **Sproscape** arena under strict manual piloting rules (`ISDC-2027-Rulebook.pdf`, Preface p. 2), a **`< 2 kg` weight cap**, a **hard `25 ft` AGL ceiling**, and a **`15-minute` post-mission presentation window** for both the **Science Mission** and **Technology Mission**.

This repository unifies:
1. **`isdc_core/` + `isdc_competition/` (ISDC Competition Mode):** Strictly advisory, zero flight-controller write paths.
2. **`isdc_autonomous/` (Personal Autonomous Mode):** Isolated R&D autonomy executing the Science & Technology missions via ArduCopter `GUIDED` mode (explicitly not for ISDC competition).
3. **`esp_firmware/` + `sim_ros2/`:** ESP LoRa kill-switch/sensor integration plus the ROS 2 / Gazebo simulation & CAD workspace.

---

## 2. End-to-End Hardware & Software Architecture

```mermaid
flowchart TB
    subgraph Drone["Custom Drone (< 2 kg AUW | 4S or 6S LiPo)"]
        Cam0["Cam 0: Downward Nadir\n(USB UVC, /dev/v4l/by-id, MJPG)"]
        Cam1["Cam 1: Forward Pilot FPV\n(Caddx Analog or Digital HD)"]
        PX["Pixhawk 6C Mini (ArduCopter)\nTELEM2=MAVLink2 | SERIAL4=Opt. MSP"]
        ESP["ESP32/ESP8266 + LoRa\n(IN865 / 433 MHz Kill + BME Sensors)"]
        RC["Manual RC RX (Priority 1 Override)"]
    end

    subgraph Ground["Base Station Tent & VLOS Spotter"]
        Spotter["Spotter B LoRa Kill Switch"] -.->|"LoRa IN865 / 433"| ESP
        Cam1 -.->|"5.8 GHz Direct FPV"| VRX["Ground VRX / Monitor"]
        VRX -->|"Optional USB Capture"| HUD
    end

    subgraph RPi["Raspberry Pi 4B / 5 (8 GB, Dedicated 5V 5A UBEC)"]
        subgraph Core["isdc_core/ (Shared — 0 FC Write Paths)"]
            HW["hardware/: DualCameraCapture + ReadOnly MAVLink + ESP Bridge + BatteryMonitor"]
            Perc["perception/: QualityFilter + Tiler + Stage1/Stage2 + Dynamic WGS84 GPS"]
            HW --> Perc
        end

        subgraph Comp["isdc_competition/ (ISDC 2027 Mode — 0 FC Writes)"]
            HUD["pilot_hud.py: Constant AGL <=25ft + PiP/Split + 30cm Reticle + ESP"]
            Exp["mission_exporter.py: 15-Min Presentation Pack + NASA Mars Comparison"]
            Perc --> HUD --> Exp
        end

        subgraph Auto["isdc_autonomous/ (Personal Mode ONLY — NOT FOR ISDC)"]
            Sm["science_mission.py & tech_mission.py"]
            Cmd["arducopter_commander.py (GUIDED + <22ft Clamp + RC Yield)"]
            Sm --> Cmd
        end
    end

    Cam0 -->|"USB 3.0 MJPG"| HW
    PX -->|"TELEM2 Read-Only RX"| HW
    ESP -->|"USB-Serial / UART JSON"| HW
    ESP -.->|"Hardware/AUX Kill Path (Never Software-Blocked)"| PX
    Perc -.->|"Detections + Telemetry"| Sm
    Cmd -->|"ONLY with --confirm-not-isdc-competition"| PX
    RC -->|"Direct Override"| PX
```

---

## 3. Two-Camera Strategy (Nadir USB + Forward Caddx FPV)

- **Camera 0 (`nadir`, USB UVC):** Mounted downward (`pitch = -90°`), ingested via persistent `/dev/v4l/by-id/*` symlink with `MJPG` FOURCC and `BUFFERSIZE = 1`. Drives Stage 1 anomaly/neural search, `30 cm` AA-battery drop reticle alignment, Science Zone high-res stills, Solar Panel `before_clean` / `after_clean` bookmarks, and `50 m` vicinity object detection + WGS 84 geolocation.
- **Camera 1 (`forward_fpv`, Caddx FPV):** Provides `< 40 ms` 5.8 GHz navigation video for blind **Pilot A** inside the isolated base-station tent. Supports three setups without code rewrites:
  1. Direct 5.8 GHz VRX goggles/monitor.
  2. Caddx Digital (`Walksnail Avatar` / `Caddx Vista`) receiving **MSP DisplayPort OSD** directly from Pixhawk `SERIAL4` (`OSD_TYPE=5, SERIAL4_PROTOCOL=42`).
  3. Ground VRX AV/HDMI-to-USB capture card connected to the base-station laptop / RPi so `PilotHUD.render_dual()` displays Forward FPV + Nadir PiP + constant AGL elevation together.

---

## 4. Two-Stage Perception Pipeline & Geolocation

1. **Pre-filter & Weak-Camera Compensation (`isdc_core/perception/runtime/quality.py`):** Median denoising for RF static, Laplacian blur rejection, and L-channel Lab CLAHE contrast enhancement for red-brown Mars soil.
2. **Stage 1 Search (`isdc_core/perception/baselines/`):** Class-agnostic anomaly cue detector + optional fine-tuned YOLO/RT-DETR ONNX detector with overlapping image tiling (`tiler.py`) and multi-cue fusion (`fusion.py`).
3. **Stage 2 Identify & WGS 84 Geolocation (`isdc_core/perception/identify/identifier.py`):** Specialist geometry checks (9-in cone, solar table, tools, AA battery) + dynamic camera FOV (`fov_h_deg`, `fov_v_deg`) and ArduCopter heading (`yaw_deg`) rotation to estimate target **WGS 84 decimal coordinates**.
4. **Post-Mission Exporter (`isdc_competition/mission_exporter.py`):** Generates structured JSON + Markdown presentation summaries containing NASA Mars atmospheric comparisons (`6.1 hPa`, `-63 °C`, `95.32% CO2`).
