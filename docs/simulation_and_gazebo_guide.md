# Simulation, Gazebo & Multi-Language Code Guide

This guide explains two things in simple, practical detail:
1. **How to run every simulation** (Windows Python benchmarks/simulators + WSL **ROS 2 & Gazebo 3D physics**).
2. **What every code file in the repository actually does** across **Python**, **C++ (ROS 2)**, **Gazebo SDF (XML)**, and **Arduino/ESP C++**.

---

## Part 1: How to Run Simulations

### A. Windows Python Simulations (Zero ROS / Zero Drone Required)

Activate the virtual environment inside `c:\D Folder\Projects\isdc`:
```powershell
cd "c:\D Folder\Projects\isdc"
.\.venv\Scripts\Activate.ps1
```

| Simulation | Command | What It Simulates & Outputs |
| :--- | :--- | :--- |
| **1. Unified End-to-End Stress + Science/Tech Sim** | `python scripts/run_full_simulation.py` | Runs 400-frame RAM/latency stress, Competition Science (3 zones + Mars comparison + tiled rescan), Competition Tech (before/after solar diff + 50m radar map), and Autonomous dry-runs + RC-yield/6S-RTL drills. Saves `results/full_simulation_report.md`. |
| **2. Competition HUD Bench Sim** | `python scripts/run_isdc_competition.py --mock-telemetry --layout pip` | Opens live HUD with webcam (or fallback), simulated 4S/6S battery & altitude (`w`/`s`), Science/Tech bookmarks (`1`/`2`/`3`, `b`/`a`), `30 cm` reticle (`d`). Add `--stream-hud` to view in browser at `http://localhost:8080`. |
| **3. Personal Autonomous Dry-Run** | `python scripts/run_isdc_autonomous.py --mission science --confirm-not-isdc-competition --dry-run` | Walks through full Science (or `--mission tech`) autonomous ArduCopter `GUIDED` state machine and prints every MAVLink command without flying. |
| **4. 60s Failure-Drill Mock Mission** | `python scripts/run_mock_mission.py` | Simulates a 50 m lawnmower survey injecting RF video blackouts, wind motion blur, and solar glare. Outputs `results/mock_mission_report.md`. |
| **5. Synthetic & Real Proxy Benchmarks** | `python scripts/benchmark_baselines.py` <br> `python scripts/benchmark_proxy_flight.py` | Evaluates recall, precision, and false alarms across 50 synthetic Mars frames and 13 real analog flight frames (`results/proxy_flight_overlays/`). |
| **6. Sustained 200-Frame Benchmark** | `python isdc_core/perception/benchmarks/benchmark_suite.py` | Measures p50/p95 latency, FPS, and RAM delta over 200 frames (`results/decision_matrix_evaluation.md`). |

---

### B. WSL ROS 2 Lyrical + Gazebo Sim 3D Simulation (`sim_ros2/`)

Your 3D physics arena (`30m x 30m` enclosed flight arena with helipads, 4 gates, slalom pylons, precision window wall, and bullseye drop zone) runs inside **WSL Ubuntu** using **ROS 2 Lyrical** and **Gazebo Sim (`gz-sim`)**.

#### Step 1: Open WSL & Build `sim_ros2` Directly from Your Windows Folder
*(You can either build a dedicated ROS workspace pointing at `sim_ros2/uav_telemetry` or use `~/uav_ws`.)*
```bash
# Open Ubuntu WSL terminal from PowerShell: wsl -d Ubuntu
source /opt/ros/lyrical/setup.bash

# Option 1: Build directly from the unified Windows folder into ~/uav_ws
mkdir -p ~/uav_ws/src
ln -sfn "/mnt/c/D Folder/Projects/isdc/sim_ros2/uav_telemetry" ~/uav_ws/src/uav_telemetry
cd ~/uav_ws
colcon build --packages-select uav_telemetry
source ~/uav_ws/install/setup.bash
```

#### Step 2: Launch the 3D Gazebo Arena (Terminal 1)
Every new WSL terminal must source ROS 2 and the workspace:
```bash
source /opt/ros/lyrical/setup.bash
source ~/uav_ws/install/setup.bash

# Full 3D GUI (uses Windows WSLg):
ros2 launch uav_telemetry sim.launch.py

# OR Headless (if WSLg GPU rendering is slow):
ros2 launch uav_telemetry sim.launch.py headless:=true
```
*This starts Gazebo Sim (`drone_world.sdf`), spawns the quadcopter on Pad A `(0, 0, 0.145)`, starts `ros_gz_bridge`, and runs `telemetry_adapter`.*

#### Step 3: Fly Manually or Run Autonomous Missions (Terminal 2)
```bash
source /opt/ros/lyrical/setup.bash
source ~/uav_ws/install/setup.bash

# Option A: Fly manually with keyboard
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r /cmd_vel:=/drone/cmd_vel

# Option B: Run ISDC Science Mission C++ node (monitors 25ft ceiling & samples at 9-21ft)
ros2 run uav_telemetry mission_1

# Option C: Run Python autonomous gate + payload drop script
ros2 run uav_telemetry auto_fly.py

# Option D: Run parameterized Python multi-waypoint mission
ros2 launch uav_telemetry waypoint_mission.launch.py flight_alt:=3.0
```

#### Step 4: Inspect Live Telemetry Topics (Terminal 3)
```bash
source /opt/ros/lyrical/setup.bash
ros2 topic list
ros2 topic echo /mavros/global_position/rel_alt
ros2 topic echo /sensor/temperature
```

---

## Part 2: What Every Code Module Actually Does (Plain-Language Guide)

### 1. Python — Shared Core (`isdc_core/`) — *0 Flight Controller Write Paths*
- **`isdc_core/perception/runtime/quality.py`**: Cleans analog RF noise (`medianBlur`), measures image sharpness (Laplacian variance so blurry frames don't trigger false detections), masks curved fisheye corners, picks the sharpest frame in a burst, and runs **Lab-space CLAHE** to make objects pop out against red-brown Mars soil.
- **`isdc_core/perception/baselines/anomaly.py`**: Stage 1 Search detector. Computes how different every pixel's color is from the median soil color (`Lab` distance + MAD noise floor to ignore plain dirt), runs **Top-Hat / Black-Hat** filters to highlight tiny `< 32 px` hardware, pairs elevated objects with their sun cast shadow (using `sun_angle_deg` if known), detects white chalk survey rings, and outputs bounding boxes (`Candidate` objects).
- **`isdc_core/perception/baselines/fusion.py`**: Combines a neural detector (like YOLO/RT-DETR) with `AnomalyCueDetector`, boosting confidence when both agree and filtering single-cue rock noise.
- **`isdc_core/perception/runtime/tiler.py`**: Slices huge images (like `1280x720` or 12MP stills) into overlapping `640x640` windows so tiny objects stay large enough to detect, then merges duplicate border boxes with Non-Maximum Suppression (`NMS`).
- **`isdc_core/perception/identify/identifier.py`**: Stage 2 Identifier. Checks crops for known competition shapes/colors (9-in traffic cone, solar panel grid, AA battery ratio, tools), rotates image offsets by the drone's `yaw_deg` and camera `fov_h_deg`/`fov_v_deg` to estimate target **WGS 84 GPS**, and tracks Pilot Confirm/Reject status.
- **`isdc_core/hardware/camera_manager.py`**: Background threads that read **USB UVC** cameras (`/dev/v4l/by-id/*`, forced `MJPG`, buffer=1) and optional **Caddx VRX capture** / `picamera2` / RTSP streams, keeping only frames `< 200 ms` old and auto-reconnecting on unplug.
- **`isdc_core/hardware/mavlink_reader.py`**: Passively listens (`recv_match` only—never transmits) to Pixhawk 6C Mini ArduCopter MAVLink telemetry (`HEARTBEAT`, `GLOBAL_POSITION_INT`, `DISTANCE_SENSOR` LiDAR AGL, `ATTITUDE`, `SYS_STATUS`) and includes `MockTelemetryProvider` for laptop testing.
- **`isdc_core/hardware/esp_bridge.py`**: Read-only USB-Serial / UDP listener reading JSON lines from the ESP LoRa node (`temp_c`, `humidity_pct`, `pressure_hpa`, `kill_switch_state`) with stale timeouts.
- **`isdc_core/hardware/battery.py`**: Auto-detects `3S`, `4S`, or `6S` LiPo packs from voltage and flags `OK / WARN / RTL / CRITICAL` using universal per-cell thresholds (`3.55V / 3.45V / 3.30V`).

### 2. Python — ISDC Competition Mode (`isdc_competition/`) — *0 FC Write Paths*
- **`pipeline.py`**: Connects quality filtering $\rightarrow$ Stage 1 search (with tiling on `>= 1280px` frames) $\rightarrow$ Stage 2 WGS 84 identification $\rightarrow$ dual-camera HUD rendering, while streaming logs to `flight_log.ndjson` with a bounded 300-entry RAM ring buffer so memory never leaks.
- **`pilot_hud.py`**: Draws bounding boxes, candidate thumbnail chips, Picture-in-Picture or split-screen Caddx FPV view, `30 cm` drop-zone crosshair, Pixhawk battery/GPS, ESP readings, and the mandatory constant **AGL box** (Amber at `22 ft`, Red at `25 ft`).
- **`solar_diff.py`**: Compares `solar_before_clean` vs. `solar_after_clean` photos in Lab color space to calculate `%` Martian dust removed and draws green cleaned-boundary contours onto a side-by-side comparison PNG.
- **`vicinity_map.py`**: Converts detected WGS 84 coordinates into local North/East meters around the solar panel and draws a `50 m` radar scatter map PNG.
- **`hud_streamer.py`**: Optional local HTTP server (`--stream-hud`, port `8080`) broadcasting live HUD frames (`/stream.mjpg`) and JSON telemetry (`/telemetry.json`) over your local RF LAN so Pilot A's tent laptop can view a headless RPi.
- **`mission_exporter.py`**: Generates the 15-minute presentation Markdown + JSON pack with derived air density, dew point, NASA Mars atmospheric comparison tables, solar cleaning diff, 50 m map, and optional post-flight tiled re-scan.

### 3. Python — Personal Autonomous Mode (`isdc_autonomous/`) — *NOT for ISDC Competition*
- **`arducopter_commander.py`**: Sends ArduCopter `GUIDED` MAVLink commands (`arm`, `takeoff`, `goto_global_int`, `velocity_ned`, `set_servo`, `rtl`). Requires explicit opt-in (`allow_fc_actuation: true` + `--confirm-not-isdc-competition`), clamps altitude `<= 22 ft`, triggers RTL on low `4S`/`6S` battery, and **immediately aborts/yields if the human pilot flips the RC switch out of `GUIDED`**.
- **`science_mission.py` & `tech_mission.py`**: State machines that fly the 3-zone `10/15/20 ft` atmospheric survey + visual drop-zone centering + servo release (`Science`) or solar panel approach + before/after + `50 m` lawnmower survey (`Tech`), with `--dry-run` support.

### 4. ROS 2 C++, Python & Gazebo SDF (`sim_ros2/uav_telemetry/`)
- **`worlds/drone_world.sdf` (Gazebo SDF XML)**: Defines the `2 ms` physics loop, `ogre2` renderer, WGS 84 coordinates, sunlight + 2 floodlights, ground friction plane, and spawns `model://drone` inside `model://flight_arena` (`30 m x 30 m` safety-netted arena with Launch Pad A, Recovery Pad B, 4 gates, slalom pylons, precision window wall, and bullseye drop zone).
- **`config/bridge.yaml` (`ros_gz_bridge`)**: Translates Gazebo Protobuf topics into ROS 2 topics (`/drone/cmd_vel` into Gazebo; `/clock`, `/drone/odometry`, `/drone/imu`, `/mavros/global_position/global`, `/sensor/pressure` out to ROS 2).
- **`src/telemetry_adapter.cpp` (C++)**: Subscribes to `/drone/odometry`, subtracts resting height `0.145 m` to publish `/mavros/global_position/rel_alt`, simulates standard temperature lapse rate to `/sensor/temperature`, and exposes `/mavros/cmd/command` (`MAV_CMD_DO_SET_SERVO` = `183`) for simulated gripper release.
- **`src/mission_1.cpp` (C++)**: Subscribes to GPS, altitude, temperature, and pressure; warns if altitude exceeds `25.0 ft`, records atmospheric samples inside the `9–21 ft` window, and can call the `/mavros/cmd/command` servo service.
- **`scripts/auto_fly.py` & `scripts/waypoint_mission.py` (ROS 2 Python)**: State machines publishing `/drone/cmd_vel` `Twist` velocities based on `/drone/odometry` to fly through arena gates or between configurable `[p1, p2, home]` waypoints and drop the payload.
- **`src/waypoint_mission.cpp`, `altitude_pub/sub.cpp`, `batt_volt_pub/sub.cpp`, `gps_pub.cpp`, `fake_temp_data.cpp`, `fake_humidity_data.cpp` (C++)**: Standalone ROS 2 publisher/subscriber and waypoint nodes used for modular telemetry testing.

### 5. Arduino / ESP C++ (`esp_firmware/src/isdc_esp_node.ino`)
- Runs on the onboard ESP32/ESP8266 connected to a LoRa transceiver (`IN865 865–868 MHz` or `433 MHz` in India). Receives Spotter B's LoRa kill-switch packet to cut propulsion at hardware level independently of the RPi, and prints newline-delimited JSON sensor packets (`temp_c`, `humidity_pct`, `pressure_hpa`, `kill_switch_state`, `lora_rssi`) at `4 Hz` (`115200 baud`) for `ESPSensorBridge`.
