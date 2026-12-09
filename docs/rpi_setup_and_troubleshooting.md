# Raspberry Pi 4B / 5 (8 GB) Deployment, Operations & Troubleshooting Guide

This manual explains **how to put the code onto your Raspberry Pi (4B or 5, 8 GB)**, **how the entire hardware + software stack works together**, and **how to troubleshoot every common field failure** (cameras, UART, Pixhawk 6C Mini ArduCopter, ESP LoRa, thermals, and RF links).

---

## 1. Preparing the Raspberry Pi OS (Bookworm 64-bit)

1. Flash **Raspberry Pi OS (64-bit, Bookworm)** onto a high-endurance A2 microSD card (or NVMe SSD on RPi 5) using Raspberry Pi Imager.
   - Set hostname (e.g., `isdc-pi`), enable **SSH**, and configure local Wi-Fi **for bench setup only** (disable Wi-Fi/hotspot or follow declared RF specs before ISDC finals).
2. **Power Requirement (CRITICAL):**
   - Power the RPi exclusively from a **dedicated 5V >= 5A UBEC** wired from the PDB/battery—**never** from the Pixhawk 6C Mini BEC or `TELEM2` Pin 1!
   - Attach an **active cooling fan/heatsink** (mandatory on RPi 5; strongly recommended on RPi 4B) to stay under the `75 °C` thermal ceiling.

---

## 2. How to Transfer & Install the Code onto the Raspberry Pi

### Option A: Online Setup (During Lab / Home Development)
From **Windows PowerShell** on your laptop, copy the clean repo (excluding `.venv`, `results/`, and `__pycache__`) to the RPi:
```powershell
# Method 1: Push via GitHub (recommended once you add a remote)
# On RPi:
# git clone <your-repo-url> ~/isdc

# Method 2: Direct copy over local Wi-Fi / Ethernet using scp (Windows -> RPi)
scp -r "c:\D Folder\Projects\isdc" pi@isdc-pi.local:~/isdc
```
Then SSH into the RPi and run the one-command installer:
```bash
ssh pi@isdc-pi.local
cd ~/isdc
rm -rf .venv   # Never reuse a Windows .venv on Linux!
chmod +x deploy/rpi_install.sh
./deploy/rpi_install.sh
```

> **Why `--system-site-packages`?**  
> Raspberry Pi OS Bookworm enforces `PEP 668` and ships `python3-picamera2` / `python3-libcamera` via `apt`. `deploy/rpi_install.sh` creates `.venv` with `python3 -m venv --system-site-packages .venv` so `picamera2` works natively alongside pip packages (`pymavlink`, `pyserial`, `onnxruntime`, `opencv-python`).

### Option B: Zero-Internet Venue Bundle (ISDC Finals Prep)
Before leaving for Dayananda Sagar University (where **no internet / cellular** is permitted):
```bash
# On the RPi (while still on Wi-Fi), download ARM64 wheels locally:
cd ~/isdc
source .venv/bin/activate
python scripts/offline_install.py --bundle --dir offline_bundle/wheels
```
*(Or from a Linux x86/Windows host targeting RPi Bookworm Python 3.11: `python scripts/offline_install.py --bundle --platform manylinux2014_aarch64 --py-version 3.11`.)*  
At the venue or on a fresh SD card, install with zero internet:
```bash
./deploy/rpi_install.sh   # Automatically detects offline_bundle/wheels and runs --no-index!
```

---

## 3. Enabling UART on RPi 4B vs. RPi 5 (Bookworm)

On Bookworm, boot config files live in **`/boot/firmware/`** (not `/boot/`).

1. Run `sudo raspi-config` $\rightarrow$ **Interface Options** $\rightarrow$ **Serial Port**:
   - *"Login shell accessible over serial?"* $\rightarrow$ **No**
   - *"Serial port hardware enabled?"* $\rightarrow$ **Yes**
2. Check `/boot/firmware/config.txt` depending on your board:
   - **Raspberry Pi 5 (8 GB):**
     ```ini
     enable_uart=1
     dtoverlay=uart0-pi5
     ```
     *(Keeps Bluetooth working and exposes `UART0` on GPIO 14/15 as `/dev/ttyAMA0` / `/dev/serial0`.)*
   - **Raspberry Pi 4B (8 GB):**
     ```ini
     enable_uart=1
     dtoverlay=disable-bt
     ```
     *(Frees hardware PL011 `/dev/ttyAMA0` onto GPIO 14/15; mini-UART `ttyS0` is unstable at 921600 baud.)*
3. Check `/boot/firmware/cmdline.txt` and ensure `console=serial0,115200` / `console=ttyAMA0` is **not** present. Reboot (`sudo reboot`) and verify:
   ```bash
   ls -l /dev/serial0   # Should point to ttyAMA0
   ```

---

## 4. Pixhawk 6C Mini Wiring & ArduCopter Parameters

### Physical Wiring (`TELEM2` JST-GH 6-pin $\leftrightarrow$ RPi GPIO)

| Pixhawk `TELEM2` Pin | Signal | Voltage | Raspberry Pi Connection |
| :--- | :--- | :--- | :--- |
| **Pin 1** | `+5V` | +5V | **DO NOT CONNECT** (use dedicated 5V UBEC!) |
| **Pin 2** | `UART5_TX` | 3.3V | RPi **RX** (`GPIO 15`, Physical Pin 10) |
| **Pin 3** | `UART5_RX` | 3.3V | RPi **TX** (`GPIO 14`, Physical Pin 8) |
| **Pin 6** | `GND` | 0V | RPi **GND** (e.g., Physical Pin 6 or 9) |

*(Alternatively, you can connect Pixhawk USB-C to a Pi USB port `/dev/ttyACM0`, which `connection_string: "auto"` also detects automatically.)*

### ArduCopter Parameters (Set via Mission Planner / QGroundControl)
Setting these once on Pixhawk ensures `isdc_competition/` receives live telemetry passively without sending any MAVLink write packets:
- `SERIAL2_PROTOCOL = 2` (MAVLink2)
- `SERIAL2_BAUD = 921` (`921600` baud; or `115` for `115200`)
- `SERIAL2_OPTIONS = 0`
- `SR2_POSITION = 10` (`GLOBAL_POSITION_INT` at 10 Hz)
- `SR2_EXTRA1 = 10` (`ATTITUDE` at 10 Hz)
- `SR2_EXTRA2 = 5` (`VFR_HUD` at 5 Hz)
- `SR2_EXT_STAT = 2` (`SYS_STATUS` battery + `GPS_RAW_INT` at 2 Hz)
- `SR2_RAW_SENS = 4`
- *(Note: On ArduPilot 4.7+, `SR2_*` maps to `MAV3_*`.)*

### Optional Caddx Digital FPV OSD (`Walksnail Avatar` / `Caddx Vista`)
Pixhawk 6C Mini has no analog MAX7456 OSD chip. If using **Caddx Digital HD**, wire the Air Unit UART to **`SERIAL4` (`GPS2` `UART8`)** and set:
- `OSD_TYPE = 5` (`MSP_DISPLAYPORT`)
- `SERIAL4_PROTOCOL = 42`
- `SERIAL4_BAUD = 115`

If using **Caddx Analog**, connect Pilot A's 5.8 GHz VRX output to a USB UVC capture stick on the base-station laptop (or RPi) and set `cameras.forward_fpv.capture_enabled: true` in `configs/hardware.yaml`.

---

## 5. How the Software Works End-to-End

1. **Boot & Safety Self-Check (`< 60 s`):**
   - `deploy/isdc-advisory.service` launches `scripts/run_isdc_competition.py --headless`.
   - `scripts/preflight.py` verifies `isdc_core/` + `isdc_competition/` contain **0 FC write paths**, validates configs (rejecting illegal `915 MHz` LoRa), and checks storage `>= 2 GB`.
2. **Threaded Ingestion (`isdc_core/hardware/`):**
   - `DualCameraCapture` opens Cam 0 (USB Nadir via `/dev/v4l/by-id/*`, forced `MJPG`, `BUFFERSIZE=1`) and optional Cam 1 (Caddx VRX capture), discarding frames older than `200 ms`.
   - `MAVLinkTelemetryReader` reads `GLOBAL_POSITION_INT`, `DISTANCE_SENSOR`, `ATTITUDE`, and `SYS_STATUS` read-only.
   - `BatteryMonitor` auto-detects `4S` vs `6S` LiPo from pack voltage and applies universal per-cell thresholds (`3.55V` warn / `3.45V` RTL / `3.30V` crit).
   - `ESPSensorBridge` ingests newline-delimited JSON from the ESP LoRa node (`temp_c`, `humidity_pct`, `pressure_hpa`, `kill_switch_state`). The physical LoRa kill switch cuts propulsion independently of the RPi.
3. **Perception, HUD & 15-Min Report (`isdc_competition/`):**
   - Applies RF median denoising + Lab CLAHE + Stage 1/Stage 2 detection + dynamic FOV/yaw WGS 84 geolocation.
   - Renders constant surface-elevation box (Amber `>= 22 ft`, Red `>= 25 ft`), `30 cm` AA-battery drop reticle, candidate chips, and PiP/Split Caddx FPV.
   - Pressing `1`/`2`/`3` (Science zones) or `b`/`a` (Solar Before/After) saves high-res evidence stills; quitting exports the **15-min presentation JSON + Markdown pack** including NASA Mars comparison tables.
4. **Personal Autonomous Mode (`isdc_autonomous/`, NOT for ISDC):**
   - Requires `--confirm-not-isdc-competition` (and `allow_fc_actuation: true` in `configs/autonomous_personal.yaml` for live flight). Clamps altitude `<= 22 ft` and yields immediately if RC mode leaves `GUIDED`.

---

## 6. 10-Minute Field Setup & 5-Minute Pack-Up Runbook

1. **T-10 min (Setup):** Power base-station monitor/VRX (5.8 GHz clean channel) and Spotter B LoRa kill switch; verify `KILL: ARMED_OK`.
2. **T-7 min (Drone Power-Up):** Plug `4S` or `6S` LiPo; RPi boots `isdc-advisory.service` in `< 60 s`. Verify `python scripts/preflight.py` passes (`0 FC Write Paths`).
3. **T-3 min (Verify Telemetry):** Confirm constant AGL (`~0.0 ft` on pad), GPS 3D fix, pack voltage (`4S`/`6S`), Nadir video, and Caddx FPV live.
4. **Flight (10 min Science / 15 min Tech):** Keep AGL `< 22 ft` (hard DQ at `25 ft`); bookmark Science zones (`1`/`2`/`3`) or Solar Before/After (`b`/`a`).
5. **T+0 to +5 min (Pack-Up):** Disarm, power down transmitters immediately per ISDC Sec 3.0, pull MicroSD / `results/` presentation Markdown for the 15-min jury submission.

---

## 7. Troubleshooting Matrix

| Symptom | Root Cause | Fix |
| :--- | :--- | :--- |
| **`Nadir` and `FPV VRX` swap after reboot** | Linux `/dev/video*` numbers depend on USB probe order. | Run `ls -l /dev/v4l/by-id/` and put the exact `/dev/v4l/by-id/...-video-index0` path into `configs/hardware.yaml`. |
| **USB camera lags `> 500 ms` or freezes on RPi** | OpenCV negotiated uncompressed `YUYV` or queued multiple buffers. | Verify `fourcc: "MJPG"` and `buffersize: 1` in `configs/hardware.yaml`, plug camera into a **blue USB 3.0** port, and check `v4l2-ctl --list-formats-ext`. |
| **`ModuleNotFoundError: No module named 'picamera2'`** | `.venv` created without system site packages on Bookworm. | Recreate `.venv` via `./deploy/rpi_install.sh` (`python3 -m venv --system-site-packages .venv`). |
| **`Permission denied: '/dev/ttyAMA0'` or `/dev/ttyUSB0`** | User not in `dialout` group or Linux serial login shell is active. | Run `sudo usermod -aG dialout,video $USER`, disable serial login shell in `raspi-config`, remove `console=serial0` from `/boot/firmware/cmdline.txt`, reboot. |
| **No MAVLink telemetry from Pixhawk 6C Mini** | `TX`/`RX` not crossed, wrong `SERIAL2` baud, or RPi 4B Bluetooth on `ttyAMA0`. | Cross `PX TX -> Pi RX (GPIO15)` & `PX RX -> Pi TX (GPIO14)` + shared `GND`; set `SERIAL2_PROTOCOL=2`, `SERIAL2_BAUD=921`; add `dtoverlay=disable-bt` (Pi 4B) or `dtoverlay=uart0-pi5` (Pi 5). |
| **AGL stuck on baro instead of LiDAR** | `DISTANCE_SENSOR` missing or orientation != downward (`25`). | Verify `RNGFND1_ORIENT = 25` in ArduPilot and `SR2_EXTRA1` / `DISTANCE_SENSOR` stream active. |
| **ESP disconnects or RPi reboots under load** | Undervoltage brownout (`< 4.8V`) from weak BEC or Pi USB port. | Use dedicated `5V >= 5A` UBEC directly from PDB; inspect `vcgencmd get_throttled` (must return `0x0`). |
| **Pi CPU temperature `> 75 °C` (throttling)** | Sustained full-res inference without cooling (especially RPi 4B). | Mount active cooler; set `compute_profile.inference_stride: 2` or `width: 640, height: 480` in `configs/hardware.yaml`. |
| **`preflight.py` fails on `915` LoRa band** | `915 MHz` is illegal/licensed in India (DoT WPC). | Switch LoRa hardware & `configs/hardware.yaml` `lora_band` to **IN865 (`865–868 MHz`)** or **`433 MHz`**. |
