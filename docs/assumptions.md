# Hardware Baseline & Assumptions Log — ISDC 2027

**Status:** Active (Zero-Assumptions Policy — Unfinalized specs stay `TBD` in `configs/hardware.yaml`)

---

## 1. Confirmed vs. Configurable Hardware Matrix

| Subsystem | Confirmed Baseline | Universal Auto-Handling / TBD Items |
| :--- | :--- | :--- |
| **Flight Controller** | **Holybro Pixhawk 6C Mini** running **ArduCopter** | Auto-probes `TELEM2` (`/dev/ttyAMA0`, `/dev/serial0` @ `921600`), USB-C (`/dev/ttyACM0`), and SITL (`udpin:127.0.0.1:14550`). Downward rangefinder (`DISTANCE_SENSOR`) optional with `relative_alt` fallback. |
| **Companion Computer** | **Raspberry Pi 4B or Raspberry Pi 5 (8 GB RAM)** | `board: "auto"` reads `/proc/device-tree/model` and tunes inference stride/UART cleanly across both boards. Powered via dedicated `5V >= 5A` UBEC (never FC BEC). |
| **Camera 0 (Downward Nadir)** | **USB UVC Camera** | Auto-resolves `/dev/v4l/by-id/*` (falling back to index `0`), forces `MJPG` FOURCC + `BUFFERSIZE=1`. Exact lens FOV (`fov_h_deg`, `fov_v_deg`) configurable in `configs/hardware.yaml`. |
| **Camera 1 (Forward Pilot FPV)** | **Caddx FPV** | Supports **Caddx Analog** (5.8 GHz VTX $\rightarrow$ Pilot monitor / optional VRX USB capture) and **Caddx Digital HD** (`Walksnail`/`Vista` + `MSP DisplayPort` on Pixhawk `SERIAL4`). |
| **ESP LoRa Node** | **ESP32/ESP8266 + LoRa Wireless** (Kill switch, atmospheric sensors, aux) | Universal JSON-line bridge over serial/UART/UDP. **Exact ESP board, pinout, and IN865 (`865–868 MHz`) vs `433 MHz` radio remain `TBD` until user confirms.** |
| **LiPo Battery** | **4S now**, potential upgrade to **6S** | `BatteryMonitor` (`battery_cells: "auto"`) detects `3S / 4S / 6S` automatically and enforces per-cell thresholds (`3.55 V` warn / `3.45 V` RTL / `3.30 V` critical). |
| **Base-Station Laptop** | Windows host (i7-13650HX, 24 GB RAM, RTX 4060 8 GB) | Runs offline testing, training, ONNX/TensorRT export, and optional hybrid ground HUD. |

---

## 2. Competition & Operational Assumptions

1. **Manual Piloting Rule:** At ISDC 2027 Finals, only `isdc_core/` + `isdc_competition/` (manual pilot + advisory HUD) is permitted. `isdc_autonomous/` is strictly excluded from competition flights.
2. **All-Up Weight Budget (`< 2.0 kg`):** Adding RPi 4B/5 + cooler + USB camera + Caddx VTX + ESP LoRa + 4S/6S LiPo must be weighed on a physical scale before finals; switching from 4S to 6S requires re-verifying `< 2.0 kg` AUW and motor/ESC voltage ratings.
3. **India RF Compliance:** Both 5.8 GHz FPV and LoRa (`IN865` or `433 MHz`, **never `915 MHz`**) must match the team's formal ISDC frequency declaration.
4. **Offline Operation:** All Python dependencies (`linux_aarch64` wheels) and ONNX weights are pre-staged locally before arriving at Bengaluru South (`no internet`).
