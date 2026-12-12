# ISDC 2027 Elastic $N \ge 1$ Peer Mesh GCS (`isdc-gcs`)

Self-contained Rust + WGPU/WGSL + `egui` Ground Control Station, hardware-adaptive Raspberry Pi 4B/5 edge engine (`edge-rpi`), and IN865 ESP32 SX1262 LoRa kill-switch firmware.

---

## 1. Zero-Install Quick Start (No Rust / No Compilers Needed)

For a second or third laptop that just wants to run the GCS immediately:
1. Download **`isdc-gcs-windows-x86_64.zip`** from the [GitHub Releases](https://github.com/VedantP-Patel/isdc/releases/latest) page, unzip it, and **double-click `start-gcs.bat`**.
2. Or, if you cloned the repo without Rust installed, simply double-click `start-gcs.bat` (or run `.\start-gcs.ps1`)—it automatically downloads the pre-built `isdc-gcs.exe` from GitHub Releases and launches it.

### Building From Source (Optional — Only for Developers)

```powershell
cd isdc-gcs
powershell -ExecutionPolicy Bypass -File .\setup-laptop.ps1
```

`setup-laptop.ps1` automatically:
1. Checks for Rust/Cargo (installs `Rustlang.Rustup` via `winget` if missing).
2. Checks for a C/C++ linker (installs MSYS2 MinGW-w64 + `stable-x86_64-pc-windows-gnu` if missing).
3. Adds Windows Firewall rule for **UDP Port `42099`** (required for APIPA `169.254.x.x` Ethernet & Wi-Fi mesh discovery).
4. Builds `target\release\isdc-gcs.exe`.

### 1-Click Launch
- **Double-click:** `start-gcs.bat` (launches simulated HUD in `Competition Max` mode), **or**
- **PowerShell:**
  ```powershell
  .\start-gcs.ps1 -Simulate                  # Offline Mars terrain + mock telemetry
  .\start-gcs.ps1 -PhoneBridge               # USB Android phone camera/IMU + laptop webcam bridge
  .\start-gcs.ps1 -PowerProfile max          # Live flight (Competition Read-Only, uncapped FPS)
  .\start-gcs.ps1 -PowerProfile auto         # Adaptive AC/Battery/Battery-Saver scaling
  .\start-gcs.ps1 -BenchMode                 # Pit-stop calibration & param delta-flash
  ```

---

## 2. Multi-Laptop Elastic Mesh ($N=1$, $N=2$, $N \ge 3$)

1. Run `isdc-gcs.exe` on Laptop A (Pilot) and Laptop B (Co-Pilot).
2. Connect them via **Wi-Fi**, a **direct Ethernet patch cable** (Windows auto-assigns `169.254.x.x` APIPA), or **both simultaneously**.
3. `gcs-mesh` opens dedicated per-NIC `socket2` multicast sockets (`239.255.42.99:42099`) and deduplicates packets in $O(1)$ time with a 256-slot sliding bitmask—Ethernet delivers in `< 0.4 ms`, while Wi-Fi acts as an invisible hot-standby.
4. **Hot-Join / Hot-Leave:** Plugging in Ethernet promotes Laptop B within `200 ms` and offloads Cam 2 Nadir AI + 3D Map; unplugging it triggers instant local fallback on Laptop A with zero dropped frames.

---

## 3. Controls, HUD, Real Map & Power Override (`F9`)

- **RC-First Flight:** You fly with your physical **Radio Controller (RC Transmitter)**. In `--competition-mode` (default), `isdc-gcs` has **0 Flight Controller write paths**. Flipping AUX switches (`Ch7`/`Ch8`) triggers Zone 1–3 bookmarks and the 30 cm drop reticle hands-free via passive `RC_CHANNELS` telemetry.
  - **Edge-to-Edge Tactical HUD & Corner Real-Map Minimap:**
    - Full-screen edge-to-edge video (`0 px` corners) with a translucent floating bottom dock (`HUD`, `MAP`, `LOG`, `CFG`), left `0..25 FT` vertical altitude ruler, top-center scrolling **Compass Heading Tape** (`HDG XXX°` + Home `H` bearing), `-o-` **Flight-Path Velocity Vector**, top-right battery/LoRa ring + expandable **Preflight Checklist**, bottom-right speedometer arc + **Wind Vector** + **Sag-Compensated Hover Timer (`R_int`)**, and a **bottom-left corner real-map minimap** (with `N`/`HDG` North/Nose lock, speed-adaptive zoom, and **Safe RTH Battery Reach Ring**).
  - **WGPU Compute SVGF Denoiser, Patch-SAD Flow, YCoCg TSR & Super-Resolution (`hud_compute.wgsl` / `hud_upscale.wgsl`):**
    - `aspect`-preserved `contain_sample` across all 6 layouts (`PiP`, `Split H`, `Split V`, `70/30`, `C1`, `C2`), paired with 4 real-time GPU LUTs (`TRUE`, `CAMO+`, `IRONBOW`, `NIGHT+`) and optional **Neutral Auto White-Balance**.
    - **Compute Optical Flow & SVGF À-Trous Denoise:** Quarter-res `Rgba16Float` 5-tap Patch-SAD + parabolic sub-pixel compute optical flow with `3×3` bilateral smoothing (`cs_flow_estimate`, `cs_flow_smooth`), preceded by 2-iteration YCoCg SVGF À-Trous denoising & `8×8` MJPEG deblocking (`Off / Balanced / Strong`).
    - **Full-Res YCoCg Variance-Clipped TSR + `1× / 1.5× / 2×` Offscreen Super-Res:** Accumulates `Rgba16Float` temporal history per new camera frame (`3×3` YCoCg variance clipping), followed by single-pass reconstruction (`Linear`, `RCAS Clean`, `EWA + RCAS`, `Anime4K CNN`, `LS1 / NIS Pro`), clean `16-Tap` Catmull-Rom Target Loupe, quantized/adaptive Frame Gen (`Off / 2× / 3× / 4× / Panel Sync`), and `PresentMode::AutoNoVsync` + Reflex pacing.
  - **Pro Mission Planner (`MAP` tab):** Click-to-drop Waypoints, GeoFence polygons, & Rally Points; live **Camera Ground Footprint** polygon, **GSD (`cm/px`)**, & **Safe RTH Battery Reach Ring**; automated **50m Survey Grid** (with cross-hatch), **Corridor Scan**, **Orbit/ROI**, and **Multi-Tier Facade Scan** generators; **2D AGL Profile** chart; **`Export QGC WPL 110`** (`.waypoints`), **`Export QGC .plan`** (JSON), and **`Upload to FC (Bench)`**.
  - **Engineering, Calibration & Diagnostics (`LOG` tab):** Volumetric 3D Drone 6-Axis Accel, 3D Compass Sphere, Mode-2 RC Radio, Guided ESC & Motor Test, Flight Modes, PID Step-Response, **Searchable Mission Planner `ParameterMetaDataBackup.xml` Dictionary** (`1,000+` params), **Servo PWM & Battery Voltage Divider Calibrator (`BATT_VOLT_MULT`)**, **Dynamic FFT Harmonic Notch**, **Live MAVLink Inspector** (`Hz`/fields), and **`.bin`/`.ulg` DataFlash Scanner**.
  - **48×36 Small-Object, Camouflage & Kiroshi Lock Vision:** `gcs-vision` runs a `< 3 ms` 48×36 2D-corner + hollow-ring background + RGB-vector detector with `TemporalBoxSmoother` IoU tracking, exclusion-zoned clickable `#N` detection pills (click to lock **Kiroshi Target Brackets + Optical Scan Bar** + `2×–6×` Loupe), and synchronized `.srt` telemetry subtitle formatting.
- **Keyboard & On-HUD Shortcuts:**
  - **`B`**: Toggle Before / After **Compare Wipe** (`RAW LINEAR` left vs active Super-Res + FG right)
  - **`G`** (or click **`FG`** HUD pill): Toggle Motion-Compensated Frame Generation (`2× / 3× / 4× / Panel Sync`)
  - **`V`** (or click **`[V] PiP`** HUD pill): Cycle 2-camera layout (`PiP`, `Split H`, `Split V`, `70/30`, `C1`, `C2`)
  - **`X`** (or click **`SWAP`** HUD pill): Swap Camera 1 / Camera 2
  - **`L`** (or click **`[L] TRUE`** HUD pill): Cycle GPU LUT (`True Color`, `Camo+`, `Ironbow`, `Night+`)
  - **`P`**: Drop AR `POI` PinPoint onto HUD & Map | **`H`**: Toggle `P1 -> Z1` AR path
  - **`M`** (or click **`N`/`HDG`** minimap pill): Toggle North-Lock / Nose-Lock
  - **`Z`**: Toggle Target Loupe | **`R`**: Toggle recording | **`F11`**: Fullscreen | **`F9`**: Power Profile (`COMP MAX` $\leftrightarrow$ `AUTO` $\leftrightarrow$ `ECO`). Drag PiP to move, scroll to resize, double-click to swap.

---

## 4. Airborne Edge (`edge-rpi`) & IN865 LoRa Kill Switch (`firmware/`)

- **Raspberry Pi 4B / 5 (`edge-rpi/`):**
  ```bash
  cd edge-rpi && cargo build --release
  sudo cp target/release/edge-rpi /usr/local/bin/
  sudo cp systemd/isdc-edge.service /etc/systemd/system/
  sudo systemctl enable --now isdc-edge
  ```
- **ESP32-S3 + SX1262 (`firmware/esp32-kill-tx`, `firmware/esp32-kill-rx`):**
  Locked strictly to India WPC **IN865 (`865.2 MHz`, SF7, 250 kHz BW)** with hardware `mbedtls` AES-128, monotonic replay protection, 500 ms dead-man PWM/MOSFET cutoff, and `esp_task_wdt`. Flash via PlatformIO (`pio run -t upload`).
