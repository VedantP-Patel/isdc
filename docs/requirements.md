# System Requirements Specification — ISDC 2027 & Personal R&D

**Reference Rulebook:** [ISDC-2027-Rulebook.pdf](file:///c:/Users/Vedan/Downloads/ISDC-2027-Rulebook.pdf)  
**Configuration Source:** [configs/requirements.yaml](../configs/requirements.yaml)

---

## 1. Hard ISDC 2027 Competition Constraints

1. **Manual Control Only (`Preface, p. 2`):** Fully autonomous operations are **not** permitted at ISDC 2027. Competition packages (`isdc_core/` and `isdc_competition/`) must contain **zero** flight-controller write paths, enforced by [test_no_flight_controller_write.py](../tests/test_no_flight_controller_write.py) and [preflight.py](../scripts/preflight.py).
2. **Weight & Range (`Sec 1.8, 2.2`):** Total drone AUW must be **`< 2.0 kg`**, VTOL with stable hover, battery-powered, operating within `500 m` of the base station.
3. **25 ft AGL Hard Ceiling (`Sec 1.8, p. 11`):** Immediate disqualification above `25.0 ft` AGL. The base-station HUD must **constantly display surface elevation**, with Amber warnings at `>= 22.0 ft` and flashing Red alerts at `>= 25.0 ft`.
4. **Pilot A + Spotter B + Kill Switch (`Sec 1.8, 3.0`):** Pilot A operates blindly inside an isolated base station; Spotter B maintains VLOS and holds independent emergency landing / LoRa kill-switch authority.
5. **Stand-Alone / Off-Grid & RF Compliance (`Sec 1.8, 2.3`):** Zero reliance on cloud, 4G/5G, or satellite internet. Unlicensed India DoT bands only (5.8 GHz FPV; **`IN865` 865–868 MHz** or **`433 MHz`** LoRa — **never `915 MHz`**); frequency declaration required before finals.
6. **Setup & Pack-Up Windows (`Sec 3.0`):** `10 minutes` setup (cold boot `< 60 s` via systemd + offline wheels) and `5 minutes` pack-up.
7. **WGS 84 Coordinate Format (`Sec 1.8`):** All reported coordinates must be **WGS 84 decimal degrees**.

---

## 2. Mission-Specific Functional Requirements

### Science Mission (Semi-Final — 200 pts, 10 min max, `Sec 3.2`)
- Navigate to **3 designated zones** (marked by 9-inch colored traffic cones + approximate GPS).
- Collect **`>= 2` in-situ atmospheric readings** per zone (temperature, humidity, atmospheric pressure) at judge-assigned **`10, 15, or 20 ft` AGL** via ESP sensor bridge.
- Capture high-resolution Nadir imagery + record WGS 84 center GPS per zone.
- Deploy a delicate **AA battery (`50 × 14 mm`, `15–31 g`)** within a **`30 cm` diameter** drop zone.
- Export zone data + **Martian atmospheric comparison** within the **`15-minute`** post-mission presentation window.

### Technology Mission (Final — 200 pts, 15 min max, `Sec 3.3`)
- Clean Martian dust off a rover solar panel (`0.4–1.0 m` square on a `0.4–1.0 m` high table) without scratching, damage, or residue (non-liquid method recommended).
- Capture and bookmark **`before_clean`** and **`after_clean`** high-resolution photographs showing cleaned boundaries.
- Map **`3–5` surface dummy items** within a **`50 m` radius** (sensor cube, instrument box, hand tools, flag, tripod) with WGS 84 coordinates and image/video evidence.
- Export traceable coordinate-to-image summary within the **`15-minute`** soft-copy presentation window.

---

## 3. Isolated Personal Autonomous Mode Requirements (`isdc_autonomous/`)

*(Strictly for personal non-competition R&D and SITL testing)*
- **Explicit Opt-In:** Refuses live actuation unless `allow_fc_actuation: true` in [autonomous_personal.yaml](../configs/autonomous_personal.yaml) AND `--confirm-not-isdc-competition` is passed.
- **RC Override Priority 1:** Immediately yields control if the human pilot switches ArduCopter flight mode out of `GUIDED`.
- **Software Ceiling Clamp:** Clamps every takeoff/waypoint altitude to `<= 22.0 ft`.
- **4S / 6S Auto-Cell RTL:** Triggers `RTL` if pack voltage drops below `3.45 V/cell` (`13.8 V` on 4S; `20.7 V` on 6S).

---

## 4. Perception Performance Targets

| Metric | Target | Verification |
| :--- | :--- | :--- |
| **Recall (Seen / Unseen @ 15 ft)** | `>= 85%` seen / `>= 75%` unseen | [metrics.py](../isdc_core/perception/evaluation/metrics.py) & `benchmark_proxy_flight.py` |
| **False Alarm Rate** | `<= 2.0 / min` (`<= 0.25 / image`) | Multi-cue fusion (`fusion.py`) |
| **HUD Latency & Freshness** | `<= 80 ms` p50, `< 200 ms` max frame age | Threaded `DualCameraCapture` (`BUFFERSIZE=1`) |
| **Pi Thermal Limit** | `<= 75 °C` sustained over 20 min | `vcgencmd measure_temp` + active cooler |
