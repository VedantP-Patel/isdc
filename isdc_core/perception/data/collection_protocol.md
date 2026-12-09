# Proxy-Arena Data Collection Protocol (ISDC 2027)

**Document Version:** 1.0  
**Effective Date:** 25 October 2026  
**Target Terrain:** Simulated Mars surface (red/brown soil, rocks, craters, mounds, quarry fines)

---

## 1. Objectives

1. Collect high-resolution stills and live FPV video streams of foreign objects on Mars-like terrain at competition altitudes (10, 15, 20, and 25 ft AGL).
2. Measure the exact quality gap between onboard full-resolution stills (8–12 MP) and transmitted FPV video (720p/1080p compressed over RF).
3. Conduct a camera exposure/shutter speed sweep to find optimal parameters for harsh Bangalore sun and shadows.
4. Establish leak-free train/val/test splits with held-out unseen object categories.

---

## 2. Test Site Setup & Proxy Arena Requirements

- **Soil:** Open field, quarry, or construction zone with exposed red/brown laterite soil, sand, or gravel fines.
- **Topography:** Must feature at least one mound/ridge, one depression/pit, and scattered natural rocks (5 cm to 40 cm).
- **Solar Table Mockup:** 0.8 m × 0.8 m elevated surface (0.5 m high) draped with dark/blue-black solar cell patterned banner, dusted with local red soil.
- **Collection Zone Marker:** 30 cm × 30 cm demarcated area.

---

## 3. Object Inventory (Target Mix)

To prevent overfitting to specific objects, objects are categorized into **Seen (Train/Val)** and **Unseen (Held-out Test only)**:

### Partition 1: Seen Objects (Training & Validation)
1. **Science Zone Markers:** 9-inch orange traffic cones, yellow boundary flags.
2. **Tools:** Claw hammer, adjustable wrench, screwdriver, pliers.
3. **Containers / Electronics:** Grey aluminum enclosure box, black plastic project box, yellow plastic cube.
4. **General Debris:** Blue cloth patch, crushed aluminum can, white PVC pipe elbow.
5. **Soil-Blending Targets (Hard):** Rust-colored brick chunk, brown cardboard box, dark terra-cotta tile.

### Partition 2: Unseen Objects (STRICTLY HELD OUT FOR TEST)
*These objects must NEVER appear in training or validation images.*
1. **Novel Tools:** Hand trowel, pipe wrench.
2. **Novel Shapes:** Short tripod stand, hexagonal survey prism.
3. **Novel Textures:** Camouflage pouch, metallic silver thermal foil wrap, purple 3D-printed bracket.
4. **Miniature Sensor:** AA battery (50 mm × 14 mm) placed horizontally and vertically.

### Partition 3: Hard Negatives (Empty / Distractor Scenes)
1. Natural basalt rocks and red soil clumps (5–30 cm).
2. Harsh terrain shadow edges (crater rims, drone shadow).
3. Tire tracks and foot impressions in the dust.
4. Empty terrain passes at 10, 15, 20, 25 ft.

---

## 4. Flight Execution Matrix

| Flight ID | Target Altitude | Sun / Time | Camera Pitch | Target Group | Notes |
|---|---|---|---|---|---|
| `FLIGHT_01` | 10 ft (3.0 m) | Morning (08:30–10:00) | Nadir (90° down) | Seen Group A | Shutter speed sweep (1/500 to 1/2000s) |
| `FLIGHT_02` | 15 ft (4.6 m) | Morning | Nadir | Seen Group A | Normal search altitude |
| `FLIGHT_03` | 20 ft (6.1 m) | Morning | Nadir | Seen Group A | Max Science altitude |
| `FLIGHT_04` | 25 ft (7.6 m) | Morning | Nadir | Seen Group A | Competition altitude ceiling |
| `FLIGHT_05` | 15 ft (4.6 m) | Midday (12:00–13:30) | Nadir | Seen Group B | Harsh overhead sun, maximum glare |
| `FLIGHT_06` | 15 ft (4.6 m) | Midday | Oblique (60° pitch)| Seen Group B | Evaluate perspective and shadow elongation |
| `FLIGHT_07` | 15 ft (4.6 m) | Late-Afternoon (16:00) | Nadir | Seen Group B | Long shadows, lower dynamic range |
| `FLIGHT_08` | 10, 15, 20, 25 ft | Varied | Nadir | **Unseen Group** | **Held-out Test Flights** |
| `FLIGHT_09` | 10, 15, 20, 25 ft | Varied | Nadir | Hard Negatives | No objects, pure terrain & rocks |

---

## 5. Camera Settings Sweep Matrix (Weak-Camera Characterization)

On Flight `FLIGHT_01` and `FLIGHT_05`, record a static 1-minute hover while cycling:
1. **Shutter Speed:** 1/250s, 1/500s, 1/1000s, 1/2000s (Measure motion blur vs underexposure).
2. **ISO:** Auto vs Manual ISO 100, 200, 400 (Measure sensor noise in shadows).
3. **White Balance:** Auto vs Locked Daylight / Sunny 5500K (Check color drift over red soil).
4. **Filter:** Bare lens vs CPL (Circular Polarizer) to eliminate mineral glare.

---

## 6. Simultaneous Dual-Recording Requirement

For every flight, record two synchronized media streams:
1. **Stream A (Onboard MicroSD):** Uncompressed or high-bitrate (e.g. 50+ Mbps) native camera stills / video.
2. **Stream B (Ground Station DVR):** Received FPV video link stream (after RF transmission, compression, and decoder).
*Label matching frames with synchronized timestamp to quantify exact link degradation.*

---

## 7. Metadata Schema

Every captured image file must have a corresponding JSON sidecar or entry in `metadata.json`:
```json
{
  "image_id": "FLIGHT_02_FRAME_0142.jpg",
  "flight_id": "FLIGHT_02",
  "timestamp_utc": "2026-10-31T09:15:22.450Z",
  "agl_altitude_ft": 15.2,
  "pitch_deg": -90.0,
  "roll_deg": 0.5,
  "gps": {"lat": 12.8901, "lon": 77.5623},
  "camera": {
    "shutter_speed": "1/1000s",
    "iso": 100,
    "white_balance": "Daylight_5500K",
    "resolution": [4056, 3040]
  },
  "environment": {
    "time_of_day": "morning",
    "lighting": "direct_sun",
    "wind_speed_m_s": 2.5
  },
  "objects_present": ["claw_hammer", "yellow_cube"]
}
```

---

## 8. Dataset Split Rules (Zero Leakage)

1. **Split Unit:** Splits are assigned strictly by **Flight ID / Session**, NEVER by random sampling or sequential frames. Consecutive frames from the same hover have near-identical viewpoints and cause massive data leakage if separated between train and test.
2. **Held-out Unseen Test Set:** Flight 08 (Unseen object categories) is partitioned 100% into the final test set and never touched during model training or hyperparameter tuning.
3. **Hard Negative Ratio:** 20% of training frames must contain zero objects (pure rocks, shadows, soil) to penalize false alarms.
