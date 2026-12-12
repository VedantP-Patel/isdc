# Automated Test & Validation Log — Unified ISDC 2027 Stack

**Last Run:** 09 December 2026  
**Environment:** Windows AMD64 | Python 3.11.15 | OpenCV 5.1.0 | ONNX Runtime 1.32.0 | PyTest 9.2.0 | PyMAVLink 2.4.50 | PySerial 3.5  
**Total Test Suites:** 16  
**Total Tests:** 44  
**Passing:** 44 (100%) | **Failing:** 0  

---

## 1. Test Suite Summary Table

| Test Suite File | Domain / Focus | Key Invariant Tested | Status |
| :--- | :--- | :--- | :--- |
| [test_no_flight_controller_write.py](../tests/test_no_flight_controller_write.py) | Competition Safety Guard | Zero FC actuation or write paths in `isdc_core/` & `isdc_competition/`; `advisory_only == True`. | `PASS` |
| [test_hardware_telemetry.py](../tests/test_hardware_telemetry.py) | Pixhawk, Battery & ESP | Read-only ArduCopter MAVLink parsing (`DISTANCE_SENSOR` AGL priority), `4S`/`6S` auto-cell thresholds, ESP JSON & staleness. | `PASS` |
| [test_dual_camera_pipeline.py](../tests/test_dual_camera_pipeline.py) | Dual Cam & Mars Export | Nadir + FPV PiP/Split HUD, dynamic FOV/`yaw_deg` WGS 84 GPS math, bookmarks & 15-min NASA Mars export. | `PASS` |
| [test_isdc_autonomous.py](../tests/test_isdc_autonomous.py) | Isolated Autonomy | Opt-in actuation block, `<= 22 ft` altitude clamp, RC mode-override yield, `6S` RTL, Science/Tech dry-run state machines. | `PASS` |
| [test_upgrades_and_exports.py](../tests/test_upgrades_and_exports.py) | Competition Upgrades | Solar dust diffing, 50m radar map PNG, bounded NDJSON log + tiled rescan, air density/dew point physics, MJPEG/JSON HUD streamer. | `PASS` |
| [test_pilot_hud.py](../tests/test_pilot_hud.py) | Pilot Advisory HUD | HUD rendering stability, candidate chips, Amber (`>= 22 ft`) / Red (`>= 25 ft`) alerts. | `PASS` |
| [test_pipeline.py](../tests/test_pipeline.py) | End-to-End Pipeline | Ingestion, blur rejection, search, HUD overlay, and JSON report export. | `PASS` |
| [test_identifier.py](../tests/test_identifier.py) | Stage 2 Identify | Cone/table/battery verification, GPS offset estimation, pilot confirmation workflow. | `PASS` |
| [test_quality_filter.py](../tests/test_quality_filter.py) | Weak-Camera Policy | Laplacian blur score, exposure metrics, burst frame selection, red-soil CLAHE. | `PASS` |
| [test_tiler.py](../tests/test_tiler.py) | High-Res Tiling | Overlapping tile coverage, coordinate re-mapping, border-straddling NMS. | `PASS` |
| [test_anomaly_detector.py](../tests/test_anomaly_detector.py) | Stage 1 Search | Lab color distance, contour filtering, orange cone cue. | `PASS` |
| [test_fusion.py](../tests/test_fusion.py) | Multi-Cue Fusion | Dual-confirmed confidence boost & single-cue rock suppression. | `PASS` |
| [test_evaluation_metrics.py](../tests/test_evaluation_metrics.py) | Metrics Engine | Precision/Recall/F1, altitude, size, and zero-shot breakdowns. | `PASS` |
| [test_camouflaged_and_small_detection.py](../tests/test_camouflaged_and_small_detection.py) | Hard Targets | Camouflaged 3D relief, small nails/hardware, chalk survey zones. | `PASS` |
| [test_proxy_flight_detection.py](../tests/test_proxy_flight_detection.py) | Proxy Arena Flights | Real drone test frames: recall, vignette suppression, latency under budget. | `PASS` |
| [test_webcam_pipeline.py](../tests/test_webcam_pipeline.py) | Webcam Smoke Test | Live frame pipeline smoke check. | `PASS` |

---

## 2. Simulation & Benchmark Measurements (09 December 2026)

| Suite | Key Measured Output |
| :--- | :--- |
| `scripts/run_full_simulation.py` | 400-frame steady-state RAM growth: **`0.691 MB`** (300-entry ring buffer + NDJSON disk stream); p50/p95 latency: **`34.68 ms` / `37.42 ms`**; Science 3-zone + tiled rescan (`PASS`); Tech solar diff PNG + 50m map PNG (`PASS`); Autonomous Science & Tech dry-runs (`COMPLETE`); RC override yield (`True`); `6S` RTL (`True`). |
| `scripts/benchmark_baselines.py` | Improved `< 32 px` small-target recall (`0.0% -> 33.33%`), unseen zero-shot recall (`28.57% -> 71.43%`), and soil-blending recall (`0.0% -> 5.26%`); standalone Stage 1 precision remains `6.74%` (`16.6` FP/image) pending fine-tuned neural Stage 1 ONNX weights. |
| `scripts/benchmark_proxy_flight.py` | `13/13` frames processed with `0` false blur drops, `0` vignette border alarms, `41.07 ms` avg latency (`60.85 ms` p95). |

---

## 3. Commands to Reproduce

```powershell
python scripts/preflight.py --check-hardware
python -m pytest tests -v
python scripts/run_full_simulation.py
python scripts/benchmark_baselines.py
python scripts/benchmark_proxy_flight.py
```

---

## 4. Rust `isdc-gcs` Workspace Test Run (13 December 2026)

- **Command:** `cd isdc-gcs; cargo test --workspace --offline`
- **Result:** **22 passed, 0 failed** (`gcs-autopilot`: 5, `gcs-lora-bridge`: 1, `gcs-mesh`: 2, `gcs-protocol`: 2, `gcs-scheduler`: 3, `gcs-ui`: 4, `gcs-vision`: 5)
- **Release Binary:** `cargo build --release --offline --bin isdc-gcs` (`Finished release profile [optimized] in 1m 43s`)
- **Simulator Startup Smoke Check:** `isdc-gcs.exe --simulate` (`RUNNING_OK`, validating Compute SVGF/Flow + TSR + HUD WGSL pipelines)
