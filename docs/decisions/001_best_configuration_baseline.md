# ADR 001: Selection of Primary System Architecture and Hardware Baseline

**Date:** 25 October 2026  
**Status:** ACCEPTED  
**Context:** ISDC 2027 Finals (Dayananda Sagar University, Bengaluru, Feb 1–2, 2027)

---

## 1. Decision Summary

We adopt **Option C (Hybrid Architecture)** as the primary baseline for the ISDC 2027 perception subsystem, with **Option A (Standalone Onboard Pi)** maintained as a fully verified fallback.

| Component | Selected Baseline | Rationale |
|---|---|---|
| **Architecture** | **Option C (Hybrid)** | Full-resolution onboard capture circumvents RF link compression limits while leveraging the base-station RTX 4060 for heavy pilot HUD inference. |
| **Primary Camera** | **Raspberry Pi Camera Module 3 (IMX708, 12MP)** or **Raspberry Pi HQ Camera (IMX477, 6mm)** | Provides 0.90–1.35 mm/px GSD at 10–15 ft AGL, giving 37–55 px on 5 cm targets. Lightweight (< 15g) and low cost (~₹2,500–₹5,500, < 1.5% of ₹400,000 budget). |
| **Drone Compute** | **Raspberry Pi 5 (8GB) + Active Cooler** | PCIe Gen 2.0 interface, 2–3× CPU throughput of Pi 4, hardware camera ISP with libcamera. |
| **Edge AI Accelerator** | **Raspberry Pi AI Kit (Hailo-8L, 13 TOPS, M.2 HAT+)** | Cost ~₹6,500. Enables 30+ FPS INT8 YOLO inference onboard with < 2W power consumption. |
| **Base Station** | **Host Laptop (RTX 4060 GPU, 8GB VRAM, i7-13650HX)** | Runs live Pilot HUD, heavy open-vocabulary candidate verification, and rapid post-landing 15-min report generation. |
| **Video Link** | **5.8 GHz Digital VTX (HDZero / Walksnail / DJI O3) or Analog** | Low latency (< 40ms glass-to-glass) for pilot manual flight, paired with high-res onboard SD logging. |

---

## 2. Mathematical & Optical Justification

Optical calculations ([results/pixel_size_table.md](file:///d:/Object%20Detection/results/pixel_size_table.md)) prove that a transmitted 720p FPV stream renders a 5 cm target at 20 ft as only **3.4 pixels wide**. Even without compression artifacts, 3.4 pixels cannot be segmented or classified by any modern detector.

In contrast, the Pi Camera Module 3 full 12MP frame provides **27.8 pixels** at 20 ft, and **55.6 pixels** at 10 ft. Recording full-resolution stills onboard while transmitting advisory alerts and HUD overlays over the link guarantees high recall on small tools and sensor modules.

---

## 3. Fallback Plan (Option A)

If competition organizers (`contact@roverchallenge.org`) rule that base-station laptop inference is not permitted under the "stand-alone, off-the-grid" clause:
1. The identical detector code will run onboard the Pi 5 + Hailo-8L / CPU using the pre-compiled ONNX / Hailo INT8 engine.
2. Detections will be overlaid directly onto the video transmitter's OSD (On-Screen Display) or transmitted as a lightweight telemetry stream.
3. Zero code rewrite is needed due to the unified `BaseDetector` interface.
