# ADR 002: Real-Time Object Detection Model Selection & Open-Source Licensing Audit

**Date:** 25 October 2026  
**Status:** ACCEPTED  
**Context:** ISDC 2027 Finals (Dayananda Sagar University, Bengaluru)

---

## 1. Candidate Architecture Matrix & Licensing Audit

To comply with competition rules and academic/commercial deployment constraints, all candidate architectures are audited for licensing, edge export compatibility, and inference latency.

| Model Family | Primary Version | License | Edge Export Support | Strengths | Limitations | Decision |
|---|---|---|---|---|---|---|
| **RT-DETR / RT-DETRv2** | `rt-detr-nano` / `r18` | **Apache-2.0** (Permissive) | ONNX, TensorRT, OpenVINO | End-to-end NMS-free transformer; superior small-object recall on satellite/aerial imagery. | Higher memory footprint during training. | **Primary Open-Source Transformer Candidate** |
| **YOLOv8** | `yolov8n` / `yolov8s` | **AGPL-3.0** | ONNX, TFLite, TensorRT, Hailo-8L | Extremely fast, mature edge tooling, direct Hailo SDK integration. | Copyleft AGPL-3.0 requires full source disclosure if distributed. | **Primary Real-Time CNN Candidate (Compatible with Academic/Student Rules)** |
| **YOLO-World** | `yolo_world_v2_s` | **GPL-3.0** | ONNX (Base-Station Only) | Open-vocabulary zero-shot prompt detection ("hammer", "box", "tool"). | Heavy computation (~60–90 ms on CPU); not suited for Pi live flight without accelerator. | **Primary Stage 2 Base-Station Open-Vocab Candidate** |
| **Classic Anomaly Cues** | Contour/Lab/Hough | **MIT** (In-Tree) | Pure Python / OpenCV C++ | Zero model weights; 100% deterministic; 0 ms compile time; runs on Pi 4 CPU @ 40+ FPS. | Lower precision on rocks; high false alarms if uncalibrated. | **Primary Candidate Generator & Stage 1 Co-Pilot** |

---

## 2. Selected Dual-Track Strategy

1. **Stage 1 (Search - Fast Anomaly & Class-Agnostic Detector):**
   - Fine-tuned **RT-DETR-nano / YOLOv8n (One-Class "Object")** combined with **Anomaly Cues** (`python/baselines/anomaly.py`).
   - Slices full-resolution stills via overlapping tiler (`python/runtime/tiler.py`).
2. **Stage 2 (Identify & Confirm):**
   - Extracts cropped candidate thumbnails.
   - For known competition classes (cone, battery, solar table), runs specialist geometric verification.
   - For open-ended items (tools, sensor box, cube), runs open-vocabulary embedding matcher and presents top-ranked thumbnail chips on the Pilot HUD for Pilot A & Spotter B confirmation.
