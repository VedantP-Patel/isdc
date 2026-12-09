# ADR 004: Unified ISDC 2027 Monorepo Consolidation

**Date:** 09 December 2026  
**Status:** ACCEPTED

---

## 1. Context
Previously, ISDC subsystems were fragmented across Windows (`isdc-mars-detection`), WSL (`~/uav_ws/src/uav_telemetry`), and `Downloads/` (`drone_n.STEP`/`.STL`, rulebook, scripts). Maintaining separate repos caused duplicated documentation, untracked simulation code in WSL, and missing links between perception, telemetry, ESP sensors, and flight control.

## 2. Decision
Consolidate everything into one fresh Git repository at `c:\D Folder\Projects\isdc`:
- `isdc_core/` (shared perception + read-only hardware drivers)
- `isdc_competition/` (ISDC 2027 manual + advisory HUD + 15-min Mars presentation exporter)
- `isdc_autonomous/` (isolated personal autonomous Science & Tech mission runners)
- `esp_firmware/` (ESP LoRa kill-switch status + atmospheric telemetry scaffold)
- `sim_ros2/` (migrated WSL `uav_telemetry` ROS 2/Gazebo arena + CAD meshes)
- `deploy/` & `docs/rpi_setup_and_troubleshooting.md` (RPi 4B/5 deployment and field manual)

Legacy `isdc-mars-detection` and empty `results/` directories are retired after full test and preflight verification inside `isdc/`.
