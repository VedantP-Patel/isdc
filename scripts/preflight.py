#!/usr/bin/env python3
"""
Pre-Flight Hardware and Software Self-Check Script for ISDC 2027.
Executes in < 5 seconds before takeoff to verify:
1. Python dependencies and deep learning runtime health.
2. Safety Guard invariant: ZERO flight controller write paths in isdc_core/ or isdc_competition/.
3. Storage space (>= 2.0 GB) and config integrity (including WPC India LoRa band check).
"""

import argparse
import os
import shutil
import sys
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tests.test_no_flight_controller_write import scan_directory_for_forbidden_patterns


def run_preflight(check_hardware: bool = False) -> None:
    print("=" * 65)
    print("      ISDC 2027 PERCEPTION SUBSYSTEM - PRE-FLIGHT SELF-CHECK      ")
    print("=" * 65)

    all_passed = True

    # 1. Python Version
    py_ver = sys.version.split()[0]
    print(f"[*] Checking Python Environment: Python {py_ver} ...", end=" ")
    if sys.version_info >= (3, 10):
        print("[OK]")
    else:
        print("[FAIL: Requires Python >= 3.10]")
        all_passed = False

    # 2. Critical Runtime Libraries
    print("[*] Checking CV / ML / Telemetry Libraries ...", end=" ")
    try:
        import cv2
        import numpy as np
        import onnxruntime as ort
        import yaml as _yaml  # noqa: F401
        hw_mods = []
        for mod in ("pymavlink", "serial"):
            try:
                __import__(mod)
                hw_mods.append(mod)
            except ImportError:
                pass
        print(f"[OK] (OpenCV {cv2.__version__}, ORT {ort.__version__}, HW: {hw_mods or 'none'})")
    except ImportError as e:
        print(f"[FAIL: Missing module: {e}]")
        all_passed = False

    # 3. SAFETY GUARD: Unidirectional Advisory Verification across BOTH competition packages
    print("[*] Verifying Competition Safety Guard (0 FC Write Paths) ...", end=" ")
    workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    violations = []
    for pkg in ("isdc_core", "isdc_competition"):
        pkg_dir = os.path.join(workspace_root, pkg)
        if os.path.exists(pkg_dir):
            violations.extend(scan_directory_for_forbidden_patterns(pkg_dir))
    if not violations:
        print("[OK: 0 FC Write Paths in isdc_core/ & isdc_competition/]")
    else:
        print(f"[FAIL: {len(violations)} Safety Violations Detected!]")
        for v in violations[:5]:
            print(f"    - {v}")
        all_passed = False

    # 4. Storage Space Check (>= 2.0 GB for full-res stills/video logging)
    print("[*] Checking Storage Free Space for Flight Logging ...", end=" ")
    _, _, free = shutil.disk_usage(workspace_root)
    free_gb = free / (1024 ** 3)
    if free_gb >= 2.0:
        print(f"[OK: {free_gb:.2f} GB Available]")
    else:
        print(f"[WARN: Only {free_gb:.2f} GB free, logging may saturate]")

    # 5. Configuration Integrity + India LoRa Frequency Check
    print("[*] Checking Mission & Hardware Configurations ...", end=" ")
    req_configs = [
        "configs/requirements.yaml",
        "configs/runtime.yaml",
        "configs/thresholds.yaml",
        "configs/data.yaml",
        "configs/hardware.yaml",
        "configs/competition_advisory.yaml",
        "configs/autonomous_personal.yaml",
    ]
    missing = [c for c in req_configs if not os.path.exists(os.path.join(workspace_root, c))]
    if not missing:
        with open(os.path.join(workspace_root, "configs/hardware.yaml"), "r", encoding="utf-8") as hf:
            hw_cfg = yaml.safe_load(hf) or {}
        band = str(hw_cfg.get("esp_lora", {}).get("lora_band", ""))
        if "915" in band:
            print("[FAIL: 915 MHz LoRa is prohibited in India; use IN865 or 433 MHz]")
            all_passed = False
        else:
            print(f"[OK: All {len(req_configs)} Configs Present]")
    else:
        print(f"[FAIL: Missing configs: {missing}]")
        all_passed = False

    # 6. Optional Live Hardware Probe
    if check_hardware:
        from isdc_core.hardware.mavlink_reader import discover_mavlink_candidates
        from isdc_core.hardware.esp_bridge import discover_esp_serial_ports
        print(f"[*] MAVLink candidate endpoints: {discover_mavlink_candidates()}")
        print(f"[*] ESP serial candidate ports: {discover_esp_serial_ports()}")

    print("=" * 65)
    if all_passed:
        print("  STATUS: [PASS] PRE-FLIGHT CHECKS PASSED. READY FOR FLIGHT.")
        print("=" * 65)
        sys.exit(0)
    else:
        print("  STATUS: [FAIL] PRE-FLIGHT CHECKS FAILED. DO NOT FLY.")
        print("=" * 65)
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ISDC 2027 Pre-Flight Self-Check")
    parser.add_argument("--check-hardware", action="store_true", help="Also list discovered MAVLink & ESP ports")
    cli_args = parser.parse_args()
    run_preflight(check_hardware=cli_args.check_hardware)
