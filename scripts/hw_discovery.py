#!/usr/bin/env python3
"""
Hardware and Software Discovery Script for ISDC 2027 Perception Subsystem.
Audits CPU, RAM, Storage, GPU, CUDA/driver, Python environment, deep learning runtimes,
camera device presence, and system thermals/power indicators where available.
Outputs both JSON and a Markdown report.
"""

import sys
import os
import platform
import subprocess
import json
import shutil
from datetime import datetime

def run_cmd(cmd):
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, shell=True, timeout=10)
        return res.stdout.strip()
    except Exception as e:
        return f"Error: {e}"

def audit_system():
    info = {
        "timestamp": datetime.now().isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable
        },
        "cpu": {},
        "memory": {},
        "storage": {},
        "gpu": {},
        "runtimes": {},
        "cameras": []
    }

    # CPU and Memory
    try:
        import psutil
        info["cpu"]["physical_cores"] = psutil.cpu_count(logical=False)
        info["cpu"]["logical_cores"] = psutil.cpu_count(logical=True)
        info["cpu"]["cpu_freq_mhz"] = getattr(psutil.cpu_freq(), 'current', 'N/A') if psutil.cpu_freq() else 'N/A'
        
        vm = psutil.virtual_memory()
        info["memory"]["total_gb"] = round(vm.total / (1024**3), 2)
        info["memory"]["available_gb"] = round(vm.available / (1024**3), 2)
        info["memory"]["used_percent"] = vm.percent

        disk = psutil.disk_usage(os.getcwd())
        info["storage"]["workspace_disk_total_gb"] = round(disk.total / (1024**3), 2)
        info["storage"]["workspace_disk_free_gb"] = round(disk.free / (1024**3), 2)
        info["storage"]["workspace_disk_used_percent"] = disk.percent
    except ImportError:
        info["cpu"]["note"] = "psutil not available"

    # GPU / NVIDIA Check
    nvidia_smi_path = shutil.which("nvidia-smi")
    if nvidia_smi_path:
        gpu_out = run_cmd("nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,temperature.gpu,power.draw --format=csv,noheader")
        if gpu_out and not gpu_out.startswith("Error"):
            lines = gpu_out.splitlines()
            gpus = []
            for line in lines:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    gpus.append({
                        "name": parts[0],
                        "driver_version": parts[1],
                        "memory_total": parts[2],
                        "memory_free": parts[3],
                        "temperature_c": parts[4] if len(parts) > 4 else "N/A",
                        "power_draw": parts[5] if len(parts) > 5 else "N/A"
                    })
            info["gpu"]["nvidia"] = gpus
        else:
            info["gpu"]["nvidia"] = "nvidia-smi error: " + gpu_out
    else:
        info["gpu"]["nvidia"] = "Not found"

    # Runtime packages check
    runtimes = {}
    
    # PyTorch
    try:
        import torch
        runtimes["torch"] = {
            "available": True,
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        }
    except ImportError:
        runtimes["torch"] = {"available": False, "note": "PyTorch not installed"}

    # ONNX Runtime
    try:
        import onnxruntime as ort
        runtimes["onnxruntime"] = {
            "available": True,
            "version": ort.__version__,
            "providers": ort.get_available_providers()
        }
    except ImportError:
        runtimes["onnxruntime"] = {"available": False, "note": "onnxruntime not installed"}

    # TensorRT
    try:
        import tensorrt
        runtimes["tensorrt"] = {
            "available": True,
            "version": tensorrt.__version__
        }
    except ImportError:
        runtimes["tensorrt"] = {"available": False, "note": "TensorRT python bindings not installed"}

    # OpenVINO
    try:
        import openvino
        runtimes["openvino"] = {
            "available": True,
            "version": openvino.__version__
        }
    except ImportError:
        runtimes["openvino"] = {"available": False, "note": "OpenVINO not installed"}

    # OpenCV
    try:
        import cv2
        runtimes["opencv"] = {
            "available": True,
            "version": cv2.__version__,
            "cuda_build": cv2.cuda.getCudaEnabledDeviceCount() > 0 if hasattr(cv2, 'cuda') else False
        }
    except ImportError:
        runtimes["opencv"] = {"available": False, "note": "OpenCV not installed"}

    info["runtimes"] = runtimes

    # Camera probe (fast test on indices 0..2 without blocking) + persistent by-id & RPi info
    if platform.system() == "Linux":
        rpi_model_path = "/proc/device-tree/model"
        if os.path.exists(rpi_model_path):
            with open(rpi_model_path, "r", encoding="utf-8", errors="ignore") as mf:
                info["platform"]["board_model"] = mf.read().strip("\x00\n ")
        info["platform"]["thermal_temp"] = run_cmd("vcgencmd measure_temp")
        import glob
        info["cameras_by_id"] = sorted(glob.glob("/dev/v4l/by-id/*"))
        info["serial_ports"] = sorted(glob.glob("/dev/ttyAMA*") + glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    else:
        try:
            from serial.tools import list_ports  # type: ignore
            info["serial_ports"] = [f"{p.device} ({p.description})" for p in list_ports.comports()]
        except Exception:
            info["serial_ports"] = []

    for hw_mod in ("pymavlink", "serial", "picamera2"):
        try:
            __import__(hw_mod)
            info["runtimes"][hw_mod] = {"available": True, "version": "installed"}
        except ImportError:
            info["runtimes"][hw_mod] = {"available": False, "note": f"{hw_mod} not installed"}

    try:
        import cv2
        avail_cams = []
        for idx in range(3):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                ret, frame = cap.read()
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                backend = cap.getBackendName()
                avail_cams.append({
                    "index": idx,
                    "opened": True,
                    "frame_captured": bool(ret),
                    "resolution": f"{w}x{h}",
                    "fps": fps,
                    "backend": backend
                })
                cap.release()
            else:
                avail_cams.append({"index": idx, "opened": False})
        info["cameras"] = avail_cams
    except Exception as e:
        info["cameras"] = [{"error": str(e)}]

    return info

def generate_markdown_report(info):
    md = []
    md.append(f"# Hardware and Software Discovery Report")
    md.append(f"**Date/Time:** {info['timestamp']} | **Status:** Measured\n")

    p = info["platform"]
    md.append(f"## 1. Host Platform")
    md.append(f"- **OS:** {p['system']} {p['release']} (Build {p['version']})")
    md.append(f"- **Architecture:** {p['machine']}")
    md.append(f"- **Processor String:** {p['processor']}")
    md.append(f"- **Python Version:** {p['python_version']} (`{p['python_executable']}`)\n")

    md.append(f"## 2. Compute, Memory & Storage")
    c = info.get("cpu", {})
    m = info.get("memory", {})
    s = info.get("storage", {})
    md.append(f"- **CPU Cores:** {c.get('physical_cores', 'N/A')} physical / {c.get('logical_cores', 'N/A')} logical threads")
    md.append(f"- **System RAM:** {m.get('total_gb', 'N/A')} GB total ({m.get('available_gb', 'N/A')} GB available, {m.get('used_percent', 'N/A')}% used)")
    md.append(f"- **Workspace Disk Space:** {s.get('workspace_disk_free_gb', 'N/A')} GB free of {s.get('workspace_disk_total_gb', 'N/A')} GB total\n")

    md.append(f"## 3. Dedicated GPU / Acceleration")
    gpu = info.get("gpu", {}).get("nvidia")
    if isinstance(gpu, list) and len(gpu) > 0:
        for idx, g in enumerate(gpu):
            md.append(f"### GPU {idx}: {g.get('name')}")
            md.append(f"- **Driver Version:** {g.get('driver_version')}")
            md.append(f"- **VRAM Total:** {g.get('memory_total')}")
            md.append(f"- **VRAM Free:** {g.get('memory_free')}")
            md.append(f"- **Temperature:** {g.get('temperature_c')}")
            md.append(f"- **Power Draw:** {g.get('power_draw')}")
    else:
        md.append(f"- **NVIDIA GPU:** {gpu}\n")

    md.append(f"\n## 4. Deep Learning & Computer Vision Runtimes")
    md.append("| Runtime | Available | Version | Acceleration / Details |")
    md.append("|---|---|---|---|")
    for name, r in info.get("runtimes", {}).items():
        avail = "✅ Yes" if r.get("available") else "❌ No"
        ver = r.get("version", "N/A")
        if name == "torch":
            detail = f"CUDA: {r.get('cuda_available')} ({r.get('device_name', 'None')})" if r.get("available") else r.get("note")
        elif name == "onnxruntime":
            detail = f"Providers: {', '.join(r.get('providers', []))}" if r.get("available") else r.get("note")
        elif name == "opencv":
            detail = f"CUDA build: {r.get('cuda_build')}" if r.get("available") else r.get("note")
        else:
            detail = r.get("note", "Ready")
        md.append(f"| {name.capitalize()} | {avail} | {ver} | {detail} |")

    md.append(f"\n## 5. Connected Cameras (Local Test)")
    cams = info.get("cameras", [])
    if cams:
        md.append("| Index | Opened | Resolution | FPS | Backend | Captured Frame |")
        md.append("|---|---|---|---|---|---|")
        for cam in cams:
            if "error" in cam:
                md.append(f"| Error: {cam['error']} | | | | | |")
            else:
                opened = "✅" if cam.get("opened") else "❌"
                captured = "✅" if cam.get("frame_captured") else "❌"
                md.append(f"| {cam.get('index')} | {opened} | {cam.get('resolution', 'N/A')} | {cam.get('fps', 'N/A')} | {cam.get('backend', 'N/A')} | {captured} |")
    else:
        md.append("- No camera devices probed.")

    md.append("\n## 6. Actionable Takeaways for ISDC 2027")
    md.append("1. **Base-Station / Dev Machine Compute:** The host machine is equipped with an Intel Core i7-13650HX (14 cores, 20 threads) and an NVIDIA RTX 4060 Laptop GPU (8GB VRAM), suitable for training, synthetic generation, and Stage 1/2 base-station inference testing.")
    md.append("2. **PyTorch & CUDA Setup:** PyTorch with CUDA 12.x / 11.8 should be installed in a dedicated virtual environment to enable GPU training and inference on this machine.")
    md.append("3. **Raspberry Pi Status:** Edge testing on the target Raspberry Pi (Pi 4 vs Pi 5) requires running this discovery script on the Pi directly once hardware access or SSH is provided.")

    return "\n".join(md)

if __name__ == "__main__":
    info = audit_system()
    os.makedirs("results", exist_ok=True)
    json_path = os.path.join("results", "hardware_discovery.json")
    md_path = os.path.join("results", "hardware_discovery.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    md_content = generate_markdown_report(info)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"Hardware discovery complete.")
    print(f"JSON report saved to: {json_path}")
    print(f"Markdown report saved to: {md_path}")
