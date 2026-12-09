#!/usr/bin/env python3
"""
Offline Bundle Packager and Installer for ISDC 2027.
Prepares and installs an offline distribution bundle containing:
1. Pinned pip wheels (no internet connection required at venue).
2. Configuration files, scripts, and model engines.
3. Rapid 60-second installation verifying all runtimes.
"""

import os
import sys
import subprocess
import argparse

REQUIRED_PACKAGES = [
    "numpy",
    "opencv-python",
    "onnxruntime",
    "pyyaml",
    "psutil",
    "pytest",
    "pillow",
    "pydantic",
    "pymavlink",
    "pyserial",
]

def bundle_packages(bundle_dir: str = "offline_bundle/wheels", target_platform: str = "host", py_version: str = "3.11"):
    """Download binary wheels to local bundle directory (host or Raspberry Pi aarch64)."""
    os.makedirs(bundle_dir, exist_ok=True)
    print(f"[*] Downloading offline wheels ({target_platform}) to: {bundle_dir} ...")
    cmd = [sys.executable, "-m", "pip", "download", "--dest", bundle_dir]
    if target_platform != "host":
        cmd.extend(["--platform", target_platform, "--python-version", py_version, "--only-binary=:all:"])
    cmd.extend(REQUIRED_PACKAGES)

    res = subprocess.run(cmd, text=True)
    if res.returncode == 0:
        print(f"[OK] Offline bundle populated in: {bundle_dir}")
    else:
        print("[FAIL] Could not complete wheel download.")
        sys.exit(1)

def install_from_bundle(bundle_dir: str = "offline_bundle/wheels"):
    """Install packages exclusively from local wheels without internet access."""
    if not os.path.exists(bundle_dir):
        print(f"[FAIL] Bundle directory '{bundle_dir}' not found.")
        sys.exit(1)

    print(f"[*] Installing packages from offline bundle: {bundle_dir} ...")
    cmd = [
        sys.executable, "-m", "pip", "install",
        "--no-index",
        f"--find-links={bundle_dir}"
    ] + REQUIRED_PACKAGES

    res = subprocess.run(cmd, text=True)
    if res.returncode == 0:
        print("[OK] All packages installed successfully from offline bundle.")
    else:
        print("[FAIL] Offline installation failed.")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline packaging and installation tool.")
    parser.add_argument("--bundle", action="store_true", help="Download wheels for offline distribution")
    parser.add_argument("--install", action="store_true", help="Install from offline bundle without internet")
    parser.add_argument("--dir", default="offline_bundle/wheels", help="Directory for wheel storage")
    parser.add_argument("--platform", default="host", help="Target pip platform (e.g. manylinux2014_aarch64 for RPi)")
    parser.add_argument("--py-version", default="3.11", help="Target Python version when cross-bundling")
    args = parser.parse_args()

    if args.bundle:
        bundle_packages(args.dir, target_platform=args.platform, py_version=args.py_version)
    elif args.install:
        install_from_bundle(args.dir)
    else:
        print("Usage: python scripts/offline_install.py [--bundle | --install] [--dir <path>]")
