#!/usr/bin/env bash
# Idempotent Raspberry Pi 4B / 5 (Bookworm 64-bit) Setup Script for ISDC 2027
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "[*] Setting up ISDC 2027 workspace at: ${REPO_DIR}"

# 1. System packages for OpenCV, V4L2, Picamera2, and UART tools
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y python3-venv python3-pip python3-picamera2 python3-libcamera v4l-utils git
fi

# 2. Serial & Camera permissions
sudo usermod -aG dialout,video "$USER" || true

# 3. Create venv inheriting system picamera2/libcamera (PEP 668 compliant)
cd "${REPO_DIR}"
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --upgrade pip

# 4. Install dependencies (prefer offline bundle if present for zero-internet venue)
if [ -d "${REPO_DIR}/offline_bundle/wheels" ]; then
  echo "[*] Installing from offline wheel bundle..."
  python scripts/offline_install.py --install --dir "${REPO_DIR}/offline_bundle/wheels"
else
  echo "[*] Installing online packages (core + hardware + edge)..."
  pip install -e ".[hardware,edge,dev]"
fi

# 5. Install systemd service (Competition Advisory Mode ONLY)
if command -v systemctl >/dev/null 2>&1; then
  SERVICE_TMP="/tmp/isdc-advisory.service"
  sed "s|__REPO_DIR__|${REPO_DIR}|g; s|__USER__|${USER}|g" "${REPO_DIR}/deploy/isdc-advisory.service" > "${SERVICE_TMP}"
  sudo cp "${SERVICE_TMP}" /etc/systemd/system/isdc-advisory.service
  sudo systemctl daemon-reload
  echo "[*] Installed isdc-advisory.service (enable on drone with: sudo systemctl enable --now isdc-advisory)"
fi

echo "[OK] Setup complete. Run: python scripts/hw_discovery.py && python scripts/preflight.py"
