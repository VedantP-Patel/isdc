"""
50m Vicinity Survey Radar Map Renderer for ISDC 2027 Technology Mission.
Plots WGS 84 target coordinates relative to the launch/solar site in local meters
onto a clean PNG ready for the 15-minute soft-copy presentation.
"""

from typing import Any, Dict, List, Optional, Tuple
import math
import os
import cv2
import numpy as np


def wgs84_to_local_meters(
    lat: float,
    lon: float,
    origin_lat: float,
    origin_lon: float,
) -> Tuple[float, float]:
    """Convert WGS 84 (lat, lon) to local (east_m, north_m) relative to origin."""
    north_m = (lat - origin_lat) * 111139.0
    east_m = (lon - origin_lon) * (111139.0 * max(0.1, math.cos(math.radians(origin_lat))))
    return round(east_m, 2), round(north_m, 2)


def render_vicinity_map(
    targets: List[Dict[str, Any]],
    origin_lat: float,
    origin_lon: float,
    out_path: str,
    radius_m: float = 50.0,
    size_px: int = 720,
) -> Optional[str]:
    """Render a 50m radar scatter map of detected targets and return saved PNG path."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    canvas = np.full((size_px, size_px, 3), 24, dtype=np.uint8)
    cx = cy = size_px // 2
    max_r_px = int(size_px * 0.42)
    scale = max_r_px / max(1.0, radius_m)

    # Radar range rings (10m, 25m, 50m)
    for r_m in (10.0, 25.0, radius_m):
        if r_m <= radius_m:
            r_px = int(r_m * scale)
            cv2.circle(canvas, (cx, cy), r_px, (65, 80, 65), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{int(r_m)}m", (cx + 4, cy - r_px + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 170, 130), 1, cv2.LINE_AA)

    # Crosshair axes
    cv2.line(canvas, (cx - max_r_px, cy), (cx + max_r_px, cy), (50, 50, 50), 1)
    cv2.line(canvas, (cx, cy - max_r_px), (cx, cy + max_r_px), (50, 50, 50), 1)
    cv2.putText(canvas, "N", (cx - 6, cy - max_r_px - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 255), 2)
    cv2.putText(canvas, f"ISDC 2027 - {int(radius_m)}m Vicinity Survey Map", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 240, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Origin WGS84: {origin_lat:.6f}, {origin_lon:.6f}", (18, size_px - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 180, 200), 1, cv2.LINE_AA)

    # Origin marker (Solar panel / Launch origin)
    cv2.drawMarker(canvas, (cx, cy), (0, 255, 255), cv2.MARKER_DIAMOND, 14, 2)

    plotted = 0
    for idx, t in enumerate(targets[:25], start=1):
        gps = t.get("gps_wgs84") or t.get("gps_estimate")
        if not gps or len(gps) < 2 or gps[0] is None or gps[1] is None:
            continue
        east_m, north_m = wgs84_to_local_meters(float(gps[0]), float(gps[1]), origin_lat, origin_lon)
        px = int(cx + east_m * scale)
        py = int(cy - north_m * scale)
        px = max(20, min(size_px - 20, px))
        py = max(45, min(size_px - 35, py))

        cv2.circle(canvas, (px, py), 6, (0, 165, 255), -1)
        cv2.circle(canvas, (px, py), 8, (255, 255, 255), 1)
        lbl = str(t.get("label", "target"))[:18]
        cv2.putText(canvas, f"#{idx} {lbl}", (px + 10, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 240, 200), 1, cv2.LINE_AA)
        plotted += 1

    cv2.putText(canvas, f"Targets Plotted: {plotted}", (size_px - 185, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 200), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)
    return out_path
