"""
Pilot Advisory HUD (Heads-Up Display) Overlay for ISDC 2027.
Renders non-intrusive advisory detection boxes, candidate thumbnails,
dual-camera PiP/split view, Pixhawk battery/GPS, ESP atmospheric/kill-switch
status, 30 cm drop reticle, and hard altitude warnings (25 ft ceiling).
Strict constraint: Advisory cues only. Zero control commands.
"""

from typing import List, Dict, Any, Optional
import time
import cv2
import numpy as np
from isdc_core.perception.runtime.interfaces import Candidate, FrameMetadata

class PilotHUD:
    """
    Renders the pilot advisory HUD with:
    1. Prominent AGL altitude indicator with progressive color warnings (disqualification ceiling at 25 ft).
    2. Candidate bounding boxes with confidence scores.
    3. Top-right target thumbnail chip queue.
    4. Link health, Pixhawk battery/GPS, ESP atmospheric & kill-switch readout.
    5. Optional dual-camera PiP/Split compositing and 30 cm drop-zone reticle.
    6. Advisory-only safety disclaimer.
    """

    def __init__(
        self,
        altitude_ceiling_ft: float = 25.0,
        altitude_warning_ft: float = 22.0,
        max_candidate_chips: int = 4,
        pip_scale: float = 0.28,
        show_drop_reticle: bool = False,
    ):
        self.altitude_ceiling_ft = altitude_ceiling_ft
        self.altitude_warning_ft = altitude_warning_ft
        self.max_candidate_chips = max_candidate_chips
        self.pip_scale = pip_scale
        self.show_drop_reticle = show_drop_reticle

    def _draw_drop_reticle(self, canvas: np.ndarray, metadata: FrameMetadata) -> None:
        """Draw a centered 30 cm approximate alignment ring on Nadir HUD."""
        h, w = canvas.shape[:2]
        cx, cy = w // 2, h // 2
        alt_m = max(0.5, metadata.agl_altitude_ft * 0.3048)
        fov_h = np.radians(max(10.0, min(160.0, getattr(metadata, "fov_h_deg", 66.0))))
        ground_w_m = 2.0 * alt_m * float(np.tan(fov_h / 2.0))
        px_per_m = float(w) / max(0.2, ground_w_m)
        radius_px = max(12, min(min(h, w) // 3, int(0.15 * px_per_m)))  # 0.30m diameter -> 0.15m radius
        cv2.circle(canvas, (cx, cy), radius_px, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (cx - 12, cy), (cx + 12, cy), (0, 255, 255), 1)
        cv2.line(canvas, (cx, cy - 12), (cx, cy + 12), (0, 255, 255), 1)
        cv2.putText(canvas, "30cm DROP", (cx - 38, cy + radius_px + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)

    def _draw_telemetry_badges(self, canvas: np.ndarray, metadata: FrameMetadata) -> None:
        """Draw Pixhawk battery/GPS and ESP LoRa status in bottom-right corner."""
        h, w = canvas.shape[:2]
        lines: List[str] = []
        if metadata.battery_voltage_v is not None:
            cells_str = f"{metadata.battery_cells}S " if metadata.battery_cells else ""
            pct_str = f" ({metadata.battery_remaining_pct}%)" if metadata.battery_remaining_pct is not None else ""
            lines.append(f"BAT {cells_str}{metadata.battery_voltage_v:.2f}V{pct_str}")
        if metadata.gps_lat is not None and metadata.gps_lon is not None:
            lines.append(f"GPS {metadata.gps_lat:.5f}, {metadata.gps_lon:.5f}")
        esp = metadata.esp_sensors or {}
        if esp:
            parts = []
            if "temp_c" in esp:
                parts.append(f"{esp['temp_c']:.1f}C")
            if "humidity_pct" in esp:
                parts.append(f"{esp['humidity_pct']:.0f}%RH")
            if "pressure_hpa" in esp:
                parts.append(f"{esp['pressure_hpa']:.0f}hPa")
            ks = esp.get("kill_switch_state", "UNK")
            parts.append(f"KILL:{ks}")
            lines.append("ESP " + " ".join(parts))
        if not lines:
            return

        panel_w = 270
        panel_h = 14 + 18 * len(lines)
        x1 = max(10, w - panel_w - 10)
        y1 = max(10, h - panel_h - 32)
        cv2.rectangle(canvas, (x1, y1), (x1 + panel_w, y1 + panel_h), (20, 20, 20), -1)
        cv2.rectangle(canvas, (x1, y1), (x1 + panel_w, y1 + panel_h), (90, 90, 90), 1)
        for i, txt in enumerate(lines):
            col = (0, 0, 255) if "TRIGGERED" in txt else (210, 230, 255)
            cv2.putText(canvas, txt, (x1 + 8, y1 + 18 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

    def render_dual(
        self,
        primary_frame: Optional[np.ndarray],
        secondary_frame: Optional[np.ndarray],
        candidates: List[Candidate],
        metadata: FrameMetadata,
        inference_latency_ms: float = 0.0,
        fps: float = 30.0,
        layout: str = "pip",
        show_drop_reticle: Optional[bool] = None,
    ) -> np.ndarray:
        """Composite primary Nadir HUD with optional secondary Forward FPV frame."""
        if primary_frame is None or primary_frame.size == 0:
            if secondary_frame is not None and secondary_frame.size > 0:
                return self.render(secondary_frame, [], metadata, inference_latency_ms, fps)
            return np.zeros((480, 640, 3), dtype=np.uint8)

        if layout == "fpv_only" and secondary_frame is not None and secondary_frame.size > 0:
            return self.render(secondary_frame, [], metadata, inference_latency_ms, fps)

        hud_primary = self.render(
            primary_frame, candidates, metadata, inference_latency_ms, fps,
            show_drop_reticle=show_drop_reticle,
        )

        if secondary_frame is None or secondary_frame.size == 0 or layout == "nadir_only":
            return hud_primary

        ph, pw = hud_primary.shape[:2]
        if layout == "split":
            sec_resized = cv2.resize(secondary_frame, (pw, ph))
            cv2.putText(sec_resized, "CAM1: FORWARD FPV (CADDX)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            return np.hstack([hud_primary, sec_resized])

        # Default: bottom-left Picture-in-Picture inset
        pip_w = max(120, int(pw * self.pip_scale))
        pip_h = max(90, int(ph * self.pip_scale))
        pip_img = cv2.resize(secondary_frame, (pip_w, pip_h))
        cv2.putText(pip_img, "FPV", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        x0, y0 = 12, max(95, ph - pip_h - 32)
        if y0 + pip_h <= ph and x0 + pip_w <= pw:
            hud_primary[y0:y0 + pip_h, x0:x0 + pip_w] = pip_img
            cv2.rectangle(hud_primary, (x0, y0), (x0 + pip_w, y0 + pip_h), (0, 255, 255), 1)
        return hud_primary

    def render(
        self,
        frame: np.ndarray,
        candidates: List[Candidate],
        metadata: FrameMetadata,
        inference_latency_ms: float = 0.0,
        fps: float = 30.0,
        show_drop_reticle: Optional[bool] = None,
    ) -> np.ndarray:
        if frame is None or frame.size == 0:
            return frame

        canvas = frame.copy()
        h, w = canvas.shape[:2]

        # 1. Advisory Watermark (Bottom Center)
        watermark = "ADVISORY ONLY | MANUAL PILOT CONTROL"
        cv2.putText(canvas, watermark, (w // 2 - 180, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

        # 2. System Telemetry (Top Left)
        alt = metadata.agl_altitude_ft
        cv2.rectangle(canvas, (10, 10), (220, 85), (20, 20, 20), -1)
        cv2.rectangle(canvas, (10, 10), (220, 85), (80, 80, 80), 1)

        fps_text = f"FPS: {fps:.1f} | Latency: {inference_latency_ms:.1f}ms"
        link_tag = getattr(metadata, "telemetry_source", "mock").upper()
        frame_text = f"Frame: #{metadata.frame_id} | {link_tag}"
        cv2.putText(canvas, fps_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, frame_text, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
        time_text = f"UTC: {metadata.timestamp_utc[-12:-1]}" if len(metadata.timestamp_utc) > 12 else metadata.timestamp_utc
        cv2.putText(canvas, time_text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1, cv2.LINE_AA)

        # 3. Altitude Indicator (Top Center - Critical for 25 ft Disqualification Limit)
        alt_str = f"ALTITUDE: {alt:.1f} FT AGL"
        alt_box_w = 280
        alt_box_x = w // 2 - alt_box_w // 2

        if alt >= self.altitude_ceiling_ft:
            # Flashing red emergency box
            box_color = (0, 0, 255)
            text_color = (255, 255, 255)
            alt_str += " [CEILING EXCEEDED!]"
        elif alt >= self.altitude_warning_ft:
            # Warning amber box
            box_color = (0, 140, 255)
            text_color = (0, 0, 0)
            alt_str += " [CEILING WARN]"
        else:
            # Safe dark green box
            box_color = (0, 100, 0)
            text_color = (200, 255, 200)

        cv2.rectangle(canvas, (alt_box_x, 10), (alt_box_x + alt_box_w, 48), box_color, -1)
        cv2.rectangle(canvas, (alt_box_x, 10), (alt_box_x + alt_box_w, 48), (255, 255, 255), 2)
        cv2.putText(canvas, alt_str, (alt_box_x + 12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 2, cv2.LINE_AA)

        # 4. Render Bounding Boxes for Candidates
        valid_candidates = [c for c in candidates if c.advisory_only][:self.max_candidate_chips]

        for idx, cand in enumerate(valid_candidates):
            x1, y1, x2, y2 = [int(v) for v in cand.box_xyxy]
            conf_pct = int(cand.confidence * 100)

            # Distinct color coding by target class
            lbl = cand.class_label.lower()
            if "cone" in lbl:
                box_c = (0, 140, 255) # Bright orange
            elif "yellow" in lbl:
                box_c = (0, 220, 255) # Bright yellow
            elif "blue" in lbl or "cyan" in lbl:
                box_c = (255, 200, 30) # Bright cyan/sky blue
            elif "nail" in lbl or "shaft" in lbl or "hardware" in lbl:
                box_c = (230, 80, 255) # Magenta for small hardware
            elif "camo" in lbl:
                box_c = (30, 220, 180) # Mint green/amber for 3D relief
            elif "chalk" in lbl or "zone" in lbl:
                box_c = (230, 230, 230) # White for ground survey zones
            elif cand.confidence > 0.70:
                box_c = (50, 255, 50) # Confirmed green
            else:
                box_c = (255, 200, 0)

            # Draw sleek corner brackets rather than heavy obscuring rectangle
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_c, 2)

            # Label badge
            label_text = f"#{idx+1} {cand.class_label} {conf_pct}%"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            badge_y1 = max(0, y1 - th - 6)
            cv2.rectangle(canvas, (x1, badge_y1), (x1 + tw + 8, y1), box_c, -1)
            cv2.putText(canvas, label_text, (x1 + 4, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

        # 5. Top-Right Target Candidate Chips Panel
        if valid_candidates:
            chip_size = 64
            panel_x = w - chip_size - 15
            start_y = 10

            for idx, cand in enumerate(valid_candidates):
                chip_y = start_y + idx * (chip_size + 10)
                if chip_y + chip_size > h - 40:
                    break

                if cand.crop_thumbnail is not None and cand.crop_thumbnail.size > 0:
                    thumb = cand.crop_thumbnail if cand.crop_thumbnail.shape[:2] == (chip_size, chip_size) else cv2.resize(cand.crop_thumbnail, (chip_size, chip_size))
                else:
                    cx1, cy1, cx2, cy2 = [int(v) for v in cand.box_xyxy]
                    crop = frame[max(0, cy1):min(h, cy2), max(0, cx1):min(w, cx2)]
                    thumb = cv2.resize(crop, (chip_size, chip_size)) if crop.size > 0 else None

                if thumb is not None:
                    canvas[chip_y:chip_y + chip_size, panel_x:panel_x + chip_size] = thumb
                    cv2.rectangle(canvas, (panel_x, chip_y), (panel_x + chip_size, chip_y + chip_size), (0, 255, 200), 1)
                    cv2.putText(canvas, f"#{idx+1}", (panel_x + 3, chip_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 200), 1, cv2.LINE_AA)

        use_reticle = self.show_drop_reticle if show_drop_reticle is None else show_drop_reticle
        if use_reticle and metadata.camera_role == "nadir":
            self._draw_drop_reticle(canvas, metadata)
        self._draw_telemetry_badges(canvas, metadata)

        return canvas
