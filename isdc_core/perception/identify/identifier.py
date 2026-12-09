"""
Stage 2 Identify and Confirm Module for ISDC 2027 Perception Subsystem.
Takes Stage 1 candidate bounding box crops, performs:
1. Geometric and photometric feature verification for known targets (cone, table, battery).
2. Open-vocabulary category matching for generic candidates (tools, sensor boxes, cubes).
3. Human-in-the-loop advisory confirmation interface (Pilot A / Spotter B review).
4. GPS estimation and structured observation tagging for the 15-minute post-flight report.
"""

from collections import deque
from typing import List, Dict, Any, Optional, Tuple
import cv2
import numpy as np
from isdc_core.perception.runtime.interfaces import Candidate, FrameMetadata

class CandidateIdentifier:
    """
    Stage 2 high-resolution crop identification and human-in-the-loop confirmation.
    Operates on full-resolution crops extracted from native stills.
    """

    def __init__(
        self,
        auto_confirm_threshold: float = 0.82,
        min_crop_resolution: int = 16,
        max_observations: int = 500,
    ):
        self.auto_confirm_threshold = auto_confirm_threshold
        self.min_crop_resolution = min_crop_resolution
        self.confirmed_observations: Any = deque(maxlen=max_observations)

    def verify_known_geometry(self, crop: np.ndarray, initial_label: str) -> Tuple[str, float, Dict[str, Any]]:
        """
        Specialist rule-based verification for known competition items:
        - 9-inch traffic cone: bright orange/yellow hue, vertical taper.
        - Solar-panel table: dark rectangular grid, dust layer.
        - AA battery: metallic cylinder, high aspect ratio (50x14mm ~ 3.5:1).
        """
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < self.min_crop_resolution:
            return (initial_label, 0.40, {"verification": "insufficient_crop_resolution"})

        h, w = crop.shape[:2]
        aspect_ratio = float(h) / float(w) if w > 0 else 1.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mean_hue = float(np.median(hsv[:, :, 0]))
        mean_sat = float(np.median(hsv[:, :, 1]))
        mean_val = float(np.median(hsv[:, :, 2]))

        # 1. 9-inch Traffic Cone Verification
        if (10 <= mean_hue <= 28 and mean_sat > 70) or "cone" in initial_label:
            # White reflective band has lower saturation compared to saturated orange
            mid_sat = float(np.mean(hsv[h // 3: 2 * h // 3, :, 1]))
            has_reflective_band = (mid_sat < mean_sat - 25) or (mid_sat < 75)
            if mean_sat > 140 and mean_val > 170:
                conf = 0.98
            elif has_reflective_band:
                conf = 0.95
            else:
                conf = 0.90
            return ("9_inch_traffic_cone", conf, {
                "verified_type": "traffic_cone",
                "aspect_ratio": round(aspect_ratio, 2),
                "has_reflective_band": bool(has_reflective_band)
            })

        # 2. Cyan / Royal Blue Tool or Canister Verification (require actual blue > red channel dominance)
        mean_b = float(np.median(crop[:, :, 0]))
        mean_r = float(np.median(crop[:, :, 2]))
        if ((80 <= mean_hue <= 135 and mean_sat >= 42) or "cyan" in initial_label or "blue" in initial_label) and mean_b > mean_r + 6.0:
            return ("cyan_blue_tool", 0.92, {
                "verified_type": "tool_or_sample_canister",
                "mean_hue": round(mean_hue, 1),
                "aspect_ratio": round(aspect_ratio, 2)
            })

        # 3. Yellow Hazard Marker Verification
        if (20 <= mean_hue <= 38 and mean_sat > 65 and mean_val > 110) or "yellow" in initial_label:
            return ("yellow_hazard_marker", 0.91, {
                "verified_type": "hazard_marker",
                "mean_hue": round(mean_hue, 1),
                "aspect_ratio": round(aspect_ratio, 2)
            })

        # 4. Small Hardware / Nail / Screwdriver / Hammer Shaft Verification (High Aspect Ratio)
        if aspect_ratio >= 2.2 or aspect_ratio <= 0.45 or "nail" in initial_label or "shaft" in initial_label:
            if max(w, h) <= 80:
                return ("small_hardware_nail_or_shaft", 0.88, {
                    "verified_type": "linear_hardware",
                    "aspect_ratio": round(aspect_ratio, 2),
                    "max_dimension_px": max(w, h)
                })

        # 5. Rectangular Toolkit / Instrument Box Verification
        if "toolkit" in initial_label or "box" in initial_label or (w >= 18 and h >= 14 and 1.1 <= aspect_ratio <= 2.2):
            return ("rectangular_toolkit_box", 0.86, {
                "verified_type": "toolkit_chassis",
                "aspect_ratio": round(aspect_ratio, 2)
            })

        # 6. Chalk Survey Ring / Ground Zone Verification
        if "chalk" in initial_label or "zone" in initial_label or (mean_sat < 55 and mean_val > 150):
            return ("chalk_survey_zone", 0.84, {
                "verified_type": "ground_survey_zone",
                "mean_value": round(mean_val, 1)
            })

        # 7. Camouflaged 3D Relief Object (Same Color as Soil)
        if "camo" in initial_label:
            return ("camouflaged_3d_object", 0.84, {
                "verified_type": "soil_blending_3d_relief",
                "aspect_ratio": round(aspect_ratio, 2)
            })

        # 8. Solar-Panel Table Verification (Large dark rectangular texture with low saturation)
        if (mean_val < 80 and mean_sat < 70 and w >= 28 and h >= 28):
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 40, 120)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 20, minLineLength=15, maxLineGap=5)
            has_grid = (lines is not None and len(lines) >= 4)
            conf = 0.90 if has_grid else 0.75
            return ("solar_panel_table", conf, {
                "verified_type": "solar_table",
                "grid_lines_detected": len(lines) if lines is not None else 0
            })

        # 9. AA Battery Verification (Aspect ratio ~ 3.0 to 4.0, small footprint)
        if 2.5 <= aspect_ratio <= 4.5 or 0.22 <= aspect_ratio <= 0.40:
            if max(w, h) <= 45: # Miniature target
                return ("aa_battery_sensor", 0.78, {
                    "verified_type": "battery",
                    "aspect_ratio": round(aspect_ratio, 2)
                })

        # Default fallback to initial label
        return (initial_label, 0.65, {"verification": "generic_anomaly"})

    def estimate_ground_gps(
        self,
        box_xyxy: Tuple[float, float, float, float],
        frame_shape: Tuple[int, int],
        metadata: FrameMetadata
    ) -> Optional[Tuple[float, float]]:
        """
        Estimates WGS 84 ground latitude/longitude of a target from nadir drone position,
        AGL altitude, camera FOV, and drone heading (yaw_deg).
        """
        if metadata.gps_lat is None or metadata.gps_lon is None:
            return None

        img_h, img_w = frame_shape[:2]
        if img_h <= 0 or img_w <= 0:
            return None

        cx = (box_xyxy[0] + box_xyxy[2]) / 2.0
        cy = (box_xyxy[1] + box_xyxy[3]) / 2.0

        # Normalized offset from optical principal point (-0.5 .. +0.5)
        norm_x = (cx - (img_w / 2.0)) / float(img_w)
        norm_y = (cy - (img_h / 2.0)) / float(img_h)

        # Altitude in meters and ground footprint from per-camera FOV
        alt_m = max(0.1, metadata.agl_altitude_ft * 0.3048)
        fov_h_rad = np.radians(max(5.0, min(170.0, getattr(metadata, "fov_h_deg", 66.0))))
        fov_v_rad = np.radians(max(5.0, min(170.0, getattr(metadata, "fov_v_deg", 41.0))))
        ground_width_m = 2.0 * alt_m * float(np.tan(fov_h_rad / 2.0))
        ground_height_m = 2.0 * alt_m * float(np.tan(fov_v_rad / 2.0))

        # Body-frame offsets (right = +X, forward = -image_Y)
        body_right_m = norm_x * ground_width_m
        body_forward_m = -norm_y * ground_height_m

        # Rotate body-frame offsets into North/East using yaw_deg (0 = North, 90 = East)
        yaw_rad = np.radians(getattr(metadata, "yaw_deg", 0.0))
        offset_north_m = body_forward_m * float(np.cos(yaw_rad)) - body_right_m * float(np.sin(yaw_rad))
        offset_east_m = body_forward_m * float(np.sin(yaw_rad)) + body_right_m * float(np.cos(yaw_rad))

        # Approx 1 deg latitude ~ 111,139 meters; 1 deg lon ~ 111,139 * cos(lat)
        lat_rad = np.radians(metadata.gps_lat)
        delta_lat = offset_north_m / 111139.0
        delta_lon = offset_east_m / (111139.0 * max(0.1, float(np.cos(lat_rad))))

        est_lat = round(metadata.gps_lat + delta_lat, 7)
        est_lon = round(metadata.gps_lon + delta_lon, 7)
        return (est_lat, est_lon)

    def identify_and_confirm(
        self,
        candidates: List[Candidate],
        full_frame: np.ndarray,
        metadata: FrameMetadata,
        operator_override: Optional[Dict[int, str]] = None
    ) -> List[Candidate]:
        """
        Executes Stage 2 identification on all candidates.
        Allows human-in-the-loop operator confirmation (Pilot A / Spotter B).
        """
        h, w = full_frame.shape[:2]
        operator_actions = operator_override or {}

        for idx, cand in enumerate(candidates):
            x1, y1, x2, y2 = [int(v) for v in cand.box_xyxy]
            crop = full_frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]

            # 1. Feature & Geometry Verification
            refined_label, refined_conf, verif_info = self.verify_known_geometry(crop, cand.class_label)
            cand.class_label = refined_label
            cand.confidence = float(np.clip((cand.confidence + refined_conf) / 2.0, 0.1, 0.98))
            cand.stage = "identify"
            cand.anomaly_cues.update(verif_info)

            # 2. Ground GPS Estimation
            cand.gps_estimate = self.estimate_ground_gps(cand.box_xyxy, (h, w), metadata)

            # 3. Advisory Confirmation State
            override_status = operator_actions.get(idx)
            if override_status == "CONFIRMED":
                cand.anomaly_cues["operator_status"] = "PILOT_CONFIRMED"
                cand.confidence = 0.99
            elif override_status == "REJECTED":
                cand.anomaly_cues["operator_status"] = "PILOT_REJECTED"
                cand.confidence = 0.05
            elif cand.confidence >= self.auto_confirm_threshold:
                cand.anomaly_cues["operator_status"] = "AUTO_CONFIRMED"
            else:
                cand.anomaly_cues["operator_status"] = "PENDING_PILOT_REVIEW"

            # 4. Log confirmed candidate for post-mission report
            if cand.anomaly_cues["operator_status"] in ["PILOT_CONFIRMED", "AUTO_CONFIRMED"]:
                self.confirmed_observations.append({
                    "frame_id": metadata.frame_id,
                    "timestamp": metadata.timestamp_utc,
                    "altitude_ft": metadata.agl_altitude_ft,
                    "target_type": cand.class_label,
                    "confidence": round(cand.confidence, 3),
                    "gps_estimate": cand.gps_estimate,
                    "bounding_box": cand.box_xyxy,
                    "operator_status": cand.anomaly_cues["operator_status"]
                })

        # Sort candidates so the highest-confidence verified targets appear first on Pilot HUD
        valid_candidates = [c for c in candidates if c.anomaly_cues.get("operator_status") != "PILOT_REJECTED"]
        valid_candidates.sort(
            key=lambda c: (
                round(c.confidence, 3),
                float(c.anomaly_cues.get("has_shadow", 0.0)),
                float(c.anomaly_cues.get("contrast_delta", 0.0)) * min(c.area, 500.0)
            ),
            reverse=True
        )
        return valid_candidates
