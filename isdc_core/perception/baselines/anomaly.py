"""
Stage 1 Dual-Stream Anomaly and Physical Geometry Detector for ISDC 2027.
Finds candidate objects on Mars-like terrain ("Sproscape") across low-quality drone imagery:
1. Stream A (Chromatic & Luminance Outliers): Saturated targets (orange cones, yellow markers, cyan/blue tools, chalk zones, instrument boxes).
2. Stream B (Camouflaged & Small 3D Objects): Color-agnostic detection for items sharing the same color
   as soil (small hammers, nails, toolkits, hardware) using CFAR adaptive shadow segmentation,
   solar azimuth dipole pairing, Top-Hat relief, and high-aspect linearity.
3. Optical Vignette Suppression: Rejects false alarms along curved fisheye borders.
"""

from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np
from isdc_core.perception.runtime.interfaces import BaseDetector, Candidate, FrameMetadata
from isdc_core.perception.runtime.quality import get_fisheye_mask, remove_analog_transmission_noise
from isdc_core.perception.runtime.tiler import non_max_suppression

class AnomalyCueDetector(BaseDetector):
    """
    Dual-stream anomaly and physical relief detector leveraging:
    - Total Euclidean Lab color distance from local terrain median
    - 3D solar cast-shadow pairing for camouflaged objects (same color as soil)
    - Structural edge linearity and high aspect ratio for miniature hardware (nails, hammer shafts)
    - Active optical field masking to suppress fisheye vignetting
    """

    def __init__(
        self,
        min_area: int = 12,
        max_area_ratio: float = 0.25,
        min_contrast_delta: float = 20.0,
        min_straight_edge_ratio: float = 0.20,
        sun_shadow_angle_deg: float = 45.0,
        enable_shadow_pairing: bool = True,
        enable_fisheye_mask: bool = True
    ):
        self.min_area = min_area
        self.max_area_ratio = max_area_ratio
        self.min_contrast_delta = min_contrast_delta
        self.min_straight_edge_ratio = min_straight_edge_ratio
        self.sun_shadow_angle_deg = sun_shadow_angle_deg
        self.enable_shadow_pairing = enable_shadow_pairing
        self.enable_fisheye_mask = enable_fisheye_mask

    def load(self, weights_path: str = "", device: str = "cpu") -> None:
        """Algorithmic detector; no external weights file required."""
        pass

    def detect(self, frame: np.ndarray, metadata: Optional[FrameMetadata] = None) -> List[Candidate]:
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        max_area = h * w * self.max_area_ratio

        # 1. Optical Active Field Masking (suppresses fisheye vignette borders)
        is_curved_vignette = False
        if self.enable_fisheye_mask:
            # Check corners for analog FPV fisheye vignetting
            corners = [frame[:25, :25], frame[:25, w-25:], frame[h-25:, :25], frame[h-25:, w-25:]]
            corner_means = [float(np.mean(c)) for c in corners]
            center_mean = float(np.mean(frame[h//4:3*h//4, w//4:3*w//4]))
            if any(cm < center_mean * 0.75 for cm in corner_means):
                is_curved_vignette = True

        already_denoised = bool(metadata and metadata.custom.get("already_denoised", False))
        if is_curved_vignette:
            mask = get_fisheye_mask(h, w, margin_ratio=0.08)
            denoised = frame if already_denoised else remove_analog_transmission_noise(frame)
        else:
            mask = np.zeros((h, w), dtype=np.uint8)
            margin = 4
            mask[margin:h-margin, margin:w-margin] = 255
            denoised = frame

        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
        gray = lab[:, :, 0]

        # 2. Local Terrain Background Statistics (strictly inside valid optical mask)
        valid_l = gray[mask > 0]
        valid_a = lab[mask > 0, 1]
        valid_b = lab[mask > 0, 2]

        if valid_l.size == 0:
            return []

        med_l = float(np.median(valid_l))
        std_l = float(np.std(valid_l))
        med_a = float(np.median(valid_a))
        med_b = float(np.median(valid_b))

        # Total Euclidean distance in Lab color space
        delta_color = np.sqrt(
            (gray.astype(np.float32) - med_l)**2 +
            (lab[:, :, 1].astype(np.float32) - med_a)**2 +
            (lab[:, :, 2].astype(np.float32) - med_b)**2
        )
        delta_color_norm = np.clip(delta_color, 0, 255).astype(np.uint8)
        delta_color_norm[mask == 0] = 0

        # MAD-robust saliency threshold suppresses flat Gaussian soil noise on empty frames
        blur_delta = cv2.GaussianBlur(delta_color_norm, (5, 5), 0)
        valid_deltas = blur_delta[mask > 0]
        med_delta = float(np.median(valid_deltas))
        mad_delta = float(np.median(np.abs(valid_deltas.astype(np.float32) - med_delta)))
        mad_floor = med_delta + 3.0 * 1.4826 * mad_delta
        thresh_otsu, _ = cv2.threshold(valid_deltas, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh_saliency = max(self.min_contrast_delta, mad_floor, float(thresh_otsu))
        general_contrast_mask = ((blur_delta >= thresh_saliency) & (mask > 0)).astype(np.uint8) * 255

        # Morphological Top-Hat / Black-Hat relief boosts tiny (<32px) & soil-blending objects
        k_relief = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_relief)
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_relief)
        relief_map = cv2.max(tophat, blackhat)
        relief_valid = relief_map[mask > 0]
        relief_thresh = max(24.0, float(np.median(relief_valid)) + 3.5 * 1.4826 * float(np.median(np.abs(relief_valid.astype(np.float32) - float(np.median(relief_valid))))))
        relief_mask = ((relief_map >= relief_thresh) & (mask > 0)).astype(np.uint8) * 255

        # ==========================================
        # STREAM B: Camouflaged 3D Relief & Shadows
        # (For objects matching the exact color of soil)
        # ==========================================
        # CFAR Adaptive Shadow Segmentation: L < med_l - 2.2 * std_l
        shadow_thresh = max(10.0, med_l - 2.2 * std_l)
        shadow_binary = ((gray < shadow_thresh) & (mask > 0)).astype(np.uint8) * 255
        shadow_binary = cv2.morphologyEx(shadow_binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))

        # Suppress large central quadcopter drone shadow (> 2200 px in nadir view)
        cnts_sh, _ = cv2.findContours(shadow_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean_shadow = np.zeros_like(shadow_binary)
        for c_sh in cnts_sh:
            a_sh = cv2.contourArea(c_sh)
            if 6 <= a_sh <= 2200:
                cv2.drawContours(clean_shadow, [c_sh], -1, 255, -1)

        # Dynamic Solar Azimuth Dipole Pairing (reads metadata sun_angle_deg when present)
        sun_angle = float(metadata.custom.get("sun_angle_deg", self.sun_shadow_angle_deg)) if metadata else self.sun_shadow_angle_deg
        rad_sun = np.radians(sun_angle)
        s_dx = int(np.cos(rad_sun) * 7)
        s_dy = int(-np.sin(rad_sun) * 7)

        k_pair = np.zeros((19, 19), dtype=np.uint8)
        cv2.line(k_pair, (9, 9), (max(0, min(18, 9 - s_dx)), max(0, min(18, 9 - s_dy))), 1, 3)
        if not (metadata and "sun_angle_deg" in metadata.custom):
            # Bidirectional pairing when exact solar azimuth is unknown
            cv2.line(k_pair, (9, 9), (max(0, min(18, 9 + s_dx)), max(0, min(18, 9 + s_dy))), 1, 3)
        camo_elevated_roi = cv2.dilate(clean_shadow, k_pair)
        camo_relief = cv2.bitwise_and(camo_elevated_roi, (gray >= shadow_thresh).astype(np.uint8) * 255) & mask
        camo_relief = cv2.bitwise_or(camo_relief, relief_mask)

        # Specific target color masks (cyan, yellow, blue, white)
        # Note: Yellow range starts at Hue 28 (pure yellow is 30) to prevent false-triggering
        # on reddish-orange laterite soil (Hue 18-25).
        yellow_mask = cv2.inRange(hsv, np.array([28, 65, 110]), np.array([45, 255, 255])) & mask
        blue_mask = cv2.inRange(hsv, np.array([80, 55, 55]), np.array([135, 255, 255])) & mask
        white_mask = cv2.inRange(hsv, np.array([0, 0, 150]), np.array([180, 60, 255])) & mask

        # Extract large chalk survey rings (survey circles, landing zones)
        # We do NOT include large enclosing rings directly into combined_binary because doing so merges
        # the entire arena perimeter and swallows all targets inside the ring into a single >76k px contour.
        cnts_w, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        small_white_mask = np.zeros_like(white_mask)
        chalk_rings: List[Tuple[float, float, float, Tuple[int, int, int, int]]] = []
        for cw in cnts_w:
            area_w = cv2.contourArea(cw)
            bx, by, bw, bh = cv2.boundingRect(cw)
            if area_w > 1200 or (bw > 100 and bh > 100):
                (cx, cy), r = cv2.minEnclosingCircle(cw)
                chalk_rings.append((float(cx), float(cy), float(r), (bx, by, bw, bh)))
            else:
                cv2.drawContours(small_white_mask, [cw], -1, 255, -1)

        # Combined candidate mask
        combined_binary = cv2.bitwise_or(general_contrast_mask, camo_relief)
        combined_binary = cv2.bitwise_or(combined_binary, yellow_mask)
        combined_binary = cv2.bitwise_or(combined_binary, blue_mask)
        combined_binary = cv2.bitwise_or(combined_binary, small_white_mask)

        # Morphological clean up (2x2 preserves tiny <32px hardware & nails)
        k_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(combined_binary, cv2.MORPH_OPEN, k_clean)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

        # 4. Find connected components / contours
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates: List[Candidate] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > max_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)

            # Check boundary margin: reject if touching mask edge
            if is_curved_vignette:
                if mask[y, x] == 0 or mask[y + bh - 1, x + bw - 1] == 0:
                    continue
                if mask[y, x + bw - 1] == 0 or mask[y + bh - 1, x] == 0:
                    continue

            perimeter = cv2.arcLength(cnt, True)
            if perimeter <= 0:
                continue

            approx = cv2.approxPolyDP(cnt, 0.04 * perimeter, True)
            num_vertices = len(approx)
            circularity = (4.0 * np.pi * area) / (perimeter * perimeter)
            bbox_area = float(bw * bh)
            rectangularity = area / bbox_area if bbox_area > 0 else 0.0
            aspect = max(bw, bh) / max(1.0, min(bw, bh))

            # Crop statistics
            crop_contrast = float(np.mean(delta_color_norm[y:y+bh, x:x+bw]))
            crop_bgr = denoised[y:y+bh, x:x+bw]
            crop_hsv = hsv[y:y+bh, x:x+bw]
            mean_b = float(np.median(crop_bgr[:, :, 0]))
            mean_r = float(np.median(crop_bgr[:, :, 2]))
            mean_hue = float(np.median(crop_hsv[:, :, 0]))
            mean_sat = float(np.median(crop_hsv[:, :, 1]))
            mean_val = float(np.median(crop_hsv[:, :, 2]))

            # Check shadow connection in solar direction (or inverse when sun angle unspecified)
            sh_x1 = max(0, min(w - 1, x - abs(s_dx) - 6))
            sh_x2 = max(0, min(w, x + bw + abs(s_dx) + 8))
            sh_y1 = max(0, min(h - 1, y - abs(s_dy) - 6))
            sh_y2 = max(0, min(h, y + bh + abs(s_dy) + 8))

            has_paired_shadow = False
            if sh_x2 > sh_x1 and sh_y2 > sh_y1:
                sh_roi = clean_shadow[sh_y1:sh_y2, sh_x1:sh_x2]
                if np.sum(sh_roi > 0) >= 3:
                    has_paired_shadow = True

            # Spatial association with detected chalk survey rings
            is_inside_chalk_ring = False
            for cr_x, cr_y, cr_r, _ in chalk_rings:
                if np.hypot((x + bw / 2.0) - cr_x, (y + bh / 2.0) - cr_y) <= cr_r * 0.95:
                    is_inside_chalk_ring = True
                    break

            # Target Classification & Physical Validation
            # Require actual blue dominance (mean_b > mean_r + 8) for cyan_blue_tool to prevent rock-shadow FPs
            is_geometric = (3 <= num_vertices <= 8 and (rectangularity > 0.45 or circularity > 0.50))
            is_strong_color = crop_contrast > max(self.min_contrast_delta, 24.0)
            is_cone = (8 <= mean_hue <= 28 and (mean_sat > 35 or mean_val > 140) and (has_paired_shadow or (is_inside_chalk_ring and area >= 80) or bh > bw * 1.05 or is_geometric or mean_sat > 60))
            is_yellow = (28 <= mean_hue <= 45 and mean_sat > 38 and mean_val > 110)
            is_blue_cyan = (75 <= mean_hue <= 135 and mean_sat >= 28 and mean_b > mean_r + 8.0)
            is_elongated_hardware = (aspect >= 2.2 and (has_paired_shadow or crop_contrast > 18.0))
            is_toolkit_box = (rectangularity > 0.55 and (has_paired_shadow or is_geometric) and num_vertices in [4, 5, 6] and area >= 50)
            is_chalk_zone = (mean_sat < 55 and mean_val > 150 and (circularity > 0.35 or aspect < 1.6))
            is_camo_3d = (has_paired_shadow and (rectangularity > 0.40 or aspect > 1.8))

            if not (is_cone or is_yellow or is_blue_cyan or is_elongated_hardware or is_toolkit_box or is_chalk_zone or is_camo_3d or is_strong_color or is_geometric or is_inside_chalk_ring):
                continue

            # Confidence synthesis (elevated 3D shadow pairing and chalk-ring spatial prior)
            conf = float(np.clip((crop_contrast / 100.0) * 0.45 + rectangularity * 0.30 + (0.25 if has_paired_shadow else 0.0), 0.50, 0.98))

            if is_cone:
                label = "orange_traffic_cone"
                if mean_sat > 140 and mean_val > 175:
                    conf = 0.99
                elif has_paired_shadow and is_inside_chalk_ring:
                    conf = 0.98
                elif has_paired_shadow or (mean_sat > 75 and mean_val > 160):
                    conf = 0.95
                elif is_inside_chalk_ring and area >= 80:
                    conf = 0.93
                elif is_inside_chalk_ring or mean_sat > 50:
                    conf = 0.85
                else:
                    conf = 0.65
            elif is_yellow:
                label = "yellow_hazard_marker"
                conf = 0.94 if (has_paired_shadow or is_inside_chalk_ring) else 0.75
            elif is_blue_cyan:
                label = "cyan_blue_tool"
                conf = 0.94 if (has_paired_shadow or is_inside_chalk_ring) else 0.76
            elif is_elongated_hardware:
                label = "small_hardware_nail_or_shaft"
                conf = 0.88 if has_paired_shadow else 0.72
            elif is_toolkit_box:
                label = "rectangular_toolkit_box"
                if has_paired_shadow and is_inside_chalk_ring:
                    conf = 0.95
                elif has_paired_shadow:
                    conf = 0.90
                else:
                    conf = 0.70
            elif is_chalk_zone:
                label = "chalk_survey_zone"
                conf = max(conf, 0.80)
            elif is_camo_3d:
                label = "camouflaged_3d_object"
                conf = 0.92 if is_inside_chalk_ring else 0.84
            else:
                label = "anomaly_candidate"

            candidate = Candidate(
                box_xyxy=(float(x), float(y), float(x + bw), float(y + bh)),
                confidence=conf,
                stage="search",
                class_label=label,
                quality_score=1.0,
                anomaly_cues={
                    "contrast_delta": float(crop_contrast),
                    "rectangularity": float(rectangularity),
                    "circularity": float(circularity),
                    "aspect_ratio": float(aspect),
                    "vertices": float(num_vertices),
                    "has_shadow": 1.0 if has_paired_shadow else 0.0,
                    "is_cone": 1.0 if (is_cone or "cone" in label) else 0.0,
                    "inside_chalk_ring": 1.0 if is_inside_chalk_ring else 0.0
                },
                advisory_only=True
            )
            candidates.append(candidate)

        # Also emit detected large survey circles as context candidates
        for cr_x, cr_y, cr_r, (rbx, rby, rbw, rbh) in chalk_rings:
            candidates.append(
                Candidate(
                    box_xyxy=(float(rbx), float(rby), float(rbx + rbw), float(rby + rbh)),
                    confidence=0.88,
                    stage="search",
                    class_label="chalk_survey_zone",
                    quality_score=1.0,
                    anomaly_cues={
                        "contrast_delta": 40.0,
                        "rectangularity": 0.50,
                        "circularity": 0.85,
                        "aspect_ratio": float(rbw) / max(1.0, float(rbh)),
                        "vertices": 8.0,
                        "has_shadow": 0.0,
                        "is_cone": 0.0,
                        "inside_chalk_ring": 0.0
                    },
                    advisory_only=True
                )
            )

        # Deduplicate overlapping candidate boxes via Non-Maximum Suppression
        deduped = non_max_suppression(candidates, iou_threshold=0.35)
        # Sort by confidence descending, then by shadow pairing, then by saliency energy
        deduped.sort(
            key=lambda c: (
                round(c.confidence, 3),
                float(c.anomaly_cues.get("has_shadow", 0.0)),
                float(c.anomaly_cues.get("contrast_delta", 0.0)) * min(c.area, 500.0)
            ),
            reverse=True
        )
        return deduped[:20]
