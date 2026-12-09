"""
Synthetic Mars Terrain and Object Composite Generator for ISDC 2027.
Generates realistic Mars-like terrain ("Sproscape") with craters, rocks,
and shadows, and composites diverse target objects at calibrated GSD pixel footprints.
Outputs images, YOLO-format labels, and metadata sidecars.
Strict Rule: Synthetic data is strictly for training supplementation and never leaks into test sets.
"""

import os
import json
import random
import math
from typing import List, Tuple, Dict, Any
import cv2
import numpy as np

# Ground Sample Distance table at nadir (mm per pixel) for 12MP sensor
# 10 ft: 0.90 mm/px, 15 ft: 1.35 mm/px, 20 ft: 1.80 mm/px, 25 ft: 2.25 mm/px
GSD_BY_ALTITUDE = {
    10.0: 0.90,
    15.0: 1.35,
    20.0: 1.80,
    25.0: 2.25
}

CLASS_MAP = {
    "traffic_cone": 0,
    "tool_hammer": 1,
    "tool_wrench": 2,
    "instrument_box": 3,
    "sensor_cube": 4,
    "solar_table": 5,
    "aa_battery": 6,
    "soil_blending_object": 7
}

class MarsSyntheticGenerator:
    """Generates synthetic red-soil drone imagery with physically scaled object composites."""

    def __init__(self, output_dir: str = "data/synthetic"):
        self.output_dir = output_dir
        self.images_dir = os.path.join(output_dir, "images")
        self.labels_dir = os.path.join(output_dir, "labels")
        self.metadata_dir = os.path.join(output_dir, "metadata")
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.labels_dir, exist_ok=True)
        os.makedirs(self.metadata_dir, exist_ok=True)

    def generate_terrain_background(self, width: int = 640, height: int = 640, sun_angle_deg: float = 45.0) -> np.ndarray:
        """Synthesize Mars soil with craters, rock texture, and sunlight illumination."""
        # Base Mars reddish-brown soil in BGR: B: 30-45, G: 50-70, R: 130-165
        base_b = random.randint(30, 45)
        base_g = random.randint(50, 70)
        base_r = random.randint(130, 165)

        bg = np.zeros((height, width, 3), dtype=np.uint8)
        bg[:, :, 0] = base_b
        bg[:, :, 1] = base_g
        bg[:, :, 2] = base_r

        # Multi-scale Perlin-like texture noise
        noise_coarse = cv2.resize(np.random.normal(0, 15, (height // 8, width // 8, 3)), (width, height))
        noise_fine = np.random.normal(0, 8, (height, width, 3))
        bg = np.clip(bg.astype(np.float32) + noise_coarse + noise_fine, 0, 255).astype(np.uint8)

        # Draw 1-3 craters with lit rim and shadowed bowl
        num_craters = random.randint(1, 3)
        rad_sun = math.radians(sun_angle_deg)
        dx = int(math.cos(rad_sun) * 8)
        dy = int(math.sin(rad_sun) * 8)

        for _ in range(num_craters):
            cx = random.randint(60, width - 60)
            cy = random.randint(60, height - 60)
            radius = random.randint(25, 70)

            # Shadow bowl
            cv2.circle(bg, (cx - dx, cy - dy), radius, (int(base_b * 0.6), int(base_g * 0.6), int(base_r * 0.6)), -1)
            # Lit rim
            cv2.ellipse(bg, (cx + dx, cy + dy), (radius, radius), 0, 0, 360, (min(255, int(base_b * 1.3)), min(255, int(base_g * 1.3)), min(255, int(base_r * 1.3))), 3)

        # Draw scattered natural basalt rocks (irregular dark blobs with directional shadow)
        num_rocks = random.randint(8, 25)
        for _ in range(num_rocks):
            rx = random.randint(20, width - 20)
            ry = random.randint(20, height - 20)
            r_size = random.randint(4, 18)
            # Rock shadow
            cv2.circle(bg, (rx - dx // 2, ry - dy // 2), r_size + 2, (15, 25, 50), -1)
            # Rock body
            cv2.circle(bg, (rx, ry), r_size, (random.randint(40, 70), random.randint(45, 75), random.randint(50, 80)), -1)

        # Smooth slightly
        bg = cv2.GaussianBlur(bg, (3, 3), 0)
        return bg

    def _draw_cone(self, img: np.ndarray, cx: int, cy: int, size_px: int, sun_dx: int, sun_dy: int) -> Tuple[int, int, int, int]:
        h = max(12, size_px)
        w = max(10, int(size_px * 0.8))
        # Shadow
        cv2.ellipse(img, (cx - sun_dx, cy - sun_dy), (w // 2, h // 2), 0, 0, 360, (20, 25, 40), -1)
        # Orange Cone Body (BGR: 10, 110, 240)
        pts = np.array([[cx, cy - h // 2], [cx - w // 2, cy + h // 2], [cx + w // 2, cy + h // 2]], np.int32)
        cv2.fillPoly(img, [pts], (15, 115, 245))
        # White reflective band
        band_y = cy
        cv2.line(img, (cx - w // 4, band_y), (cx + w // 4, band_y), (220, 220, 220), max(2, h // 8))
        return (cx - w // 2, cy - h // 2, w, h)

    def _draw_tool_hammer(self, img: np.ndarray, cx: int, cy: int, size_px: int, sun_dx: int, sun_dy: int) -> Tuple[int, int, int, int]:
        # Hammer: handle (wood/black) + metal head
        length = max(14, size_px)
        width = max(6, length // 3)
        # Shadow
        cv2.rectangle(img, (cx - sun_dx - 2, cy - sun_dy - length // 2), (cx - sun_dx + 2, cy - sun_dy + length // 2), (20, 25, 40), -1)
        # Handle
        cv2.rectangle(img, (cx - 2, cy - length // 2), (cx + 2, cy + length // 2), (30, 45, 90), -1)
        # Metal head
        cv2.rectangle(img, (cx - width // 2, cy - length // 2), (cx + width // 2, cy - length // 2 + 5), (170, 175, 180), -1)
        return (cx - width // 2, cy - length // 2, width, length)

    def _draw_instrument_box(self, img: np.ndarray, cx: int, cy: int, size_px: int, sun_dx: int, sun_dy: int) -> Tuple[int, int, int, int]:
        w = max(12, size_px)
        h = max(10, int(size_px * 0.75))
        # Shadow
        cv2.rectangle(img, (cx - w // 2 - sun_dx, cy - h // 2 - sun_dy), (cx + w // 2 - sun_dx, cy + h // 2 - sun_dy), (20, 25, 40), -1)
        # Aluminum box
        cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), (185, 190, 195), -1)
        # Screws at 4 corners
        for sx in [cx - w // 2 + 2, cx + w // 2 - 2]:
            for sy in [cy - h // 2 + 2, cy + h // 2 - 2]:
                cv2.circle(img, (sx, sy), 1, (60, 60, 60), -1)
        return (cx - w // 2, cy - h // 2, w, h)

    def _draw_sensor_cube(self, img: np.ndarray, cx: int, cy: int, size_px: int, sun_dx: int, sun_dy: int) -> Tuple[int, int, int, int]:
        w = max(10, size_px)
        h = w
        # Shadow
        cv2.rectangle(img, (cx - w // 2 - sun_dx, cy - h // 2 - sun_dy), (cx + w // 2 - sun_dx, cy + h // 2 - sun_dy), (20, 25, 40), -1)
        # Yellow plastic cube (BGR: 20, 210, 230)
        cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), (20, 210, 230), -1)
        return (cx - w // 2, cy - h // 2, w, h)

    def _draw_aa_battery(self, img: np.ndarray, cx: int, cy: int, size_px: int, sun_dx: int, sun_dy: int) -> Tuple[int, int, int, int]:
        # AA battery: 50mm length x 14mm diameter
        length = max(10, size_px)
        dia = max(4, int(length * 0.28))
        # Shadow
        cv2.rectangle(img, (cx - dia // 2 - sun_dx, cy - length // 2 - sun_dy), (cx + dia // 2 - sun_dx, cy + length // 2 - sun_dy), (20, 25, 40), -1)
        # Battery body (Copper/Black)
        cv2.rectangle(img, (cx - dia // 2, cy - length // 2), (cx + dia // 2, cy + length // 2), (20, 60, 180), -1)
        # Silver terminal
        cv2.circle(img, (cx, cy - length // 2), dia // 3, (210, 210, 210), -1)
        return (cx - dia // 2, cy - length // 2, dia, length)

    def _draw_solar_table(self, img: np.ndarray, cx: int, cy: int, size_px: int, sun_dx: int, sun_dy: int) -> Tuple[int, int, int, int]:
        w = max(35, min(size_px, 180))
        h = w
        ih, iw = img.shape[:2]
        # Large elevated shadow
        cv2.rectangle(img, (cx - w // 2 - sun_dx * 2, cy - h // 2 - sun_dy * 2), (cx + w // 2 - sun_dx * 2, cy + h // 2 - sun_dy * 2), (15, 20, 35), -1)
        # Dark blue/black solar flex panel
        cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), (70, 40, 25), -1)
        # Solar cell grid lines
        grid_step = max(6, w // 4)
        for gx in range(cx - w // 2 + grid_step, cx + w // 2, grid_step):
            cv2.line(img, (gx, cy - h // 2), (gx, cy + h // 2), (140, 110, 90), 1)
        for gy in range(cy - h // 2 + grid_step, cy + h // 2, grid_step):
            cv2.line(img, (cx - w // 2, gy), (cx + w // 2, gy), (140, 110, 90), 1)
        # Reddish dust layer on table surface
        y1, y2 = max(0, cy - h // 2), min(ih, cy + h // 2)
        x1, x2 = max(0, cx - w // 2), min(iw, cx + w // 2)
        patch = img[y1:y2, x1:x2]
        if patch.size > 0:
            dust = np.random.normal(0, 10, patch.shape).astype(np.int16)
            img[y1:y2, x1:x2] = np.clip(patch.astype(np.int16) + dust, 0, 255).astype(np.uint8)
        return (cx - w // 2, cy - h // 2, w, h)

    def _draw_soil_blending_object(self, img: np.ndarray, cx: int, cy: int, size_px: int, sun_dx: int, sun_dy: int) -> Tuple[int, int, int, int]:
        # Red brick / cardboard (closely matches soil color, but has straight edges)
        w = max(12, size_px)
        h = max(8, int(size_px * 0.6))
        # Subtle shadow
        cv2.rectangle(img, (cx - w // 2 - sun_dx, cy - h // 2 - sun_dy), (cx + w // 2 - sun_dx, cy + h // 2 - sun_dy), (25, 30, 50), -1)
        # Terra cotta / brick chunk (BGR: 45, 65, 150)
        cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), (45, 65, 150), -1)
        return (cx - w // 2, cy - h // 2, w, h)

    def generate_sample(self, sample_idx: int, altitude_ft: float = 15.0, width: int = 640, height: int = 640) -> Dict[str, Any]:
        """Generates one fully annotated training sample."""
        gsd_mm = GSD_BY_ALTITUDE.get(altitude_ft, 1.35)
        sun_angle = random.uniform(20.0, 70.0)
        img = self.generate_terrain_background(width, height, sun_angle_deg=sun_angle)

        rad_sun = math.radians(sun_angle)
        sun_dx = int(math.cos(rad_sun) * 6)
        sun_dy = int(math.sin(rad_sun) * 6)

        # Object physical sizes in mm
        # Cone: 250mm, Hammer: 280mm, Instrument Box: 140mm, Sensor Cube: 80mm, AA Battery: 50mm, Solar Table: 800mm, Brick: 180mm
        available_drawers = [
            ("traffic_cone", self._draw_cone, 250),
            ("tool_hammer", self._draw_tool_hammer, 280),
            ("instrument_box", self._draw_instrument_box, 140),
            ("sensor_cube", self._draw_sensor_cube, 80),
            ("aa_battery", self._draw_aa_battery, 50),
            ("solar_table", self._draw_solar_table, 800),
            ("soil_blending_object", self._draw_soil_blending_object, 180)
        ]

        # 20% hard negative frames (pure terrain, no objects)
        is_hard_negative = (random.random() < 0.20)
        num_objects = 0 if is_hard_negative else random.randint(1, 4)

        chosen = random.sample(available_drawers, min(num_objects, len(available_drawers)))
        annotations = []
        objects_present = []

        # Occupancy grid to avoid overlapping placed objects
        occupied_centers = []

        for name, drawer_fn, phys_size_mm in chosen:
            # Physical size to pixels
            size_px = int(phys_size_mm / gsd_mm)
            # Ensure object fits inside frame bounds
            half_w = min(size_px // 2, width // 2 - 25)
            half_h = min(size_px // 2, height // 2 - 25)
            min_x = half_w + 15
            max_x = max(min_x + 5, width - half_w - 15)
            min_y = half_h + 15
            max_y = max(min_y + 5, height - half_h - 15)

            # Pick valid non-overlapping coordinates
            placed = False
            for _ in range(25):
                cx = random.randint(min_x, max_x)
                cy = random.randint(min_y, max_y)
                if all(math.hypot(cx - ox, cy - oy) > (half_w + 30) for ox, oy in occupied_centers):
                    placed = True
                    break

            if not placed:
                continue

            occupied_centers.append((cx, cy))
            bx, by, bw, bh = drawer_fn(img, cx, cy, size_px, sun_dx, sun_dy)

            # Clamp bounding box
            x1 = max(0, bx)
            y1 = max(0, by)
            x2 = min(width, bx + bw)
            y2 = min(height, by + bh)

            # Convert to normalized YOLO format: class_id, x_center, y_center, w, h
            norm_xc = ((x1 + x2) / 2.0) / width
            norm_yc = ((y1 + y2) / 2.0) / height
            norm_w = (x2 - x1) / width
            norm_h = (y2 - y1) / height

            cls_id = CLASS_MAP.get(name, 0)
            annotations.append(f"{cls_id} {norm_xc:.6f} {norm_yc:.6f} {norm_w:.6f} {norm_h:.6f}")
            objects_present.append(name)

        # Save files
        file_base = f"synth_{sample_idx:05d}_alt{int(altitude_ft)}ft"
        img_path = os.path.join(self.images_dir, f"{file_base}.jpg")
        lbl_path = os.path.join(self.labels_dir, f"{file_base}.txt")
        meta_path = os.path.join(self.metadata_dir, f"{file_base}.json")

        cv2.imwrite(img_path, img)

        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(annotations) + "\n")

        metadata = {
            "image_id": f"{file_base}.jpg",
            "sample_index": sample_idx,
            "agl_altitude_ft": altitude_ft,
            "gsd_mm_per_px": gsd_mm,
            "sun_angle_deg": sun_angle,
            "is_hard_negative": is_hard_negative,
            "num_objects": len(annotations),
            "objects_present": objects_present,
            "synthetic": True
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        return metadata

    def generate_batch(self, count: int = 50) -> Dict[str, Any]:
        """Generate a batch across altitudes: 10, 15, 20, 25 ft."""
        altitudes = [10.0, 15.0, 20.0, 25.0]
        stats = {"total": count, "by_altitude": {}, "hard_negatives": 0, "total_objects": 0}

        for i in range(count):
            alt = altitudes[i % len(altitudes)]
            meta = self.generate_sample(i, altitude_ft=alt)
            stats["by_altitude"][alt] = stats["by_altitude"].get(alt, 0) + 1
            if meta["is_hard_negative"]:
                stats["hard_negatives"] += 1
            stats["total_objects"] += meta["num_objects"]

        return stats

if __name__ == "__main__":
    generator = MarsSyntheticGenerator()
    print("Generating initial synthetic Mars training batch (50 samples)...")
    batch_stats = generator.generate_batch(50)
    print("Synthetic generation complete:")
    print(json.dumps(batch_stats, indent=2))
