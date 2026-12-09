#!/usr/bin/env python3
"""
Pixel-Size and Ground Sample Distance (GSD) Calculator for ISDC 2027.
Calculates GSD and bounding box pixel footprint for target objects
(5 cm, 10 cm, 25 cm, 50 cm, AA battery 5x1.4cm, and 30 cm zone marker)
at official competition altitudes (10 ft, 15 ft, 20 ft, 25 ft AGL).

Formula:
  GSD = (altitude * sensor_width_mm) / (focal_length_mm * image_width_px)
  Object footprint (px) = object_size_m / GSD
"""

import sys
import argparse

FEET_TO_METERS = 0.3048
ALTITUDES_FT = [10, 15, 20, 25]

# Common benchmark cameras for drones
COMMON_CAMERAS = {
    "rpi_cam_v2_full": {
        "name": "Raspberry Pi Camera v2 (Full 8MP Stills)",
        "sensor_width_mm": 3.68,
        "focal_length_mm": 3.04,
        "image_width": 3280,
        "image_height": 2464
    },
    "rpi_cam_v2_video": {
        "name": "Raspberry Pi Camera v2 (1080p Video Mode)",
        "sensor_width_mm": 3.68,
        "focal_length_mm": 3.04,
        "image_width": 1920,
        "image_height": 1080
    },
    "rpi_cam_v3_full": {
        "name": "Raspberry Pi Camera v3 (Full 12MP Stills)",
        "sensor_width_mm": 6.45,
        "focal_length_mm": 4.74,
        "image_width": 4608,
        "image_height": 2592
    },
    "rpi_cam_v3_video": {
        "name": "Raspberry Pi Camera v3 (1080p Video Mode)",
        "sensor_width_mm": 6.45,
        "focal_length_mm": 4.74,
        "image_width": 1920,
        "image_height": 1080
    },
    "rpi_hq_cam_6mm": {
        "name": "Raspberry Pi HQ Camera (IMX477, 6mm lens, 12MP)",
        "sensor_width_mm": 6.287,
        "focal_length_mm": 6.0,
        "image_width": 4056,
        "image_height": 3040
    },
    "fpv_digital_720p": {
        "name": "Typical FPV Video Link Stream (720p, 1/2-inch sensor, 2.1mm lens)",
        "sensor_width_mm": 6.4,
        "focal_length_mm": 2.1,
        "image_width": 1280,
        "image_height": 720
    },
    "action_cam_4k": {
        "name": "Naked 4K Action Camera (3840x2160, 1/2.3-inch sensor, 2.8mm lens)",
        "sensor_width_mm": 6.17,
        "focal_length_mm": 2.8,
        "image_width": 3840,
        "image_height": 2160
    }
}

OBJECT_SIZES = {
    "5 cm object (small tool/part)": 0.05,
    "10 cm object (cube / small box)": 0.10,
    "25 cm object (9-inch cone / stand)": 0.25,
    "30 cm collection zone marker": 0.30,
    "50 cm object / table edge": 0.50,
    "AA battery (50 mm length)": 0.05,
    "AA battery (14 mm diameter)": 0.014
}

def calculate_gsd(altitude_m, sensor_w_mm, focal_len_mm, image_w_px):
    # GSD in meters per pixel
    return (altitude_m * (sensor_w_mm / 1000.0)) / ((focal_len_mm / 1000.0) * image_w_px)

def generate_table(cam_key=None, custom_cam=None):
    if custom_cam:
        cam = custom_cam
        cam_id = "custom_camera"
    else:
        cam = COMMON_CAMERAS[cam_key]
        cam_id = cam_key

    sensor_w = cam["sensor_width_mm"]
    focal_l = cam["focal_length_mm"]
    img_w = cam["image_width"]
    img_h = cam["image_height"]

    lines = []
    lines.append(f"### Camera: {cam['name']}")
    lines.append(f"- **Sensor Width:** {sensor_w} mm | **Focal Length:** {focal_l} mm")
    lines.append(f"- **Resolution:** {img_w} x {img_h} px")
    
    # Coverage swath at nadir: 2 * altitude * tan(FOV/2)
    # tan(FOV_h/2) = (sensor_w / 2) / focal_l = sensor_w / (2 * focal_l)
    # Swath_w = altitude * sensor_w / focal_l
    lines.append(f"\n| Altitude | Nadir Swath (WxH meters) | GSD (mm/px) | 5 cm obj (px) | 10 cm obj (px) | 25 cm obj (px) | 50 cm obj (px) | AA Battery (50x14mm) |")
    lines.append(f"|---|---|---|---|---|---|---|---|")

    for alt_ft in ALTITUDES_FT:
        alt_m = alt_ft * FEET_TO_METERS
        gsd_m = calculate_gsd(alt_m, sensor_w, focal_l, img_w)
        gsd_mm = gsd_m * 1000.0
        
        swath_w = alt_m * (sensor_w / focal_l)
        # Approximate sensor height from aspect ratio
        sensor_h = sensor_w * (img_h / img_w)
        swath_h = alt_m * (sensor_h / focal_l)

        px_5cm = 0.05 / gsd_m
        px_10cm = 0.10 / gsd_m
        px_25cm = 0.25 / gsd_m
        px_50cm = 0.50 / gsd_m
        px_aa_len = 0.05 / gsd_m
        px_aa_dia = 0.014 / gsd_m

        lines.append(
            f"| {alt_ft} ft ({alt_m:.1f} m) | {swath_w:.1f} x {swath_h:.1f} m | {gsd_mm:.2f} mm/px | "
            f"{px_5cm:.1f} px | {px_10cm:.1f} px | {px_25cm:.1f} px | {px_50cm:.1f} px | "
            f"{px_aa_len:.1f} x {px_aa_dia:.1f} px |"
        )
    lines.append("")
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description="Calculate GSD and object pixel footprint.")
    parser.add_argument("--sensor-w", type=float, help="Sensor width in mm")
    parser.add_argument("--focal-len", type=float, help="Focal length in mm")
    parser.add_argument("--img-w", type=int, help="Image width in pixels")
    parser.add_argument("--img-h", type=int, help="Image height in pixels")
    parser.add_argument("--name", type=str, default="Team Camera", help="Camera name")
    parser.add_argument("--out", type=str, default="results/pixel_size_table.md", help="Output file path")
    args = parser.parse_args()

    out_content = []
    out_content.append("# ISDC 2027 Camera Ground Sample Distance (GSD) & Pixel Footprint Analysis")
    out_content.append("**Status:** Calculated (Mathematical Model from Pinhole Optics)\n")
    out_content.append("Key detection principle: A standard object detector (YOLO/RT-DETR) requires at minimum ~16-24 pixels along an object's smallest dimension for reliable feature extraction, and ~32+ pixels for fine identification. Smaller objects require tiling or high-resolution stills.\n")

    if args.sensor_w and args.focal_len and args.img_w and args.img_h:
        custom_cam = {
            "name": args.name,
            "sensor_width_mm": args.sensor_w,
            "focal_length_mm": args.focal_len,
            "image_width": args.img_w,
            "image_height": args.img_h
        }
        out_content.append("## Team's Specified Camera")
        out_content.append(generate_table(custom_cam=custom_cam))
    else:
        out_content.append("## Candidate Camera Comparisons\n")
        out_content.append("> [!NOTE]\n> The team has not yet specified the exact camera model. Below is the comparative analysis across standard candidate drone camera options.\n")
        for k in COMMON_CAMERAS:
            out_content.append(generate_table(cam_key=k))

    full_md = "\n".join(out_content)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(full_md)
    print(f"Pixel-size analysis written to: {args.out}")

if __name__ == "__main__":
    main()
