"""
15-Minute Post-Mission Presentation Exporter for ISDC 2027.
Generates structured JSON + Markdown summaries for both Science Mission
(including derived air density, dew point, and NASA Mars comparison) and
Technology Mission (solar before/after dust diffing + 50m vicinity radar map).
"""

from typing import Any, Dict, List, Optional
import json
import math
import os
import cv2

from isdc_competition.solar_diff import analyze_solar_cleaning
from isdc_competition.vicinity_map import render_vicinity_map

# Verified NASA Mars Fact Sheet atmospheric baseline for Science Mission Sec 3.2.5
MARS_ATMOSPHERE_BASELINE: Dict[str, Any] = {
    "surface_pressure_hpa_mean": 6.1,
    "surface_pressure_hpa_range": [4.0, 8.7],
    "mean_temperature_c": -63.0,
    "diurnal_temperature_c_range": [-89.0, -31.0],
    "extreme_temperature_c_range": [-153.0, 20.0],
    "relative_humidity_pct_typical": 0.03,
    "air_density_kg_m3_mean": 0.020,
    "composition": "95.32% CO2, 2.7% N2, 1.6% Ar, 0.13% O2, trace H2O",
}


def compute_dew_point_c(temp_c: float, rh_pct: float) -> float:
    """Compute dew point (C) using Magnus-Tetens approximation."""
    rh = max(1.0, min(100.0, float(rh_pct)))
    a, b = 17.625, 243.04
    gamma = math.log(rh / 100.0) + (a * temp_c) / (b + temp_c)
    return round((b * gamma) / (a - gamma), 2)


def compute_air_density_kg_m3(temp_c: float, pressure_hpa: float) -> float:
    """Compute dry-air density (kg/m^3) from pressure (hPa) and temperature (C)."""
    t_k = max(50.0, float(temp_c) + 273.15)
    p_pa = max(10.0, float(pressure_hpa) * 100.0)
    return round(p_pa / (287.05 * t_k), 4)


def build_mars_comparison_rows(bookmarks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build per-zone Earth vs. Mars atmospheric comparison entries with derived physics."""
    rows: List[Dict[str, Any]] = []
    for bm in bookmarks:
        esp = bm.get("esp_sensors", {}) or {}
        if not any(k in esp for k in ("temp_c", "humidity_pct", "pressure_hpa")):
            continue
        temp_c = esp.get("temp_c")
        press_hpa = esp.get("pressure_hpa")
        rh_pct = esp.get("humidity_pct")

        dew_c = compute_dew_point_c(temp_c, rh_pct) if (temp_c is not None and rh_pct is not None) else None
        rho = compute_air_density_kg_m3(temp_c, press_hpa) if (temp_c is not None and press_hpa is not None) else None

        rows.append({
            "bookmark": bm.get("label"),
            "altitude_ft": bm.get("altitude_ft"),
            "gps_wgs84": [bm.get("gps_lat"), bm.get("gps_lon")],
            "earth_temp_c": temp_c,
            "mars_mean_temp_c": MARS_ATMOSPHERE_BASELINE["mean_temperature_c"],
            "temp_delta_vs_mars_c": round(temp_c - MARS_ATMOSPHERE_BASELINE["mean_temperature_c"], 2)
            if temp_c is not None else None,
            "earth_pressure_hpa": press_hpa,
            "mars_mean_pressure_hpa": MARS_ATMOSPHERE_BASELINE["surface_pressure_hpa_mean"],
            "pressure_ratio_earth_to_mars": round(press_hpa / MARS_ATMOSPHERE_BASELINE["surface_pressure_hpa_mean"], 1)
            if press_hpa is not None else None,
            "earth_humidity_pct": rh_pct,
            "mars_humidity_pct": MARS_ATMOSPHERE_BASELINE["relative_humidity_pct_typical"],
            "earth_dew_point_c": dew_c,
            "earth_air_density_kg_m3": rho,
            "density_ratio_earth_to_mars": round(rho / MARS_ATMOSPHERE_BASELINE["air_density_kg_m3_mean"], 1)
            if rho is not None else None,
        })
    return rows


def run_post_flight_highres_rescan(
    bookmarks: List[Dict[str, Any]],
    detector: Any,
    tiler: Any,
) -> List[Dict[str, Any]]:
    """
    Re-scan saved full-resolution bookmark images after touchdown using overlapping tiling
    to recover <32px objects missed during fast live flight (Rulebook Sec 3.2.5 / 3.3.6).
    """
    from isdc_core.perception.runtime.interfaces import FrameMetadata
    rescanned: List[Dict[str, Any]] = []
    for bm in bookmarks:
        img_path = bm.get("image_path")
        if not img_path or not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        meta = FrameMetadata(
            frame_id=int(bm.get("frame_id", 0)),
            timestamp_utc=str(bm.get("timestamp", "")),
            agl_altitude_ft=float(bm.get("altitude_ft", 15.0)),
            gps_lat=bm.get("gps_lat"),
            gps_lon=bm.get("gps_lon"),
        )
        tile_results = []
        for tile_img, off in tiler.split(img):
            tile_results.append((detector.detect(tile_img, meta), off))
        merged = tiler.merge(tile_results, iou_threshold=0.40)
        rescanned.append({
            "bookmark": bm.get("label"),
            "image_path": img_path,
            "resolution": f"{img.shape[1]}x{img.shape[0]}",
            "tiled_candidates_found": len(merged),
            "top_labels": [c.class_label for c in merged[:5]],
        })
    return rescanned


def export_isdc_presentation_summary(
    flight_log: List[Dict[str, Any]],
    bookmarks: List[Dict[str, Any]],
    total_frames: int,
    max_altitude_ft: float,
    output_dir: str,
    mission_name: str = "ISDC_2027_Mission",
    rescan_results: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """Export JSON + Markdown + visual artifacts inside the 15-min post-mission window."""
    os.makedirs(output_dir, exist_ok=True)
    mars_rows = build_mars_comparison_rows(bookmarks)

    confirmed_targets: List[Dict[str, Any]] = []
    for entry in flight_log:
        for cand in entry.get("candidates", []):
            if cand.get("operator_status") in ("PILOT_CONFIRMED", "AUTO_CONFIRMED"):
                confirmed_targets.append({
                    "frame_id": entry.get("frame_id"),
                    "timestamp": entry.get("timestamp"),
                    "altitude_ft": entry.get("altitude_ft"),
                    "label": cand.get("label"),
                    "conf": cand.get("conf"),
                    "gps_wgs84": cand.get("gps_estimate"),
                    "status": cand.get("operator_status"),
                })

    # Auto-run Solar Panel Before/After diff if both bookmarks exist
    before_bm = next((b for b in reversed(bookmarks) if b.get("label") == "solar_before_clean" and b.get("image_path")), None)
    after_bm = next((b for b in reversed(bookmarks) if b.get("label") == "solar_after_clean" and b.get("image_path")), None)
    solar_diff_result: Optional[Dict[str, Any]] = None
    if before_bm and after_bm and os.path.exists(before_bm["image_path"]) and os.path.exists(after_bm["image_path"]):
        b_img = cv2.imread(before_bm["image_path"])
        a_img = cv2.imread(after_bm["image_path"])
        diff_out = os.path.join(output_dir, f"{mission_name}_solar_cleaning_diff.png")
        solar_diff_result = analyze_solar_cleaning(b_img, a_img, out_path=diff_out)

    # Auto-render 50m vicinity map PNG if GPS-tagged targets or bookmarks exist
    origin_lat = next((t["gps_wgs84"][0] for t in confirmed_targets if t.get("gps_wgs84") and t["gps_wgs84"][0] is not None), None)
    origin_lon = next((t["gps_wgs84"][1] for t in confirmed_targets if t.get("gps_wgs84") and t["gps_wgs84"][1] is not None), None)
    if origin_lat is None and bookmarks:
        origin_lat = next((b.get("gps_lat") for b in bookmarks if b.get("gps_lat") is not None), None)
        origin_lon = next((b.get("gps_lon") for b in bookmarks if b.get("gps_lon") is not None), None)

    vicinity_map_path: Optional[str] = None
    if origin_lat is not None and origin_lon is not None:
        map_out = os.path.join(output_dir, f"{mission_name}_vicinity_50m_map.png")
        vicinity_map_path = render_vicinity_map(confirmed_targets, float(origin_lat), float(origin_lon), map_out)

    summary_payload = {
        "mission_name": mission_name,
        "total_frames_processed": total_frames,
        "max_altitude_ft": round(max_altitude_ft, 2),
        "altitude_ceiling_compliant": max_altitude_ft <= 25.0,
        "bookmarks_count": len(bookmarks),
        "confirmed_targets_count": len(confirmed_targets),
        "mars_baseline": MARS_ATMOSPHERE_BASELINE,
        "science_mars_comparison": mars_rows,
        "solar_cleaning_analysis": solar_diff_result,
        "vicinity_map_path": vicinity_map_path,
        "post_flight_rescan": rescan_results or [],
        "bookmarks": bookmarks,
        "confirmed_targets": confirmed_targets,
        "flight_log_tail": flight_log,
    }

    json_path = os.path.join(output_dir, f"{mission_name}_presentation_data.json")
    md_path = os.path.join(output_dir, f"{mission_name}_presentation_summary.md")

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(summary_payload, jf, indent=2)

    lines = [
        f"# {mission_name} - 15-Minute Post-Flight Presentation Summary",
        "",
        f"- **Frames Processed:** {total_frames}",
        f"- **Max Recorded Altitude:** {max_altitude_ft:.2f} ft AGL (Ceiling 25.0 ft: "
        f"{'PASS' if max_altitude_ft <= 25.0 else 'EXCEEDED'})",
        f"- **Bookmarked Events:** {len(bookmarks)}",
        f"- **Confirmed Targets:** {len(confirmed_targets)}",
        "",
        "## 1. Science Mission: Atmospheric Data, Derived Physics & Martian Comparison",
        f"- **NASA Mars Baseline:** {MARS_ATMOSPHERE_BASELINE['surface_pressure_hpa_mean']} hPa mean pressure, "
        f"{MARS_ATMOSPHERE_BASELINE['mean_temperature_c']} C mean temp, "
        f"{MARS_ATMOSPHERE_BASELINE['air_density_kg_m3_mean']} kg/m^3 density, "
        f"{MARS_ATMOSPHERE_BASELINE['composition']}",
        "",
    ]

    if mars_rows:
        lines.extend([
            "| Bookmark | Alt (ft) | GPS (WGS 84) | Temp (C) | Press (hPa) | RH (%) | Dew Pt (C) | Air Density (kg/m^3) | Press Ratio |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for r in mars_rows:
            gps = r["gps_wgs84"]
            gps_str = f"{gps[0]}, {gps[1]}" if gps[0] is not None else "N/A"
            lines.append(
                f"| {r['bookmark']} | {r['altitude_ft']} | {gps_str} | "
                f"{r['earth_temp_c']} | {r['earth_pressure_hpa']} | {r['earth_humidity_pct']} | "
                f"{r['earth_dew_point_c']} | {r['earth_air_density_kg_m3']} | "
                f"{r['pressure_ratio_earth_to_mars']}x |"
            )
    else:
        lines.append("_No ESP atmospheric sensor readings attached to bookmarks during this run._")

    lines.extend(["", "## 2. Technology Mission: Solar Panel Cleaning & 50m Vicinity Map"])
    if solar_diff_result and solar_diff_result.get("valid"):
        lines.append(
            f"- **Solar Dust Quantification:** Before `{solar_diff_result['dust_before_pct']}%` -> "
            f"After `{solar_diff_result['dust_after_pct']}%` "
            f"(**`{solar_diff_result['dust_cleared_relative_pct']}%` relative dust cleared**)"
        )
        lines.append(f"- **Annotated Diff Overlay:** `{solar_diff_result['comparison_image_path']}`")
    if vicinity_map_path:
        lines.append(f"- **50m Vicinity Radar Map:** `{vicinity_map_path}`")
    if not solar_diff_result and not vicinity_map_path:
        lines.append("_No solar before/after pairs or GPS targets logged in this run._")

    lines.extend(["", "## 3. Bookmarked Evidence & Confirmed Targets"])
    if bookmarks:
        lines.extend([
            "| Label | Frame | Alt (ft) | GPS (WGS 84) | Saved Image |",
            "|---|---|---|---|---|",
        ])
        for bm in bookmarks:
            gps_str = f"{bm.get('gps_lat')}, {bm.get('gps_lon')}" if bm.get("gps_lat") is not None else "N/A"
            lines.append(
                f"| {bm.get('label')} | #{bm.get('frame_id')} | {bm.get('altitude_ft')} | {gps_str} | "
                f"{bm.get('image_path', 'N/A')} |"
            )

    if rescan_results:
        lines.extend(["", "## 4. Post-Flight Full-Res Tiled Re-Scan"])
        for rr in rescan_results:
            lines.append(
                f"- `{rr['bookmark']}` ({rr['resolution']}): {rr['tiled_candidates_found']} candidates "
                f"({', '.join(rr['top_labels'])})"
            )

    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write("\n".join(lines) + "\n")

    return {
        "json_path": json_path,
        "md_path": md_path,
        "solar_diff_path": solar_diff_result.get("comparison_image_path") if solar_diff_result else "",
        "vicinity_map_path": vicinity_map_path or "",
    }
