"""
15-Minute Post-Mission Presentation Exporter for ISDC 2027.
Generates structured JSON + Markdown summaries for both Science Mission
(including NASA Mars atmospheric comparison) and Technology Mission
(solar before/after + 50m vicinity survey traceability).
"""

from typing import Any, Dict, List
import json
import os

# Verified NASA Mars Fact Sheet atmospheric baseline for Science Mission Sec 3.2.5
MARS_ATMOSPHERE_BASELINE: Dict[str, Any] = {
    "surface_pressure_hpa_mean": 6.1,
    "surface_pressure_hpa_range": [4.0, 8.7],
    "mean_temperature_c": -63.0,
    "diurnal_temperature_c_range": [-89.0, -31.0],
    "extreme_temperature_c_range": [-153.0, 20.0],
    "relative_humidity_pct_typical": 0.03,
    "composition": "95.32% CO2, 2.7% N2, 1.6% Ar, 0.13% O2, trace H2O",
}


def build_mars_comparison_rows(bookmarks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build per-zone Earth vs. Mars atmospheric comparison entries from Science bookmarks."""
    rows: List[Dict[str, Any]] = []
    for bm in bookmarks:
        esp = bm.get("esp_sensors", {}) or {}
        if not any(k in esp for k in ("temp_c", "humidity_pct", "pressure_hpa")):
            continue
        temp_c = esp.get("temp_c")
        press_hpa = esp.get("pressure_hpa")
        rh_pct = esp.get("humidity_pct")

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
        })
    return rows


def export_isdc_presentation_summary(
    flight_log: List[Dict[str, Any]],
    bookmarks: List[Dict[str, Any]],
    total_frames: int,
    max_altitude_ft: float,
    output_dir: str,
    mission_name: str = "ISDC_2027_Mission",
) -> Dict[str, str]:
    """Export JSON + Markdown presentation pack inside the 15-min post-mission window."""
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

    summary_payload = {
        "mission_name": mission_name,
        "total_frames_processed": total_frames,
        "max_altitude_ft": round(max_altitude_ft, 2),
        "altitude_ceiling_compliant": max_altitude_ft <= 25.0,
        "bookmarks_count": len(bookmarks),
        "confirmed_targets_count": len(confirmed_targets),
        "mars_baseline": MARS_ATMOSPHERE_BASELINE,
        "science_mars_comparison": mars_rows,
        "bookmarks": bookmarks,
        "confirmed_targets": confirmed_targets,
        "flight_log": flight_log,
    }

    json_path = os.path.join(output_dir, f"{mission_name}_presentation_data.json")
    md_path = os.path.join(output_dir, f"{mission_name}_presentation_summary.md")

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(summary_payload, jf, indent=2)

    lines = [
        f"# {mission_name} — 15-Minute Post-Flight Presentation Summary",
        "",
        f"- **Frames Processed:** {total_frames}",
        f"- **Max Recorded Altitude:** {max_altitude_ft:.2f} ft AGL (Ceiling 25.0 ft: "
        f"{'PASS' if max_altitude_ft <= 25.0 else 'EXCEEDED'})",
        f"- **Bookmarked Events:** {len(bookmarks)}",
        f"- **Confirmed Targets:** {len(confirmed_targets)}",
        "",
        "## 1. Science Mission: Atmospheric Data & Martian Comparison",
        f"- **NASA Mars Baseline:** {MARS_ATMOSPHERE_BASELINE['surface_pressure_hpa_mean']} hPa mean pressure, "
        f"{MARS_ATMOSPHERE_BASELINE['mean_temperature_c']} C mean temp, "
        f"{MARS_ATMOSPHERE_BASELINE['composition']}",
        "",
    ]

    if mars_rows:
        lines.extend([
            "| Bookmark | Alt (ft) | GPS (WGS 84) | Earth Temp (C) | Earth Press (hPa) | Earth RH (%) | Press Ratio (Earth/Mars) |",
            "|---|---|---|---|---|---|---|",
        ])
        for r in mars_rows:
            gps = r["gps_wgs84"]
            gps_str = f"{gps[0]}, {gps[1]}" if gps[0] is not None else "N/A"
            lines.append(
                f"| {r['bookmark']} | {r['altitude_ft']} | {gps_str} | "
                f"{r['earth_temp_c']} | {r['earth_pressure_hpa']} | {r['earth_humidity_pct']} | "
                f"{r['pressure_ratio_earth_to_mars']}x |"
            )
    else:
        lines.append("_No ESP atmospheric sensor readings attached to bookmarks during this run._")

    lines.extend(["", "## 2. Bookmarked Evidence (Solar Before/After, Zones, Sensor Drop)"])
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
    else:
        lines.append("_No manual bookmarks recorded._")

    lines.extend(["", "## 3. Confirmed Vicinity Survey Targets (WGS 84)"])
    if confirmed_targets:
        lines.extend([
            "| Frame | Target | Conf | Alt (ft) | WGS 84 Estimate | Status |",
            "|---|---|---|---|---|---|",
        ])
        for t in confirmed_targets[:30]:
            lines.append(
                f"| #{t['frame_id']} | {t['label']} | {t['conf']} | {t['altitude_ft']} | "
                f"{t['gps_wgs84']} | {t['status']} |"
            )
    else:
        lines.append("_No confirmed targets logged._")

    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write("\n".join(lines) + "\n")

    return {"json_path": json_path, "md_path": md_path}
