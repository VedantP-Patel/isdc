"""
Solar Panel Before/After Dust-Clearance Quantifier for ISDC 2027 Technology Mission.
Quantifies Martian reddish dust removal between 'solar_before_clean' and 'solar_after_clean'
frames and generates an annotated boundary-comparison image for the 15-min presentation.
"""

from typing import Any, Dict, Optional
import os
import cv2
import numpy as np


def _dust_mask_lab(bgr_img: np.ndarray) -> np.ndarray:
    """Identify reddish-brown Martian dust pixels via Lab a* (redness) & brightness."""
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    # Reddish-brown Martian dust has elevated a* (> 134 in 0..255 Lab) and b* (> 130)
    dust = ((lab[:, :, 1] > 134) & (lab[:, :, 2] > 128)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dust = cv2.morphologyEx(dust, cv2.MORPH_OPEN, k)
    return dust


def analyze_solar_cleaning(
    before_img: np.ndarray,
    after_img: np.ndarray,
    out_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compare before/after solar panel captures and optionally save an annotated comparison PNG.
    Returns measurable dust coverage before/after and % dust cleared.
    """
    if before_img is None or before_img.size == 0 or after_img is None or after_img.size == 0:
        return {"valid": False, "error": "Empty before/after image"}

    h, w = before_img.shape[:2]
    after_resized = cv2.resize(after_img, (w, h)) if after_img.shape[:2] != (h, w) else after_img

    dust_before = _dust_mask_lab(before_img)
    dust_after = _dust_mask_lab(after_resized)

    total_px = float(h * w)
    before_pct = round((float(np.count_nonzero(dust_before)) / total_px) * 100.0, 2)
    after_pct = round((float(np.count_nonzero(dust_after)) / total_px) * 100.0, 2)

    cleaned_mask = cv2.bitwise_and(dust_before, cv2.bitwise_not(dust_after))
    cleaned_px = float(np.count_nonzero(cleaned_mask))
    dust_before_px = float(np.count_nonzero(dust_before))
    if dust_before_px > 0:
        cleared_rel_pct = round((cleaned_px / dust_before_px) * 100.0, 2)
    else:
        cleared_rel_pct = 0.0

    saved_path = None
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        before_vis = before_img.copy()
        after_vis = after_resized.copy()

        # Overlay cleaned boundary contours in bright green on after_vis
        cnts, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big_cnts = [c for c in cnts if cv2.contourArea(c) >= 40]
        cv2.drawContours(after_vis, big_cnts, -1, (0, 255, 0), 2)

        cv2.putText(before_vis, f"BEFORE: {before_pct:.1f}% dust", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 140, 255), 2, cv2.LINE_AA)
        cv2.putText(after_vis, f"AFTER: {after_pct:.1f}% dust ({cleared_rel_pct:.1f}% cleared)", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)

        combined = np.hstack([before_vis, after_vis])
        cv2.imwrite(out_path, combined)
        saved_path = out_path

    return {
        "valid": True,
        "dust_before_pct": before_pct,
        "dust_after_pct": after_pct,
        "dust_cleared_relative_pct": cleared_rel_pct,
        "comparison_image_path": saved_path,
    }
