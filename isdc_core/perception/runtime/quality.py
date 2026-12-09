"""
Image Quality and Weak-Camera Compensation Tools for ISDC 2027.
Includes:
- Motion blur quantification via Laplacian variance.
- Over/underexposure detection and dynamic range clipping ratio.
- Burst frame sharpest-candidate selection.
- Red soil CLAHE pre-enhancement.
"""

from typing import List, Tuple, Optional
import cv2
import numpy as np

def get_fisheye_mask(h: int, w: int, margin_ratio: float = 0.08) -> np.ndarray:
    """
    Generates an elliptical active sensor mask excluding dark curved fisheye corners.
    Returns a binary uint8 mask (255 for active optical field, 0 for vignette border).
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2, h // 2)
    axes = (int(w // 2 * (1.0 - margin_ratio)), int(h // 2 * (1.0 - margin_ratio)))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    return mask

def remove_analog_transmission_noise(image: np.ndarray) -> np.ndarray:
    """
    Removes horizontal RF scanline static and chromatic rainbow noise from analog VTX video feeds.
    Uses a fast 3x3 median blur which preserves true structural object edges while eliminating
    single-pixel horizontal noise spikes.
    """
    if image is None or image.size == 0:
        return image
    return cv2.medianBlur(image, 3)

def compute_calibrated_blur_score(image: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """
    Computes sharpness score on median-denoised luminance strictly within the active optical field.
    Prevents RF analog transmission scanlines from falsely inflating Laplacian variance.
    """
    if image is None or image.size == 0:
        return 0.0
    denoised = remove_analog_transmission_noise(image)
    if len(denoised.shape) == 3:
        gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    else:
        gray = denoised
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    if mask is not None:
        valid = lap[mask > 0]
        return float(np.var(valid)) if valid.size > 0 else 0.0
    return float(lap.var())

def compute_blur_score(image: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """
    Computes sharpness score using the variance of the Laplacian.
    Higher values mean sharper details; low values indicate motion blur or defocus.
    """
    if image is None or image.size == 0:
        return 0.0
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    if mask is not None:
        valid = lap[mask > 0]
        return float(np.var(valid)) if valid.size > 0 else 0.0
    return float(lap.var())

def compute_exposure_metrics(image: np.ndarray) -> Tuple[float, float, float]:
    """
    Computes mean luminance, underexposure fraction (< 10), and overexposure fraction (> 245).
    Returns: (mean_lum, under_exposed_fraction, over_exposed_fraction)
    """
    if image is None or image.size == 0:
        return (0.0, 1.0, 0.0)
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    total_pixels = gray.size
    under_frac = float(np.sum(gray < 10) / total_pixels)
    over_frac = float(np.sum(gray > 245) / total_pixels)
    mean_lum = float(np.mean(gray))

    return (mean_lum, under_frac, over_frac)

def select_sharpest_frame_in_burst(frames: List[np.ndarray]) -> Tuple[int, np.ndarray, float]:
    """
    Given a burst list of consecutive frames, selects the sharpest frame.
    Returns: (best_index, best_frame, max_sharpness_score)
    """
    if not frames:
        raise ValueError("Frames list cannot be empty")

    best_idx = 0
    best_score = -1.0
    best_frame = frames[0]

    for idx, f in enumerate(frames):
        score = compute_blur_score(f)
        if score > best_score:
            best_score = score
            best_idx = idx
            best_frame = f

    return (best_idx, best_frame, best_score)

def apply_red_soil_clahe(image: np.ndarray, clip_limit: float = 2.0, grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Applies CLAHE on the L-channel of Lab color space to enhance local contrast
    without distorting color hue across red-brown soil and shadow boundaries.
    """
    if len(image.shape) != 3:
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    l_enhanced = clahe.apply(l)
    enhanced_lab = cv2.merge((l_enhanced, a, b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
