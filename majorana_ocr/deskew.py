"""Deskew preprocessing for the OvisOCR3 harness.

Estimates page skew by maximizing the variance of the horizontal ink
projection (text lines align → projection peaks sharpen), searches
coarse-to-fine, and rotates only when the correction is both material
(>=0.7 degrees) and confident (projection-score gain >= 5%). Conservative
by design: an unnecessary rotation is worse than a missed correction, and
the receipt records exactly what was decided per page.

Angle convention: estimate_skew returns the rotation angle (degrees,deg
counterclockwise in image coordinates as passed to cv2.getRotationMatrix2D
with positive = counter-clockwise) that should be APPLIED to deskew.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def _projection_score(binary_inv: np.ndarray) -> float:
    rows = binary_inv.sum(axis=1).astype(np.float64)
    return float(rows.var())


def _rotate(arr: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = arr.shape[:2]
    center = (w / 2, h / 2)
    m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        arr, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255,
    )


def estimate_skew(gray: np.ndarray) -> tuple[float, float]:
    """Return (apply_angle_deg, gain_ratio) for a grayscale numpy image."""
    # downscale long edge to <=1200 for speed; binarize (ink = 0 → inv = 1)
    h, w = gray.shape[:2]
    scale = min(1.0, 1200 / max(h, w))
    if scale < 1.0:
        small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = gray
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (255 - binary).astype(np.uint8)

    def score(angle: float) -> float:
        if angle == 0.0:
            return _projection_score(ink)
        return _projection_score(_rotate(ink, angle))

    base = score(0.0)
    best_angle, best_score = 0.0, base
    # coarse search in 1-degree steps over a bounded range
    for a in range(-10, 11):
        s = score(float(a))
        if s > best_score:
            best_angle, best_score = float(a), s
    # refine in 0.25-degree steps around the coarse optimum
    for da in np.arange(-1.0, 1.01, 0.25):
        a = best_angle + float(da)
        s = score(a)
        if s > best_score:
            best_angle, best_score = a, s
    # Boundary maxima are degenerate (sparse/graphics pages smear ink into
    # a concentrated band at extreme angles — measured failure mode of the
    # first harness version: 193/331 upright pages "corrected" by ~±18°).
    # An interior maximum is required for a trustworthy skew estimate.
    if abs(best_angle) >= 9.5:
        return best_angle, 0.0
    gain = (best_score - base) / base if base > 0 else 0.0
    return best_angle, gain


def deskew_image(
    image: Image.Image, min_angle: float = 1.2, min_gain: float = 0.15
) -> tuple[Image.Image, dict]:
    """Deskew a PIL image if confident; otherwise return it unchanged.

    Receipt: {applied, angle_deg (applied), gain, reason}.
    """
    gray = np.array(image.convert("L"))
    if gray.sum() == 0 or (gray == 255).all():
        return image, {"applied": False, "angle_deg": 0.0, "gain": 0.0, "reason": "blank"}
    angle, gain = estimate_skew(gray)
    if abs(angle) >= min_angle and gain >= min_gain:
        rotated = _rotate(np.array(image.convert("RGB")), angle)
        return Image.fromarray(rotated), {
            "applied": True, "angle_deg": round(angle, 2),
            "gain": round(float(gain), 4), "reason": "skew_corrected",
        }
    return image, {
        "applied": False, "angle_deg": round(angle, 2),
        "gain": round(float(gain), 4), "reason": "below_threshold",
    }
