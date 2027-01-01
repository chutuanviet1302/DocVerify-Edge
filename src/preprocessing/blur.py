"""Blur and contrast quality diagnostics for receipt images."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True)
class ImageQualityMetrics:
    blur_score: float
    contrast_std: float
    mean_brightness: float
    is_blurry: bool
    is_severely_blurry: bool
    is_low_contrast: bool
    warnings: list[str] = field(default_factory=list)


def compute_laplacian_variance(image_bgr: np.ndarray) -> float:
    """Return variance of the Laplacian; lower values indicate out-of-focus or motion blur."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    # Normalize size so blur score stays comparable across resolutions
    h, w = gray.shape[:2]
    if max(h, w) > 900:
        scale = 900.0 / float(max(h, w))
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def evaluate_image_quality(
    image_bgr: np.ndarray,
    blur_threshold: float = 80.0,
    severe_blur_threshold: float = 35.0,
    low_contrast_std_threshold: float = 32.0,
) -> ImageQualityMetrics:
    """Evaluate image sharpness, ink-to-paper contrast, and brightness."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    blur_score = compute_laplacian_variance(gray)
    contrast_std = float(np.std(gray))
    mean_brightness = float(np.mean(gray))
    p1 = float(np.percentile(gray, 1))
    p99 = float(np.percentile(gray, 99))
    ink_contrast_span = p99 - p1

    is_severely_blurry = blur_score < severe_blur_threshold
    is_blurry = blur_score < blur_threshold
    # A crisp white A4 invoice has low pixel std but high ink-vs-paper span (>160).
    # Faded thermal paper has compressed ink span (<135) or washed-out ink (p1 > 90).
    is_low_contrast = (
        ink_contrast_span < 135.0
        or (p1 > 85.0 and contrast_std < low_contrast_std_threshold)
    )

    warnings: list[str] = []
    if is_severely_blurry:
        warnings.append(
            f"Severe blur detected (Laplacian variance={blur_score:.1f} < {severe_blur_threshold:.1f})."
        )
    elif is_blurry:
        warnings.append(
            f"Moderate blur detected (Laplacian variance={blur_score:.1f} < {blur_threshold:.1f})."
        )
    if is_low_contrast:
        warnings.append(
            f"Low contrast / faded receipt detected (ink span={ink_contrast_span:.1f}, std={contrast_std:.1f})."
        )
    if mean_brightness < 95.0:
        warnings.append(f"Underexposed / shadowed capture (mean brightness={mean_brightness:.1f}).")

    return ImageQualityMetrics(
        blur_score=round(blur_score, 2),
        contrast_std=round(contrast_std, 2),
        mean_brightness=round(mean_brightness, 2),
        is_blurry=is_blurry,
        is_severely_blurry=is_severely_blurry,
        is_low_contrast=is_low_contrast,
        warnings=warnings,
    )
