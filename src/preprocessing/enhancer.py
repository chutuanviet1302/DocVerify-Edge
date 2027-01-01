"""Illumination normalization, CLAHE contrast enhancement, and gentle denoising."""

from __future__ import annotations

import cv2
import numpy as np


def normalize_illumination(image_bgr: np.ndarray) -> np.ndarray:
    """Flatten uneven phone-camera shadows by dividing out the slow background field."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Large morphological closing approximates background paper illumination without text strokes
    kernel_size = max(21, (min(image_bgr.shape[:2]) // 20) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background = cv2.morphologyEx(l_channel, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), sigmaX=11.0)

    normalized_l = cv2.divide(l_channel, np.maximum(background, 1), scale=245)
    merged = cv2.merge([normalized_l, a_channel, b_channel])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def enhance_receipt_image(
    image_bgr: np.ndarray,
    enable_illumination_norm: bool = True,
    enable_denoise: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: int = 8,
) -> np.ndarray:
    """Apply shadow flattening, CLAHE local contrast boost, and edge-preserving denoise."""
    result = image_bgr.copy()

    if enable_illumination_norm:
        result = normalize_illumination(result)

    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=clahe_clip_limit,
        tileGridSize=(clahe_tile_grid_size, clahe_tile_grid_size),
    )
    enhanced_l = clahe.apply(l_channel)
    result = cv2.cvtColor(cv2.merge([enhanced_l, a_channel, b_channel]), cv2.COLOR_LAB2BGR)

    if enable_denoise:
        # Bilateral filter removes thermal grain while keeping character edges crisp
        result = cv2.bilateralFilter(result, d=5, sigmaColor=25, sigmaSpace=25)

    return result
