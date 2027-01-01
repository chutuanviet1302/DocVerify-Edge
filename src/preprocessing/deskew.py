"""Automatic skew angle estimation and rotation correction for photographed receipts."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DeskewResult:
    image_bgr: np.ndarray
    estimated_angle_deg: float
    was_rotated: bool


def _estimate_angle_from_hough(edges: np.ndarray, max_angle_deg: float) -> float | None:
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=60,
        minLineLength=max(40, edges.shape[1] // 8),
        maxLineGap=18,
    )
    if lines is None or len(lines) == 0:
        return None

    angles: list[float] = []
    weights: list[float] = []
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (int(v) for v in line)
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 30.0:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle) <= max_angle_deg:
            angles.append(angle)
            weights.append(length)

    if not angles:
        return None

    # Weighted median is robust against diagonal borders and noise
    order = np.argsort(angles)
    sorted_angles = np.array(angles)[order]
    sorted_weights = np.array(weights)[order]
    cumulative = np.cumsum(sorted_weights)
    median_idx = int(np.searchsorted(cumulative, 0.5 * cumulative[-1]))
    return float(sorted_angles[min(median_idx, len(sorted_angles) - 1)])


def _estimate_angle_from_projection(binary_inv: np.ndarray, max_angle_deg: float) -> float:
    """Estimate skew by maximizing horizontal projection row-variance across candidate angles."""
    h, w = binary_inv.shape[:2]
    scale = min(1.0, 480.0 / float(max(h, w)))
    small = (
        cv2.resize(binary_inv, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else binary_inv
    )
    sh, sw = small.shape[:2]
    center = (sw / 2.0, sh / 2.0)

    best_angle = 0.0
    best_score = -1.0

    # Coarse search every 1.0 deg, then refine every 0.25 deg
    for angle in np.arange(-max_angle_deg, max_angle_deg + 0.1, 1.0):
        rot = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated = cv2.warpAffine(small, rot, (sw, sh), flags=cv2.INTER_NEAREST)
        row_sums = np.sum(rotated > 0, axis=1, dtype=np.float64)
        score = float(np.var(row_sums))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    for angle in np.arange(best_angle - 1.0, best_angle + 1.01, 0.25):
        if abs(angle) > max_angle_deg:
            continue
        rot = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated = cv2.warpAffine(small, rot, (sw, sh), flags=cv2.INTER_NEAREST)
        row_sums = np.sum(rotated > 0, axis=1, dtype=np.float64)
        score = float(np.var(row_sums))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return best_angle


def estimate_skew_angle(image_bgr: np.ndarray, max_angle_deg: float = 25.0) -> float:
    """Estimate receipt text-line tilt angle in degrees (positive means counter-clockwise correction needed)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    binary_inv = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        10,
    )

    # Connect characters along text lines horizontally to expose dominant line angle
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 3))
    connected = cv2.morphologyEx(binary_inv, cv2.MORPH_CLOSE, kernel)

    proj_angle = _estimate_angle_from_projection(binary_inv, max_angle_deg=max_angle_deg)
    edges = cv2.Canny(connected, 50, 150)
    hough_angle = _estimate_angle_from_hough(edges, max_angle_deg=max_angle_deg)

    if hough_angle is not None and abs(hough_angle - proj_angle) <= 4.0:
        return round(0.5 * (hough_angle + proj_angle), 2)
    return round(proj_angle, 2)


def deskew_image(
    image_bgr: np.ndarray,
    max_angle_deg: float = 25.0,
    min_rotation_deg: float = 0.75,
) -> DeskewResult:
    """Rotate a skewed receipt image back to horizontal alignment."""
    angle = estimate_skew_angle(image_bgr, max_angle_deg=max_angle_deg)
    if abs(angle) < min_rotation_deg or abs(angle) > max_angle_deg:
        return DeskewResult(image_bgr=image_bgr.copy(), estimated_angle_deg=angle, was_rotated=False)

    h, w = image_bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Estimate paper background color from border medians to prevent black triangles
    border_pixels = np.concatenate(
        [image_bgr[0, :], image_bgr[-1, :], image_bgr[:, 0], image_bgr[:, -1]],
        axis=0,
    )
    bg_color = tuple(int(v) for v in np.median(border_pixels, axis=0))

    rotated = cv2.warpAffine(
        image_bgr,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_color,
    )
    return DeskewResult(image_bgr=rotated, estimated_angle_deg=angle, was_rotated=True)
