"""End-to-end OpenCV preprocessing pipeline for receipts and PDF invoices."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.config import PreprocessingConfig
from src.preprocessing.blur import ImageQualityMetrics, evaluate_image_quality
from src.preprocessing.deskew import deskew_image
from src.preprocessing.enhancer import enhance_receipt_image
from src.preprocessing.pdf_loader import load_document_image, load_document_image_from_bytes


@dataclass
class PreprocessResult:
    original_bgr: np.ndarray
    processed_bgr: np.ndarray
    raw_quality: ImageQualityMetrics
    processed_quality: ImageQualityMetrics
    skew_angle_deg: float
    was_deskewed: bool
    latency_ms: float
    warnings: list[str] = field(default_factory=list)


class PreprocessingPipeline:
    """Runs PDF/image decoding, quality inspection, deskewing, and illumination enhancement."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()

    def process_image(self, image_bgr: np.ndarray) -> PreprocessResult:
        start = time.perf_counter()
        raw_quality = evaluate_image_quality(
            image_bgr,
            blur_threshold=self.config.blur_threshold,
            severe_blur_threshold=self.config.severe_blur_threshold,
            low_contrast_std_threshold=self.config.low_contrast_std_threshold,
        )

        working = image_bgr.copy()
        skew_angle_deg = 0.0
        was_deskewed = False

        if self.config.enable_deskew:
            deskew_res = deskew_image(
                working,
                max_angle_deg=self.config.deskew_max_angle_deg,
            )
            working = deskew_res.image_bgr
            skew_angle_deg = deskew_res.estimated_angle_deg
            was_deskewed = deskew_res.was_rotated

        working = enhance_receipt_image(
            working,
            enable_illumination_norm=self.config.enable_illumination_norm,
            enable_denoise=self.config.enable_denoise,
            clahe_clip_limit=self.config.clahe_clip_limit,
            clahe_tile_grid_size=self.config.clahe_tile_grid_size,
        )

        processed_quality = evaluate_image_quality(
            working,
            blur_threshold=self.config.blur_threshold,
            severe_blur_threshold=self.config.severe_blur_threshold,
            low_contrast_std_threshold=self.config.low_contrast_std_threshold,
        )

        warnings = list(raw_quality.warnings)
        if abs(skew_angle_deg) > 15.0:
            warnings.append(
                f"Severe receipt skew detected ({skew_angle_deg:+.1f} deg); verify extracted layout."
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return PreprocessResult(
            original_bgr=image_bgr,
            processed_bgr=working,
            raw_quality=raw_quality,
            processed_quality=processed_quality,
            skew_angle_deg=skew_angle_deg,
            was_deskewed=was_deskewed,
            latency_ms=round(elapsed_ms, 2),
            warnings=warnings,
        )

    def process_file(self, path: Path | str) -> PreprocessResult:
        image_bgr = load_document_image(
            path,
            max_image_dim=self.config.max_image_dim,
            pdf_render_dpi=self.config.pdf_render_dpi,
        )
        return self.process_image(image_bgr)

    def process_bytes(self, raw_bytes: bytes, filename: str) -> PreprocessResult:
        image_bgr = load_document_image_from_bytes(
            raw_bytes=raw_bytes,
            filename=filename,
            max_image_dim=self.config.max_image_dim,
            pdf_render_dpi=self.config.pdf_render_dpi,
        )
        return self.process_image(image_bgr)
