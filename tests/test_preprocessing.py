"""Unit tests for OpenCV preprocessing (PDF loader, blur detection, deskew, 3D warp)."""

from __future__ import annotations

from pathlib import Path

from src.preprocessing import (
    PreprocessingPipeline,
    deskew_image,
    evaluate_image_quality,
    load_document_image,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_receipts"


def test_clean_vs_blurred_laplacian_score() -> None:
    clean_img = load_document_image(SAMPLE_DIR / "sample_01_coffee_clean.png")
    blur_img = load_document_image(SAMPLE_DIR / "sample_24_blur_heavy.png")

    clean_q = evaluate_image_quality(clean_img)
    blur_q = evaluate_image_quality(blur_img)

    assert not clean_q.is_blurry
    assert clean_q.blur_score > 200.0
    assert blur_q.is_blurry
    assert blur_q.is_severely_blurry
    assert blur_q.blur_score < 35.0
    assert len(blur_q.warnings) >= 1


def test_deskew_recovers_tilted_receipt() -> None:
    skewed_img = load_document_image(SAMPLE_DIR / "sample_18_skewed_10deg.png")
    result = deskew_image(skewed_img)

    assert result.was_rotated
    # Image was rotated +10.5 deg CCW, so deskew correction should be near -10.5 deg
    assert -12.5 <= result.estimated_angle_deg <= -8.5
    assert result.image_bgr.shape == skewed_img.shape


def test_pdf_invoice_loading_and_pipeline() -> None:
    pipe = PreprocessingPipeline()
    res = pipe.process_file(SAMPLE_DIR / "sample_29_pdf_invoice.pdf")

    assert res.processed_bgr.ndim == 3
    assert res.processed_bgr.shape[0] > 400
    assert res.processed_bgr.shape[1] > 400
    assert not res.raw_quality.is_blurry
    assert res.latency_ms >= 0.0
