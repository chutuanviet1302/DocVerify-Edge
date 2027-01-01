"""Field-level OCR confidence checking and image quality gating."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.config import VerificationConfig
from src.models.base import ExtractedReceipt
from src.preprocessing.pipeline import PreprocessResult


@dataclass
class ConfidenceCheckResult:
    passed: bool
    overall_confidence: float
    min_field_confidence: float
    low_confidence_fields: list[str] = field(default_factory=list)
    reasons: dict[str, list[str]] = field(default_factory=dict)


def evaluate_confidence(
    extracted: ExtractedReceipt,
    preprocess: PreprocessResult | None = None,
    config: VerificationConfig | None = None,
) -> ConfidenceCheckResult:
    """Verify every critical extracted field meets the configured confidence threshold."""
    cfg = config or VerificationConfig()
    threshold = cfg.confidence_threshold

    low_fields: list[str] = []
    reasons: dict[str, list[str]] = {}
    scores: list[float] = []

    field_checks = [
        ("merchant_name", extracted.merchant_name.value, extracted.merchant_name.confidence, cfg.require_merchant_name),
        ("date", extracted.date.value, extracted.date.confidence, cfg.require_date),
        ("tax", extracted.tax.value, extracted.tax.confidence, False),
        ("total", extracted.total.value, extracted.total.confidence, cfg.require_total),
    ]

    for field_name, value, conf, is_required in field_checks:
        if value is None and not is_required:
            continue
        scores.append(conf)
        if conf < threshold:
            low_fields.append(field_name)
            reasons.setdefault(field_name, []).append(
                f"Low OCR confidence ({conf:.2%} < {threshold:.0%})."
            )

    if extracted.line_items:
        item_confs = [item.confidence for item in extracted.line_items]
        scores.extend(item_confs)
        low_items = [
            f"'{item.name}' ({item.confidence:.2%})"
            for item in extracted.line_items
            if item.confidence < threshold
        ]
        if low_items:
            low_fields.append("line_items")
            reasons.setdefault("line_items", []).append(
                f"Low confidence line item(s): {', '.join(low_items)}."
            )
    else:
        scores.append(0.0)
        low_fields.append("line_items")
        reasons.setdefault("line_items", []).append("No line items detected.")

    # Gate on image quality warnings from OpenCV preprocessing
    if preprocess is not None:
        if preprocess.raw_quality.is_blurry:
            low_fields.append("image_quality")
            reasons.setdefault("image_quality", []).append(
                f"Image blur warning (Laplacian variance={preprocess.raw_quality.blur_score:.1f})."
            )
        if preprocess.raw_quality.is_low_contrast:
            low_fields.append("image_quality")
            reasons.setdefault("image_quality", []).append(
                f"Low contrast / faded thermal print (std={preprocess.raw_quality.contrast_std:.1f})."
            )
        if abs(preprocess.skew_angle_deg) > cfg.max_skew_warning_deg:
            low_fields.append("image_quality")
            reasons.setdefault("image_quality", []).append(
                f"High receipt skew ({preprocess.skew_angle_deg:+.1f} deg > {cfg.max_skew_warning_deg:.0f} deg)."
            )

    unique_low_fields = list(dict.fromkeys(low_fields))
    overall_conf = sum(scores) / len(scores) if scores else 0.0
    min_conf = min(scores) if scores else 0.0

    return ConfidenceCheckResult(
        passed=len(unique_low_fields) == 0,
        overall_confidence=round(overall_conf, 4),
        min_field_confidence=round(min_conf, 4),
        low_confidence_fields=unique_low_fields,
        reasons=reasons,
    )
