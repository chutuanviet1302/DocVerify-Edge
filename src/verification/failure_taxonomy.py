"""Failure Taxonomy classifier categorizing OCR/KIE errors into 4 root-cause classes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FAILURE_CATEGORIES = (
    "Motion/Focus Blur",
    "Low Contrast / Shadow",
    "Complex Layout / Skew",
    "Font / Symbol Confusion",
)


@dataclass
class FailureTaxonomyEntry:
    receipt_id: str
    category: str
    reason: str
    blur_score: float
    contrast_std: float
    skew_angle_deg: float
    predicted_status: str
    was_caught_by_verification: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "category": self.category,
            "reason": self.reason,
            "blur_score": round(self.blur_score, 2),
            "contrast_std": round(self.contrast_std, 2),
            "skew_angle_deg": round(self.skew_angle_deg, 2),
            "predicted_status": self.predicted_status,
            "was_caught_by_verification": self.was_caught_by_verification,
        }


def classify_failure(
    receipt_id: str,
    blur_score: float,
    contrast_std: float,
    is_low_contrast: bool,
    skew_angle_deg: float,
    predicted_status: str,
    error_reason: str,
    blur_threshold: float = 80.0,
) -> FailureTaxonomyEntry:
    """Assign a root-cause failure category from preprocessing signals and extraction errors."""
    if blur_score < blur_threshold:
        category = "Motion/Focus Blur"
    elif is_low_contrast or contrast_std < 22.0:
        category = "Low Contrast / Shadow"
    elif abs(skew_angle_deg) > 12.0:
        category = "Complex Layout / Skew"
    else:
        category = "Font / Symbol Confusion"

    return FailureTaxonomyEntry(
        receipt_id=receipt_id,
        category=category,
        reason=error_reason,
        blur_score=blur_score,
        contrast_std=contrast_std,
        skew_angle_deg=skew_angle_deg,
        predicted_status=predicted_status,
        was_caught_by_verification=(predicted_status == "NEEDS_REVIEW"),
    )


def summarize_failure_taxonomy(entries: list[FailureTaxonomyEntry]) -> list[dict[str, Any]]:
    """Aggregate failure counts and percentage breakdown across the 4 taxonomy categories."""
    total = len(entries)
    summary: list[dict[str, Any]] = []
    for category in FAILURE_CATEGORIES:
        matched = [e for e in entries if e.category == category]
        count = len(matched)
        caught = sum(1 for e in matched if e.was_caught_by_verification)
        pct = round((count / total) * 100.0, 2) if total > 0 else 0.0
        summary.append(
            {
                "category": category,
                "count": count,
                "percentage": pct,
                "caught_by_verification": caught,
                "sample_ids": [e.receipt_id for e in matched[:5]],
            }
        )
    return summary
