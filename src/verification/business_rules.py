"""Business logic cross-checks and AUTO_APPROVED vs NEEDS_REVIEW routing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.config import VerificationConfig
from src.models.base import ExtractedReceipt
from src.preprocessing.pipeline import PreprocessResult
from src.verification.confidence import ConfidenceCheckResult, evaluate_confidence

ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class ArithmeticCheckSummary:
    items_sum: float
    tax: float
    discount: float
    expected_total: float
    extracted_total: float | None
    discrepancy: float | None
    is_consistent: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "items_sum": round(self.items_sum, 2),
            "tax": round(self.tax, 2),
            "discount": round(self.discount, 2),
            "expected_total": round(self.expected_total, 2),
            "extracted_total": round(self.extracted_total, 2)
            if self.extracted_total is not None
            else None,
            "discrepancy": round(self.discrepancy, 2) if self.discrepancy is not None else None,
            "is_consistent": self.is_consistent,
        }


@dataclass
class BusinessRuleResult:
    passed: bool
    flagged_fields: list[str] = field(default_factory=list)
    reasons: dict[str, list[str]] = field(default_factory=dict)
    arithmetic: ArithmeticCheckSummary | None = None


@dataclass
class VerificationDecision:
    status: str  # "AUTO_APPROVED" | "NEEDS_REVIEW"
    passed_confidence: bool
    passed_business_rules: bool
    overall_confidence: float
    min_field_confidence: float
    flagged_fields: list[str]
    flag_reasons: dict[str, list[str]]
    arithmetic: ArithmeticCheckSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "passed_confidence": self.passed_confidence,
            "passed_business_rules": self.passed_business_rules,
            "overall_confidence": self.overall_confidence,
            "min_field_confidence": self.min_field_confidence,
            "flagged_fields": self.flagged_fields,
            "flag_reasons": self.flag_reasons,
            "arithmetic": self.arithmetic.to_dict(),
        }


def _validate_iso_date(date_str: str | None) -> bool:
    if not date_str:
        return False
    if not ISO_DATE_PATTERN.match(date_str):
        return False
    year, month, day = (int(part) for part in date_str.split("-"))
    return 2000 <= year <= 2035 and 1 <= month <= 12 and 1 <= day <= 31


def _currency_tolerance(currency: str | None, base_tolerance: float) -> float:
    """Allow 1-unit rounding tolerance for integer-unit currencies (VND, IDR, JPY)."""
    if (currency or "").upper() in {"VND", "IDR", "JPY", "KRW"}:
        return max(1.0, base_tolerance)
    return base_tolerance


def evaluate_business_rules(
    extracted: ExtractedReceipt,
    config: VerificationConfig | None = None,
) -> BusinessRuleResult:
    """Validate arithmetic consistency, required fields, and date/currency formatting."""
    cfg = config or VerificationConfig()
    tol = _currency_tolerance(extracted.currency, cfg.arithmetic_tolerance)

    flagged: list[str] = []
    reasons: dict[str, list[str]] = {}

    if cfg.require_merchant_name and not extracted.merchant_name.value:
        flagged.append("merchant_name")
        reasons.setdefault("merchant_name", []).append("Merchant name is missing.")

    if extracted.date.value is not None and not _validate_iso_date(str(extracted.date.value)):
        flagged.append("date")
        reasons.setdefault("date", []).append(
            f"Invalid date format '{extracted.date.value}' (expected YYYY-MM-DD)."
        )
    elif cfg.require_date and not extracted.date.value:
        flagged.append("date")
        reasons.setdefault("date", []).append("Receipt date is missing.")

    items_sum = round(sum(float(item.line_total) for item in extracted.line_items), 2)
    tax_val = round(float(extracted.tax.value or 0.0), 2)
    discount_val = round(float(extracted.discount.value or 0.0), 2)
    expected_total = round(items_sum + tax_val - discount_val, 2)
    extracted_total = (
        round(float(extracted.total.value), 2) if extracted.total.value is not None else None
    )

    # Check per-line quantity * unit_price == line_total
    for item in extracted.line_items:
        if item.line_total < 0 or item.unit_price < 0 or item.quantity <= 0:
            flagged.append("line_items")
            reasons.setdefault("line_items", []).append(
                f"Invalid negative/zero value on item '{item.name}'."
            )
            continue
        expected_line = round(item.quantity * item.unit_price, 2)
        if abs(expected_line - item.line_total) > tol:
            flagged.append("line_items")
            reasons.setdefault("line_items", []).append(
                f"Item '{item.name}' mismatch: {item.quantity} x {item.unit_price:.2f} != {item.line_total:.2f}."
            )

    # Check subtotal consistency if printed
    if extracted.subtotal.value is not None and extracted.line_items:
        sub_val = round(float(extracted.subtotal.value), 2)
        if abs(items_sum - sub_val) > tol:
            flagged.extend(["subtotal", "line_items"])
            reasons.setdefault("subtotal", []).append(
                f"Subtotal ({sub_val:.2f}) != sum of line items ({items_sum:.2f})."
            )

    # Primary arithmetic cross-check: sum(line_items) + tax - discount == total
    discrepancy: float | None = None
    is_consistent = False
    if extracted_total is None:
        if cfg.require_total:
            flagged.append("total")
            reasons.setdefault("total", []).append("Total amount is missing.")
    elif not extracted.line_items:
        flagged.extend(["line_items", "total"])
        reasons.setdefault("line_items", []).append(
            "Cannot cross-check total because no line items were parsed."
        )
    else:
        discrepancy = round(extracted_total - expected_total, 2)
        is_consistent = abs(discrepancy) <= tol
        if not is_consistent:
            flagged.extend(["total", "line_items"])
            msg = (
                f"Arithmetic cross-check failed: sum(items)={items_sum:.2f} + tax={tax_val:.2f}"
                f" - discount={discount_val:.2f} = {expected_total:.2f}, but extracted total is "
                f"{extracted_total:.2f} (diff={discrepancy:+.2f})."
            )
            reasons.setdefault("total", []).append(msg)
            reasons.setdefault("line_items", []).append(
                "Verify line item prices against printed total."
            )

    arithmetic = ArithmeticCheckSummary(
        items_sum=items_sum,
        tax=tax_val,
        discount=discount_val,
        expected_total=expected_total,
        extracted_total=extracted_total,
        discrepancy=discrepancy,
        is_consistent=is_consistent,
    )

    unique_flagged = list(dict.fromkeys(flagged))
    return BusinessRuleResult(
        passed=len(unique_flagged) == 0,
        flagged_fields=unique_flagged,
        reasons=reasons,
        arithmetic=arithmetic,
    )


def evaluate_structured_payload_rules(
    payload: dict[str, Any],
    tolerance: float = 0.01,
) -> BusinessRuleResult:
    """Re-verify a human-edited JSON payload during HITL review submission."""
    tol = _currency_tolerance(payload.get("currency"), tolerance)
    items = payload.get("line_items") or []
    items_sum = round(sum(float(i.get("line_total", 0.0)) for i in items), 2)
    tax_val = round(float(payload.get("tax") or 0.0), 2)
    discount_val = round(float(payload.get("discount") or 0.0), 2)
    expected_total = round(items_sum + tax_val - discount_val, 2)
    raw_total = payload.get("total")
    extracted_total = round(float(raw_total), 2) if raw_total is not None else None

    flagged: list[str] = []
    reasons: dict[str, list[str]] = {}
    if not payload.get("merchant_name"):
        flagged.append("merchant_name")
        reasons.setdefault("merchant_name", []).append("Merchant name is required.")

    discrepancy: float | None = None
    is_consistent = False
    if extracted_total is None:
        flagged.append("total")
        reasons.setdefault("total", []).append("Total amount is required.")
    else:
        discrepancy = round(extracted_total - expected_total, 2)
        is_consistent = abs(discrepancy) <= tol
        if not is_consistent:
            flagged.extend(["total", "line_items"])
            reasons.setdefault("total", []).append(
                f"Edited values still mismatch: expected {expected_total:.2f}, got {extracted_total:.2f} (diff={discrepancy:+.2f})."
            )

    arithmetic = ArithmeticCheckSummary(
        items_sum=items_sum,
        tax=tax_val,
        discount=discount_val,
        expected_total=expected_total,
        extracted_total=extracted_total,
        discrepancy=discrepancy,
        is_consistent=is_consistent,
    )
    return BusinessRuleResult(
        passed=len(flagged) == 0,
        flagged_fields=list(dict.fromkeys(flagged)),
        reasons=reasons,
        arithmetic=arithmetic,
    )


class VerificationEngine:
    """Combines confidence gating and business-rule cross-checks into routing decisions."""

    def __init__(self, config: VerificationConfig | None = None) -> None:
        self.config = config or VerificationConfig()

    def verify(
        self,
        extracted: ExtractedReceipt,
        preprocess: PreprocessResult | None = None,
    ) -> VerificationDecision:
        conf_res: ConfidenceCheckResult = evaluate_confidence(extracted, preprocess, self.config)
        rule_res: BusinessRuleResult = evaluate_business_rules(extracted, self.config)

        merged_reasons: dict[str, list[str]] = {}
        for source in (conf_res.reasons, rule_res.reasons):
            for field_key, msgs in source.items():
                merged_reasons.setdefault(field_key, []).extend(msgs)

        flagged = list(dict.fromkeys(conf_res.low_confidence_fields + rule_res.flagged_fields))
        status = "AUTO_APPROVED" if (conf_res.passed and rule_res.passed) else "NEEDS_REVIEW"

        assert rule_res.arithmetic is not None
        return VerificationDecision(
            status=status,
            passed_confidence=conf_res.passed,
            passed_business_rules=rule_res.passed,
            overall_confidence=conf_res.overall_confidence,
            min_field_confidence=conf_res.min_field_confidence,
            flagged_fields=flagged,
            flag_reasons=merged_reasons,
            arithmetic=rule_res.arithmetic,
        )
