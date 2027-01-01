"""OCR & Business ROI evaluation metrics: CER, WER, Entity F1, Auto-Approval Rate, Error Catch Rate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rapidfuzz.distance import Levenshtein


@dataclass
class DatasetEvaluationSummary:
    num_documents: int
    cer: float
    wer: float
    entity_precision: float
    entity_recall: float
    entity_f1: float
    auto_approval_rate: float
    needs_review_rate: float
    error_catch_rate: float
    false_alarm_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_documents": self.num_documents,
            "cer": round(self.cer, 4),
            "wer": round(self.wer, 4),
            "entity_precision": round(self.entity_precision, 4),
            "entity_recall": round(self.entity_recall, 4),
            "entity_f1": round(self.entity_f1 * 100.0, 2),
            "auto_approval_rate": round(self.auto_approval_rate * 100.0, 2),
            "needs_review_rate": round(self.needs_review_rate * 100.0, 2),
            "error_catch_rate": round(self.error_catch_rate * 100.0, 2),
            "false_alarm_rate": round(self.false_alarm_rate * 100.0, 2),
        }


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (edit_distance / len(reference))."""
    ref = reference.strip().upper()
    hyp = hypothesis.strip().upper()
    if not ref:
        return 0.0 if not hyp else 1.0
    dist = Levenshtein.distance(ref, hyp)
    return min(1.0, dist / float(len(ref)))


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate at token level."""
    ref_words = reference.strip().upper().split()
    hyp_words = hypothesis.strip().upper().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    dist = Levenshtein.distance(ref_words, hyp_words)
    return min(1.0, dist / float(len(ref_words)))


def _normalize_text_key(text: Any) -> str:
    return "".join(ch for ch in str(text or "").upper() if ch.isalnum())


def _entity_set(
    record: dict[str, Any],
    *,
    include_merchant: bool = True,
    include_date: bool = True,
) -> set[tuple[str, str]]:
    """Flatten structured receipt fields into normalized (field, value) pairs for Entity F1."""
    entities: set[tuple[str, str]] = set()
    if include_merchant and record.get("merchant_name"):
        entities.add(("merchant_name", _normalize_text_key(record["merchant_name"])))
    if include_date and record.get("date"):
        entities.add(("date", str(record["date"]).strip()))
    if record.get("tax") is not None and float(record.get("tax") or 0.0) > 0.0:
        entities.add(("tax", f"{float(record['tax']):.2f}"))
    if record.get("total") is not None:
        entities.add(("total", f"{float(record['total']):.2f}"))
    for item in record.get("line_items") or []:
        name = _normalize_text_key(item.get("name", ""))
        price = f"{float(item.get('line_total', 0.0)):.2f}"
        entities.add(("line_item", f"{name}|{price}"))
    return entities


def compute_entity_f1(
    ground_truth_records: list[dict[str, Any]],
    predicted_records: list[dict[str, Any]],
) -> tuple[float, float, float]:
    """Compute micro-averaged Precision, Recall, and F1 over annotated receipt entities."""
    tp = fp = fn = 0
    for gt, pred in zip(ground_truth_records, predicted_records, strict=False):
        has_merchant_gt = gt.get("merchant_name") is not None
        has_date_gt = gt.get("date") is not None
        gt_set = _entity_set(gt, include_merchant=has_merchant_gt, include_date=has_date_gt)
        pred_set = _entity_set(pred, include_merchant=has_merchant_gt, include_date=has_date_gt)
        tp += len(gt_set & pred_set)
        fp += len(pred_set - gt_set)
        fn += len(gt_set - pred_set)

    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_predictions(
    ground_truth_records: list[dict[str, Any]],
    predicted_records: list[dict[str, Any]],
    predicted_statuses: list[str],
) -> DatasetEvaluationSummary:
    """Evaluate end-to-end OCR quality + verification business ROI metrics."""
    n = len(ground_truth_records)
    if n == 0:
        return DatasetEvaluationSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    cer_scores: list[float] = []
    wer_scores: list[float] = []
    auto_approved_count = 0
    erroneous_docs = 0
    caught_errors = 0
    clean_docs = 0
    false_alarms = 0

    for gt, pred, status in zip(ground_truth_records, predicted_records, predicted_statuses, strict=False):
        gt_text = " ".join(
            [
                str(gt.get("merchant_name") or ""),
                str(gt.get("date") or ""),
                *[str(i.get("name", "")) for i in gt.get("line_items") or []],
                f"{float(gt.get('total') or 0.0):.2f}",
            ]
        )
        pred_text = " ".join(
            [
                str(pred.get("merchant_name") or ""),
                str(pred.get("date") or ""),
                *[str(i.get("name", "")) for i in pred.get("line_items") or []],
                f"{float(pred.get('total') or 0.0):.2f}",
            ]
        )
        cer_scores.append(compute_cer(gt_text, pred_text))
        wer_scores.append(compute_wer(gt_text, pred_text))

        if status == "AUTO_APPROVED":
            auto_approved_count += 1

        # A document is considered erroneous if extracted values differ from true_total/entities
        # OR if the printed receipt itself had an intentional arithmetic discrepancy
        has_merchant_gt = gt.get("merchant_name") is not None
        has_date_gt = gt.get("date") is not None
        gt_set = _entity_set(gt, include_merchant=has_merchant_gt, include_date=has_date_gt)
        pred_set = _entity_set(pred, include_merchant=has_merchant_gt, include_date=has_date_gt)
        has_extraction_error = gt_set != pred_set
        has_source_math_error = (
            gt.get("true_total") is not None
            and gt.get("total") is not None
            and abs(float(gt["true_total"]) - float(gt["total"])) > 0.01
        )
        is_problematic = has_extraction_error or has_source_math_error or gt.get("expected_status") == "NEEDS_REVIEW"

        if is_problematic:
            erroneous_docs += 1
            if status == "NEEDS_REVIEW":
                caught_errors += 1
        else:
            clean_docs += 1
            if status == "NEEDS_REVIEW":
                false_alarms += 1

    precision, recall, f1 = compute_entity_f1(ground_truth_records, predicted_records)
    auto_rate = auto_approved_count / float(n)
    review_rate = 1.0 - auto_rate
    error_catch_rate = (caught_errors / float(erroneous_docs)) if erroneous_docs > 0 else 1.0
    false_alarm_rate = (false_alarms / float(clean_docs)) if clean_docs > 0 else 0.0

    return DatasetEvaluationSummary(
        num_documents=n,
        cer=sum(cer_scores) / len(cer_scores),
        wer=sum(wer_scores) / len(wer_scores),
        entity_precision=precision,
        entity_recall=recall,
        entity_f1=f1,
        auto_approval_rate=auto_rate,
        needs_review_rate=review_rate,
        error_catch_rate=error_catch_rate,
        false_alarm_rate=false_alarm_rate,
    )
