"""CRUD operations and live KPI aggregations over documents and audit_logs."""

from __future__ import annotations

from typing import Any

import numpy as np
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from src.db.models import AuditLog, Document
from src.verification.business_rules import evaluate_structured_payload_rules


def create_document(
    session: Session,
    *,
    filename: str,
    stored_image_path: str | None,
    annotated_image_path: str | None,
    status: str,
    backend_used: str,
    execution_provider: str,
    blur_score: float,
    skew_angle_deg: float,
    latency_ms: float,
    extracted_json: dict[str, Any],
    verification_json: dict[str, Any],
    ocr_regions_json: list[dict[str, Any]],
) -> Document:
    """Persist a newly processed document and write its initial system audit log."""
    doc = Document(
        filename=filename,
        stored_image_path=stored_image_path,
        annotated_image_path=annotated_image_path,
        status=status,
        initial_status=status,
        backend_used=backend_used,
        execution_provider=execution_provider,
        merchant_name=extracted_json.get("merchant_name"),
        receipt_date=extracted_json.get("date"),
        total_amount=extracted_json.get("total"),
        tax_amount=extracted_json.get("tax"),
        overall_confidence=float(verification_json.get("overall_confidence", 0.0)),
        min_field_confidence=float(verification_json.get("min_field_confidence", 0.0)),
        blur_score=float(blur_score),
        skew_angle_deg=float(skew_angle_deg),
        latency_ms=float(latency_ms),
        extracted_json=extracted_json,
        original_extracted_json=extracted_json,
        verification_json=verification_json,
        ocr_regions_json=ocr_regions_json,
    )
    session.add(doc)
    session.flush()

    log = AuditLog(
        document_id=doc.id,
        action="INGEST_AUTO_APPROVE" if status == "AUTO_APPROVED" else "INGEST_FLAG_REVIEW",
        reviewer="system",
        previous_status=None,
        new_status=status,
        changes_json={"flagged_fields": verification_json.get("flagged_fields", [])},
        notes=f"Processed via {backend_used} ({execution_provider}) in {latency_ms:.1f} ms.",
    )
    session.add(log)
    session.commit()
    session.refresh(doc)
    return doc


def get_document(session: Session, document_id: int) -> Document | None:
    return session.get(Document, document_id)


def list_documents(
    session: Session,
    *,
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[Document]:
    stmt = select(Document).order_by(desc(Document.created_at), desc(Document.id))
    if status and status != "ALL":
        stmt = stmt.where(Document.status == status)
    stmt = stmt.limit(limit).offset(offset)
    return list(session.scalars(stmt).all())


def _compute_field_diff(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    tracked_keys = ("merchant_name", "date", "receipt_no", "subtotal", "tax", "discount", "total", "line_items")
    for key in tracked_keys:
        if before.get(key) != after.get(key):
            diff[key] = {"before": before.get(key), "after": after.get(key)}
    return diff


def apply_hitl_review(
    session: Session,
    *,
    document_id: int,
    corrected_payload: dict[str, Any],
    reviewer: str = "operator",
    notes: str | None = None,
    approve: bool = True,
) -> Document:
    """Apply human-in-the-loop edits, re-verify math rules, update status, and record audit diff."""
    doc = session.get(Document, document_id)
    if doc is None:
        raise LookupError(f"Document id={document_id} not found.")

    before = dict(doc.extracted_json)
    merged = dict(doc.extracted_json)
    for key in ("merchant_name", "date", "receipt_no", "currency", "line_items", "subtotal", "tax", "discount", "total"):
        if key in corrected_payload and corrected_payload[key] is not None:
            merged[key] = corrected_payload[key]

    rule_check = evaluate_structured_payload_rules(merged)
    previous_status = doc.status
    if approve and rule_check.passed:
        new_status = "MANUALLY_APPROVED"
    elif approve:
        new_status = "MANUALLY_APPROVED_OVERRIDE"
    else:
        new_status = "NEEDS_REVIEW"

    updated_verification = dict(doc.verification_json)
    updated_verification["status"] = new_status
    updated_verification["passed_business_rules"] = rule_check.passed
    updated_verification["flagged_fields"] = [] if new_status.startswith("MANUALLY_APPROVED") else rule_check.flagged_fields
    updated_verification["flag_reasons"] = rule_check.reasons
    if rule_check.arithmetic is not None:
        updated_verification["arithmetic"] = rule_check.arithmetic.to_dict()

    changes = _compute_field_diff(before, merged)

    doc.extracted_json = merged
    doc.verification_json = updated_verification
    doc.merchant_name = merged.get("merchant_name")
    doc.receipt_date = merged.get("date")
    doc.total_amount = merged.get("total")
    doc.tax_amount = merged.get("tax")
    doc.status = new_status

    log = AuditLog(
        document_id=doc.id,
        action="HITL_REVIEW_APPROVE" if approve else "HITL_REVIEW_SAVE",
        reviewer=reviewer,
        previous_status=previous_status,
        new_status=new_status,
        changes_json=changes,
        notes=notes or ("Reviewed and confirmed via HITL UI." if approve else "Saved draft edits."),
    )
    session.add(log)
    session.commit()
    session.refresh(doc)
    return doc


def get_audit_logs(session: Session, document_id: int | None = None, limit: int = 50) -> list[AuditLog]:
    stmt = select(AuditLog).order_by(desc(AuditLog.created_at), desc(AuditLog.id))
    if document_id is not None:
        stmt = stmt.where(AuditLog.document_id == document_id)
    stmt = stmt.limit(limit)
    return list(session.scalars(stmt).all())


def compute_db_metrics(session: Session) -> dict[str, Any]:
    """Compute live operational KPIs across all persisted documents."""
    docs = list(session.scalars(select(Document)).all())
    total = len(docs)
    if total == 0:
        return {
            "total_documents": 0,
            "auto_approved_count": 0,
            "needs_review_count": 0,
            "manually_approved_count": 0,
            "auto_approval_rate": 0.0,
            "needs_review_rate": 0.0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "avg_confidence": 0.0,
            "backends_breakdown": {},
        }

    auto_initial = sum(1 for d in docs if d.initial_status == "AUTO_APPROVED")
    current_needs_review = sum(1 for d in docs if d.status == "NEEDS_REVIEW")
    manually_approved = sum(1 for d in docs if d.status.startswith("MANUALLY_APPROVED"))

    latencies = [float(d.latency_ms) for d in docs]
    confidences = [float(d.overall_confidence) for d in docs]

    backends: dict[str, int] = {}
    for d in docs:
        backends[d.backend_used] = backends.get(d.backend_used, 0) + 1

    return {
        "total_documents": total,
        "auto_approved_count": auto_initial,
        "needs_review_count": current_needs_review,
        "manually_approved_count": manually_approved,
        "auto_approval_rate": round((auto_initial / float(total)) * 100.0, 2),
        "needs_review_rate": round(((total - auto_initial) / float(total)) * 100.0, 2),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "avg_confidence": round(float(np.mean(confidences)) * 100.0, 2),
        "backends_breakdown": backends,
    }
