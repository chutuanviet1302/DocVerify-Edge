"""Strict Pydantic v2 request/response schemas for DocVerify-Edge FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class LineItemSchema(BaseModel):
    name: str
    quantity: int = Field(default=1, ge=1)
    unit_price: float = Field(ge=0.0)
    line_total: float = Field(ge=0.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    bbox: list[int] | None = None


class ArithmeticSummarySchema(BaseModel):
    items_sum: float
    tax: float
    discount: float
    expected_total: float
    extracted_total: float | None = None
    discrepancy: float | None = None
    is_consistent: bool


class VerificationSchema(BaseModel):
    status: str
    passed_confidence: bool
    passed_business_rules: bool
    overall_confidence: float
    min_field_confidence: float
    flagged_fields: list[str] = Field(default_factory=list)
    flag_reasons: dict[str, list[str]] = Field(default_factory=dict)
    arithmetic: ArithmeticSummarySchema


class ExtractedDataSchema(BaseModel):
    merchant_name: str | None = None
    date: str | None = None
    receipt_no: str | None = None
    currency: str = "USD"
    line_items: list[LineItemSchema] = Field(default_factory=list)
    subtotal: float | None = None
    tax: float = 0.0
    discount: float = 0.0
    total: float | None = None
    field_confidences: dict[str, float] = Field(default_factory=dict)
    field_bboxes: dict[str, list[int] | None] = Field(default_factory=dict)


class AuditLogSchema(BaseModel):
    id: int
    document_id: int
    action: str
    reviewer: str
    previous_status: str | None = None
    new_status: str
    changes_json: dict[str, Any] = Field(default_factory=dict)
    notes: str | None = None
    created_at: datetime


class DocumentDetailResponse(BaseModel):
    id: int
    filename: str
    status: str
    initial_status: str
    backend_used: str
    execution_provider: str
    blur_score: float
    skew_angle_deg: float
    latency_ms: float
    preprocessing_warnings: list[str] = Field(default_factory=list)
    extracted: ExtractedDataSchema
    verification: VerificationSchema
    original_image_url: str | None = None
    annotated_image_url: str | None = None
    ocr_regions: list[dict[str, Any]] = Field(default_factory=list)
    audit_logs: list[AuditLogSchema] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class DocumentSummaryItem(BaseModel):
    id: int
    filename: str
    merchant_name: str | None = None
    receipt_date: str | None = None
    total_amount: float | None = None
    status: str
    initial_status: str
    overall_confidence: float
    blur_score: float
    skew_angle_deg: float
    latency_ms: float
    backend_used: str
    flagged_fields: list[str] = Field(default_factory=list)
    created_at: datetime


class ReviewRequest(BaseModel):
    merchant_name: str | None = None
    date: str | None = None
    receipt_no: str | None = None
    currency: str | None = None
    line_items: list[LineItemSchema] | None = None
    subtotal: float | None = None
    tax: float | None = None
    discount: float | None = None
    total: float | None = None
    reviewer: str = Field(default="operator", min_length=1, max_length=128)
    notes: str | None = None
    approve: bool = True


class SampleReceiptItem(BaseModel):
    receipt_id: str
    filename: str
    merchant_name: str
    layout: str = "standard"
    degradation: str
    expected_status: str
    notes: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    default_backend: str
    ort_providers: list[str]
    cuda_available: bool
    gpu_name: str | None = None
    database_dialect: str


class MetricsResponse(BaseModel):
    live_db: dict[str, Any]
    benchmark_report: dict[str, Any] | None = None
    failure_taxonomy: dict[str, Any] | None = None
    cord_benchmark_report: dict[str, Any] | None = None
    cord_failure_taxonomy: dict[str, Any] | None = None
    kie_ab_comparison: dict[str, Any] | None = None
    spatial_kie_training: dict[str, Any] | None = None
