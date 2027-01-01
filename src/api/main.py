"""FastAPI application serving DocVerify-Edge REST API and integrated Web Demo UI."""

from __future__ import annotations

import json
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Any

import cv2
import onnxruntime as ort
import torch
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from src.api.schemas import (
    AuditLogSchema,
    DocumentDetailResponse,
    DocumentSummaryItem,
    ExtractedDataSchema,
    HealthResponse,
    MetricsResponse,
    ReviewRequest,
    SampleReceiptItem,
    VerificationSchema,
)
from src.config import AppSettings, load_settings
from src.db import (
    Document,
    apply_hitl_review,
    compute_db_metrics,
    create_db_engine,
    create_document,
    get_audit_logs,
    get_document,
    get_session_factory,
    init_db,
    list_documents,
)
from src.pipeline import DocVerifyPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _serialize_document(
    doc: Document,
    preprocessing_warnings: list[str] | None = None,
) -> DocumentDetailResponse:
    logs = [
        AuditLogSchema(
            id=log.id,
            document_id=log.document_id,
            action=log.action,
            reviewer=log.reviewer,
            previous_status=log.previous_status,
            new_status=log.new_status,
            changes_json=log.changes_json or {},
            notes=log.notes,
            created_at=log.created_at,
        )
        for log in (doc.audit_logs or [])
    ]
    return DocumentDetailResponse(
        id=doc.id,
        filename=doc.filename,
        status=doc.status,
        initial_status=doc.initial_status,
        backend_used=doc.backend_used,
        execution_provider=doc.execution_provider,
        blur_score=doc.blur_score,
        skew_angle_deg=doc.skew_angle_deg,
        latency_ms=doc.latency_ms,
        preprocessing_warnings=preprocessing_warnings or [],
        extracted=ExtractedDataSchema.model_validate(doc.extracted_json),
        verification=VerificationSchema.model_validate(doc.verification_json),
        original_image_url=f"/documents/{doc.id}/image" if doc.stored_image_path else None,
        annotated_image_url=f"/documents/{doc.id}/annotated" if doc.annotated_image_path else None,
        ocr_regions=doc.ocr_regions_json or [],
        audit_logs=logs,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def create_app(
    settings: AppSettings | None = None,
    pipeline: DocVerifyPipeline | None = None,
) -> FastAPI:
    """Application factory enabling clean dependency injection for production and pytest."""
    cfg = settings or load_settings()
    cfg.upload_dir.mkdir(parents=True, exist_ok=True)
    cfg.eval_dir.mkdir(parents=True, exist_ok=True)

    engine = create_db_engine(cfg.database_url)
    init_db(engine)
    session_factory = get_session_factory(engine)
    active_pipeline = pipeline or DocVerifyPipeline(cfg)

    app = FastAPI(
        title=cfg.name,
        version=cfg.version,
        description="On-premise Receipt/Invoice OCR, Verification & HITL API optimized for Edge GPUs.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def get_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    def _run_and_persist(
        raw_bytes: bytes,
        filename: str,
        backend: str | None,
        db: Session,
    ) -> DocumentDetailResponse:
        try:
            result = active_pipeline.run_bytes(raw_bytes, filename, backend=backend)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

        token = uuid.uuid4().hex[:10]
        orig_path = cfg.upload_dir / f"{token}_original.png"
        ann_path = cfg.upload_dir / f"{token}_annotated.png"
        cv2.imwrite(str(orig_path), result.preprocess.original_bgr)
        cv2.imwrite(str(ann_path), result.annotated_bgr)

        doc = create_document(
            db,
            filename=filename,
            stored_image_path=str(orig_path),
            annotated_image_path=str(ann_path),
            status=result.verification.status,
            backend_used=result.ocr.backend_used,
            execution_provider=result.ocr.execution_provider,
            blur_score=result.preprocess.raw_quality.blur_score,
            skew_angle_deg=result.preprocess.skew_angle_deg,
            latency_ms=result.total_latency_ms,
            extracted_json=result.ocr.extracted.to_structured_dict(),
            verification_json=result.verification.to_dict(),
            ocr_regions_json=[r.to_dict() for r in result.ocr.extracted.raw_regions],
        )
        warnings = list(result.preprocess.warnings) + list(result.ocr.warnings)
        return _serialize_document(doc, preprocessing_warnings=warnings)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_web_demo() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse(
                "<h1>DocVerify-Edge API</h1><p>Open <a href='/docs'>/docs</a> for Swagger UI.</p>"
            )
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        return HealthResponse(
            status="ok",
            app_name=cfg.name,
            version=cfg.version,
            default_backend=cfg.inference.backend,
            ort_providers=ort.get_available_providers(),
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
            database_dialect=engine.dialect.name,
        )

    @app.get("/samples", response_model=list[SampleReceiptItem])
    def get_samples() -> list[SampleReceiptItem]:
        gt_path = cfg.sample_dir / "ground_truth.json"
        if not gt_path.exists():
            return []
        records = json.loads(gt_path.read_text(encoding="utf-8"))
        return [
            SampleReceiptItem(
                receipt_id=r["receipt_id"],
                filename=r["filename"],
                merchant_name=r.get("merchant_name") or "Unknown",
                layout=r.get("layout", "standard"),
                degradation=r.get("degradation", "clean"),
                expected_status=r.get("expected_status", "AUTO_APPROVED"),
                notes=r.get("notes", ""),
            )
            for r in records
        ]

    @app.post("/predict", response_model=DocumentDetailResponse)
    async def predict_document(
        file: UploadFile = File(...),
        backend: str | None = Form(default=None),
        db: Session = Depends(get_db),
    ) -> DocumentDetailResponse:
        filename = file.filename or "uploaded_receipt.png"
        raw_bytes = await file.read()
        return _run_and_persist(raw_bytes, filename, backend=backend, db=db)

    @app.post("/predict/sample/{filename}", response_model=DocumentDetailResponse)
    def predict_sample(
        filename: str,
        backend: str | None = Query(default=None),
        db: Session = Depends(get_db),
    ) -> DocumentDetailResponse:
        safe_name = Path(filename).name
        sample_path = cfg.sample_dir / safe_name
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail=f"Sample receipt '{safe_name}' not found.")
        return _run_and_persist(sample_path.read_bytes(), safe_name, backend=backend, db=db)

    @app.get("/documents", response_model=list[DocumentSummaryItem])
    def get_documents_list(
        status: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        db: Session = Depends(get_db),
    ) -> list[DocumentSummaryItem]:
        docs = list_documents(db, status=status, limit=limit, offset=offset)
        return [
            DocumentSummaryItem(
                id=d.id,
                filename=d.filename,
                merchant_name=d.merchant_name,
                receipt_date=d.receipt_date,
                total_amount=d.total_amount,
                status=d.status,
                initial_status=d.initial_status,
                overall_confidence=d.overall_confidence,
                blur_score=d.blur_score,
                skew_angle_deg=d.skew_angle_deg,
                latency_ms=d.latency_ms,
                backend_used=d.backend_used,
                flagged_fields=list((d.verification_json or {}).get("flagged_fields", [])),
                created_at=d.created_at,
            )
            for d in docs
        ]

    @app.get("/documents/{document_id}", response_model=DocumentDetailResponse)
    def get_document_detail(
        document_id: int,
        db: Session = Depends(get_db),
    ) -> DocumentDetailResponse:
        doc = get_document(db, document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document {document_id} not found.")
        return _serialize_document(doc)

    @app.get("/documents/{document_id}/image")
    def get_original_image(document_id: int, db: Session = Depends(get_db)) -> FileResponse:
        doc = get_document(db, document_id)
        if doc is None or not doc.stored_image_path or not Path(doc.stored_image_path).exists():
            raise HTTPException(status_code=404, detail="Original image not found.")
        return FileResponse(doc.stored_image_path, media_type="image/png")

    @app.get("/documents/{document_id}/annotated")
    def get_annotated_image(document_id: int, db: Session = Depends(get_db)) -> FileResponse:
        doc = get_document(db, document_id)
        if doc is None or not doc.annotated_image_path or not Path(doc.annotated_image_path).exists():
            raise HTTPException(status_code=404, detail="Annotated image not found.")
        return FileResponse(doc.annotated_image_path, media_type="image/png")

    @app.post("/review/{document_id}", response_model=DocumentDetailResponse)
    def submit_hitl_review(
        document_id: int,
        payload: ReviewRequest,
        db: Session = Depends(get_db),
    ) -> DocumentDetailResponse:
        corrected = payload.model_dump(exclude={"reviewer", "notes", "approve"}, exclude_none=True)
        try:
            updated = apply_hitl_review(
                db,
                document_id=document_id,
                corrected_payload=corrected,
                reviewer=payload.reviewer,
                notes=payload.notes,
                approve=payload.approve,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _serialize_document(updated)

    @app.get("/audit-logs", response_model=list[AuditLogSchema])
    def list_recent_audit_logs(
        document_id: int | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        db: Session = Depends(get_db),
    ) -> list[AuditLogSchema]:
        logs = get_audit_logs(db, document_id=document_id, limit=limit)
        return [
            AuditLogSchema(
                id=log.id,
                document_id=log.document_id,
                action=log.action,
                reviewer=log.reviewer,
                previous_status=log.previous_status,
                new_status=log.new_status,
                changes_json=log.changes_json or {},
                notes=log.notes,
                created_at=log.created_at,
            )
            for log in logs
        ]

    @app.get("/metrics", response_model=MetricsResponse)
    def get_metrics(db: Session = Depends(get_db)) -> MetricsResponse:
        return MetricsResponse(
            live_db=compute_db_metrics(db),
            benchmark_report=_read_json_if_exists(cfg.eval_dir / "benchmark_summary.json"),
            failure_taxonomy=_read_json_if_exists(cfg.eval_dir / "failure_taxonomy.json"),
            cord_benchmark_report=_read_json_if_exists(cfg.eval_dir / "cord_benchmark_summary.json"),
            cord_failure_taxonomy=_read_json_if_exists(cfg.eval_dir / "cord_failure_taxonomy.json"),
            kie_ab_comparison=_read_json_if_exists(cfg.eval_dir / "kie_ab_comparison.json"),
            spatial_kie_training=_read_json_if_exists(cfg.eval_dir / "spatial_kie_training_summary.json"),
        )

    return app


app = create_app()
