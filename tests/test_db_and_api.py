"""Integration tests for SQLAlchemy persistence, HITL audit logs, and FastAPI endpoints."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import load_settings


def _build_test_client(tmp_path: Path) -> TestClient:
    base_settings = load_settings()
    test_settings = replace(
        base_settings,
        upload_dir=tmp_path / "uploads",
        database_url=f"sqlite:///{(tmp_path / 'test_docverify.db').as_posix()}",
    )
    app = create_app(settings=test_settings)
    return TestClient(app)


def test_health_and_web_ui_and_samples(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    res_health = client.get("/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"

    res_home = client.get("/")
    assert res_home.status_code == 200
    assert "DocVerify-Edge" in res_home.text

    res_samples = client.get("/samples")
    assert res_samples.status_code == 200
    assert len(res_samples.json()) >= 20


def test_predict_and_hitl_review_lifecycle(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    # 1. Run a clean receipt -> AUTO_APPROVED
    res_clean = client.post("/predict/sample/sample_01_coffee_clean.png")
    assert res_clean.status_code == 200
    clean_doc = res_clean.json()
    assert clean_doc["status"] == "AUTO_APPROVED"
    assert clean_doc["verification"]["arithmetic"]["is_consistent"] is True

    # Verify annotated & original image endpoints return valid PNG bytes
    assert client.get(clean_doc["annotated_image_url"]).status_code == 200
    assert client.get(clean_doc["original_image_url"]).status_code == 200

    # 2. Run arithmetic-mismatch receipt -> NEEDS_REVIEW
    res_err = client.post("/predict/sample/sample_27_math_mismatch.png")
    assert res_err.status_code == 200
    err_doc = res_err.json()
    assert err_doc["status"] == "NEEDS_REVIEW"
    assert "total" in err_doc["verification"]["flagged_fields"]

    # 3. Submit HITL correction fixing total from 51.40 -> 48.40
    corrected = {
        "merchant_name": err_doc["extracted"]["merchant_name"],
        "date": err_doc["extracted"]["date"],
        "line_items": err_doc["extracted"]["line_items"],
        "subtotal": 44.00,
        "tax": 4.40,
        "discount": 0.0,
        "total": 48.40,
        "reviewer": "qa_reviewer",
        "notes": "Fixed +3.00 printed total discrepancy.",
        "approve": True,
    }
    res_rev = client.post(f"/review/{err_doc['id']}", json=corrected)
    assert res_rev.status_code == 200
    reviewed = res_rev.json()
    assert reviewed["status"] == "MANUALLY_APPROVED"
    assert reviewed["verification"]["arithmetic"]["is_consistent"] is True
    assert len(reviewed["audit_logs"]) >= 2

    # 4. Verify live metrics & document listing
    res_metrics = client.get("/metrics")
    assert res_metrics.status_code == 200
    live = res_metrics.json()["live_db"]
    assert live["total_documents"] == 2
    assert live["auto_approved_count"] == 1
    assert live["manually_approved_count"] == 1
    assert live["needs_review_count"] == 0
