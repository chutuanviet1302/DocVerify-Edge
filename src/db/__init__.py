"""SQLAlchemy database layer for extracted documents and HITL audit logs."""

from src.db.crud import (
    apply_hitl_review,
    compute_db_metrics,
    create_document,
    get_audit_logs,
    get_document,
    list_documents,
)
from src.db.database import Base, create_db_engine, get_session_factory, init_db
from src.db.models import AuditLog, Document

__all__ = [
    "AuditLog",
    "Base",
    "Document",
    "apply_hitl_review",
    "compute_db_metrics",
    "create_db_engine",
    "create_document",
    "get_audit_logs",
    "get_document",
    "get_session_factory",
    "init_db",
    "list_documents",
]
