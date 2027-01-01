"""Verification, confidence routing, business rules, evaluation metrics, and failure taxonomy."""

from src.verification.business_rules import (
    ArithmeticCheckSummary,
    BusinessRuleResult,
    VerificationDecision,
    VerificationEngine,
    evaluate_business_rules,
)
from src.verification.confidence import ConfidenceCheckResult, evaluate_confidence
from src.verification.failure_taxonomy import (
    FAILURE_CATEGORIES,
    FailureTaxonomyEntry,
    classify_failure,
    summarize_failure_taxonomy,
)
from src.verification.metrics import (
    DatasetEvaluationSummary,
    compute_cer,
    compute_entity_f1,
    compute_wer,
    evaluate_predictions,
)

__all__ = [
    "FAILURE_CATEGORIES",
    "ArithmeticCheckSummary",
    "BusinessRuleResult",
    "ConfidenceCheckResult",
    "DatasetEvaluationSummary",
    "FailureTaxonomyEntry",
    "VerificationDecision",
    "VerificationEngine",
    "classify_failure",
    "compute_cer",
    "compute_entity_f1",
    "compute_wer",
    "evaluate_business_rules",
    "evaluate_confidence",
    "evaluate_predictions",
    "summarize_failure_taxonomy",
]
