"""Controlled A/B evaluation: Rule-Based KIE vs Learned SpatialLayoutKIE (ONNX) on identical OCR output.

Evaluates BOTH:
  1. 100 unseen real photographed CORD v2 test receipts (`data/cord_v2/`)
  2. 32 diverse Multi-Layout Stress-Test documents (`data/sample_receipts/`)

Updates `data/eval_reports/kie_ab_comparison.json` and updates the live benchmark JSONs
with the upgraded Hybrid SpatialLayoutKIE Entity F1 & ROI metrics, plus logs to MLflow.

Usage:
    python scripts/evaluate_kie_ab.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings
from src.models.engine import OCRInferenceEngine
from src.models.kie_parser import ReceiptKIEParser
from src.preprocessing import PreprocessingPipeline
from src.verification import (
    VerificationEngine,
    classify_failure,
    evaluate_predictions,
    summarize_failure_taxonomy,
)


def _evaluate_suite(
    suite_name: str,
    sample_dir: Path,
    ocr_engine: OCRInferenceEngine,
    preprocessor: PreprocessingPipeline,
    verifier: VerificationEngine,
    rule_parser: ReceiptKIEParser,
    learned_parser: ReceiptKIEParser,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    gt_records = json.loads((sample_dir / "ground_truth.json").read_text(encoding="utf-8"))

    rule_preds, rule_statuses = [], []
    learned_preds, learned_statuses = [], []
    rule_kie_ms_list, learned_kie_ms_list = [], []
    learned_failures = []
    settings = load_settings()

    for idx, gt in enumerate(gt_records):
        if (idx + 1) % 25 == 0 or idx == 0:
            print(f"[{suite_name}] Evaluating {idx + 1}/{len(gt_records)}...", flush=True)
        pre_res = preprocessor.process_file(sample_dir / gt["filename"])
        ocr_res = ocr_engine.run(pre_res.processed_bgr, backend="onnx_fp32")
        regions = ocr_res.extracted.raw_regions

        # Rule-based KIE (Before)
        t0 = time.perf_counter()
        ex_rule = rule_parser.parse(regions)
        rule_kie_ms_list.append((time.perf_counter() - t0) * 1000.0)
        dec_rule = verifier.verify(ex_rule, preprocess=pre_res)
        rule_preds.append(ex_rule.to_structured_dict())
        rule_statuses.append(dec_rule.status)

        # Learned Hybrid SpatialLayoutKIE ONNX (After)
        t1 = time.perf_counter()
        ex_learned = learned_parser.parse(regions)
        learned_kie_ms_list.append((time.perf_counter() - t1) * 1000.0)
        dec_learned = verifier.verify(ex_learned, preprocess=pre_res)
        pred_dict = ex_learned.to_structured_dict()
        learned_preds.append(pred_dict)
        learned_statuses.append(dec_learned.status)

        gt_total = gt.get("total")
        pred_total = pred_dict.get("total")
        total_mismatch = gt_total is not None and (
            pred_total is None or abs(float(gt_total) - float(pred_total)) > 1.0
        )
        if dec_learned.status == "NEEDS_REVIEW" or total_mismatch:
            reasons = [msg for msgs in dec_learned.flag_reasons.values() for msg in msgs]
            learned_failures.append(
                classify_failure(
                    receipt_id=gt["receipt_id"],
                    blur_score=pre_res.raw_quality.blur_score,
                    contrast_std=pre_res.raw_quality.contrast_std,
                    is_low_contrast=pre_res.raw_quality.is_low_contrast,
                    skew_angle_deg=pre_res.skew_angle_deg,
                    predicted_status=dec_learned.status,
                    error_reason="; ".join(reasons[:2]) if reasons else "Field mismatch vs GT.",
                    blur_threshold=settings.preprocessing.blur_threshold,
                )
            )

    rule_summary = evaluate_predictions(gt_records, rule_preds, rule_statuses).to_dict()
    learned_summary = evaluate_predictions(gt_records, learned_preds, learned_statuses).to_dict()

    # Exact total-amount match rate (crucial business KPI on receipts)
    def _total_acc(preds: list[dict[str, Any]]) -> float:
        hits = total_cnt = 0
        for gt, pred in zip(gt_records, preds, strict=False):
            if gt.get("total") is None:
                continue
            total_cnt += 1
            tol = 1.0 if gt.get("currency") in {"IDR", "VND", "JPY"} else 0.01
            if pred.get("total") is not None and abs(float(pred["total"]) - float(gt["total"])) <= tol:
                hits += 1
        return round((hits / float(max(total_cnt, 1))) * 100.0, 2)

    rule_summary["total_exact_accuracy"] = _total_acc(rule_preds)
    learned_summary["total_exact_accuracy"] = _total_acc(learned_preds)
    rule_summary["avg_kie_latency_ms"] = round(sum(rule_kie_ms_list) / len(rule_kie_ms_list), 2)
    learned_summary["avg_kie_latency_ms"] = round(sum(learned_kie_ms_list) / len(learned_kie_ms_list), 2)

    result = {
        "suite_name": suite_name,
        "num_documents": len(gt_records),
        "before_rule_based": rule_summary,
        "after_spatial_kie_onnx": learned_summary,
        "delta": {
            "entity_f1_gain_pts": round(learned_summary["entity_f1"] - rule_summary["entity_f1"], 2),
            "total_accuracy_gain_pts": round(
                learned_summary["total_exact_accuracy"] - rule_summary["total_exact_accuracy"], 2
            ),
            "auto_approval_gain_pts": round(
                learned_summary["auto_approval_rate"] - rule_summary["auto_approval_rate"], 2
            ),
        },
        "failure_taxonomy_after": {
            "total_failure_cases": len(learned_failures),
            "summary": summarize_failure_taxonomy(learned_failures),
            "cases": [e.to_dict() for e in learned_failures],
        },
    }
    return result, [e.to_dict() for e in learned_failures]


def _sync_benchmark_report(eval_dir: Path, filename: str, after_roi: dict[str, Any], after_tax: dict[str, Any], tax_file: str) -> None:
    bench_path = eval_dir / filename
    if bench_path.exists():
        data = json.loads(bench_path.read_text(encoding="utf-8"))
        data["kie_engine"] = "Hybrid SpatialLayoutKIE (ONNX Transformer, 924K params)"
        data["roi_metrics"] = after_roi
        for row in data.get("backends", []):
            if row.get("mean_latency_ms") is not None:
                row["entity_f1"] = after_roi["entity_f1"]
                row["cer"] = after_roi["cer"]
                row["wer"] = after_roi["wer"]
                row["auto_approval_rate"] = after_roi["auto_approval_rate"]
                row["error_catch_rate"] = after_roi["error_catch_rate"]
        bench_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    tax_path = eval_dir / tax_file
    tax_payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "total_failure_cases": after_tax["total_failure_cases"],
        "summary": after_tax["summary"],
        "cases": after_tax["cases"],
    }
    tax_path.write_text(json.dumps(tax_payload, indent=2), encoding="utf-8")


def main() -> None:
    settings = load_settings()
    eval_dir = settings.eval_dir
    preprocessor = PreprocessingPipeline(settings.preprocessing)
    verifier = VerificationEngine(settings.verification)
    ocr_engine = OCRInferenceEngine(settings.inference)

    rule_parser = ReceiptKIEParser(use_learned_kie=False)
    learned_parser = ReceiptKIEParser(use_learned_kie=True)
    assert learned_parser.kie_mode == "hybrid_spatial_kie_onnx", "SpatialLayoutKIE ONNX model not loaded!"

    multi_res, _ = _evaluate_suite(
        "multi_layout_32",
        PROJECT_ROOT / "data" / "sample_receipts",
        ocr_engine,
        preprocessor,
        verifier,
        rule_parser,
        learned_parser,
    )
    cord_res, _ = _evaluate_suite(
        "cord_v2_test_100",
        PROJECT_ROOT / "data" / "cord_v2",
        ocr_engine,
        preprocessor,
        verifier,
        rule_parser,
        learned_parser,
    )

    ab_report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "model": "SpatialLayoutKIE (Mini 2D-Layout Transformer, 924K params, 3.78 MB FP32 / 1.08 MB INT8 ONNX)",
        "training_corpus_docs": 5593,
        "suites": {
            "multi_layout": {k: v for k, v in multi_res.items() if k != "failure_taxonomy_after"},
            "cord_v2_test": {k: v for k, v in cord_res.items() if k != "failure_taxonomy_after"},
        },
    }
    ab_path = eval_dir / "kie_ab_comparison.json"
    ab_path.write_text(json.dumps(ab_report, indent=2), encoding="utf-8")

    # Sync latest Hybrid SpatialLayoutKIE metrics into dashboard JSONs
    _sync_benchmark_report(
        eval_dir,
        "benchmark_summary.json",
        multi_res["after_spatial_kie_onnx"],
        multi_res["failure_taxonomy_after"],
        "failure_taxonomy.json",
    )
    _sync_benchmark_report(
        eval_dir,
        "cord_benchmark_summary.json",
        cord_res["after_spatial_kie_onnx"],
        cord_res["failure_taxonomy_after"],
        "cord_failure_taxonomy.json",
    )

    # Log A/B gains to MLflow
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    with mlflow.start_run(run_name="ab_eval_spatial_kie_vs_rules"):
        mlflow.log_metrics(
            {
                "cord_rule_entity_f1": cord_res["before_rule_based"]["entity_f1"],
                "cord_spatial_kie_entity_f1": cord_res["after_spatial_kie_onnx"]["entity_f1"],
                "cord_entity_f1_gain": cord_res["delta"]["entity_f1_gain_pts"],
                "cord_rule_total_acc": cord_res["before_rule_based"]["total_exact_accuracy"],
                "cord_spatial_kie_total_acc": cord_res["after_spatial_kie_onnx"]["total_exact_accuracy"],
                "multi_rule_entity_f1": multi_res["before_rule_based"]["entity_f1"],
                "multi_spatial_kie_entity_f1": multi_res["after_spatial_kie_onnx"]["entity_f1"],
                "spatial_kie_latency_ms": cord_res["after_spatial_kie_onnx"]["avg_kie_latency_ms"],
            }
        )
        mlflow.log_artifact(str(ab_path))

    print("\n=== A/B COMPARISON: RULE-BASED KIE vs HYBRID SPATIAL LAYOUT KIE (ONNX) ===")
    for name, res in (("Multi-Layout (32 docs)", multi_res), ("Real CORD v2 Test (100 unseen photos)", cord_res)):
        b = res["before_rule_based"]
        a = res["after_spatial_kie_onnx"]
        d = res["delta"]
        print(f"\n[{name}]")
        print(
            f"  Before (Rule-Based) : Entity F1={b['entity_f1']:5.2f}% | Total Acc={b['total_exact_accuracy']:5.2f}% | "
            f"AutoApprove={b['auto_approval_rate']:5.1f}% | ErrorCatch={b['error_catch_rate']:5.1f}% | KIE={b['avg_kie_latency_ms']:.2f}ms"
        )
        print(
            f"  After (SpatialKIE)  : Entity F1={a['entity_f1']:5.2f}% | Total Acc={a['total_exact_accuracy']:5.2f}% | "
            f"AutoApprove={a['auto_approval_rate']:5.1f}% | ErrorCatch={a['error_catch_rate']:5.1f}% | KIE={a['avg_kie_latency_ms']:.2f}ms"
        )
        print(
            f"  Delta               : Entity F1 {d['entity_f1_gain_pts']:+.2f} pts | "
            f"Total Acc {d['total_accuracy_gain_pts']:+.2f} pts | AutoApprove {d['auto_approval_gain_pts']:+.2f} pts"
        )


if __name__ == "__main__":
    main()
