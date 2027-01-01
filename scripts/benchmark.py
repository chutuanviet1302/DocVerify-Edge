"""End-to-end & Model-Level Benchmark Suite with Failure Taxonomy and MLflow logging.

Measures:
  - Latency (Mean, P50, P95 ms/image) & FPS
  - Peak Memory / GPU VRAM (MB)
  - OCR & KIE Quality: CER, WER, Entity F1 (%)
  - Business ROI: Auto-Approval Rate (%), Error Catch Rate (%), False Alarm Rate (%)
  - Failure Taxonomy across 4 root-cause classes

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --no-mlflow
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings
from src.models.detector import TextDetector
from src.models.engine import OCRInferenceEngine
from src.models.recognizer import TextRecognizer
from src.preprocessing import PreprocessingPipeline
from src.verification import (
    FailureTaxonomyEntry,
    VerificationEngine,
    classify_failure,
    evaluate_predictions,
    summarize_failure_taxonomy,
)


def _detect_hardware_info() -> dict[str, Any]:
    gpu_name = None
    gpu_vram_mb = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)
    else:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                gpu_name = parts[0]
                gpu_vram_mb = float(parts[1])
        except Exception:
            pass

    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name or "CPU Only",
        "gpu_vram_mb": gpu_vram_mb,
        "ort_providers": ort.get_available_providers(),
        "device_label": f"{gpu_name or 'CPU'} ({'CUDA' if torch.cuda.is_available() else 'CPU Runtime'})",
    }


def _current_memory_mb() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    process = psutil.Process(os.getpid())
    return round(process.memory_info().rss / (1024**2), 2)


def benchmark_neural_micro(
    sample_images: list[np.ndarray],
    models_dir: Path,
) -> list[dict[str, Any]]:
    """Measure pure DBNetLite + PARSeqLite neural latency across PyTorch FP32, ONNX FP32, ONNX INT8."""
    configs = [
        ("PyTorch (DBNetLite+PARSeqLite)", "FP32", "pytorch_fp32", None, None),
        (
            "ONNX Runtime (DBNetLite+PARSeqLite)",
            "FP32",
            "onnx_fp32",
            models_dir / "dbnet_det_fp32.onnx",
            models_dir / "parseq_rec_fp32.onnx",
        ),
        (
            "ONNX Runtime (DBNetLite+PARSeqLite)",
            "INT8",
            "onnx_int8",
            models_dir / "dbnet_det_int8.onnx",
            models_dir / "parseq_rec_int8.onnx",
        ),
    ]

    results: list[dict[str, Any]] = []
    subset = sample_images[: min(10, len(sample_images))]

    for label, precision, backend, det_path, rec_path in configs:
        if det_path and not det_path.exists():
            continue
        det = TextDetector(backend=backend, model_path=det_path)
        rec = TextRecognizer(backend=backend, model_path=rec_path)

        # Warmup
        warmup_crop = subset[0][:64, :192]
        det.run_neural_forward(subset[0])
        rec.run_neural_forward([warmup_crop] * 8)

        latencies: list[float] = []
        peak_mem = _current_memory_mb()
        for img in subset:
            crops = [img[:64, :192]] * 8
            t0 = time.perf_counter()
            det.run_neural_forward(img)
            rec.run_neural_forward(crops)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            peak_mem = max(peak_mem, _current_memory_mb())

        mean_ms = float(np.mean(latencies))
        results.append(
            {
                "model_suite": label,
                "precision": precision,
                "mean_latency_ms": round(mean_ms, 2),
                "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
                "fps": round(1000.0 / max(mean_ms, 0.01), 2),
                "peak_memory_mb": round(peak_mem, 1),
            }
        )
    return results


def benchmark_end_to_end(
    gt_records: list[dict[str, Any]],
    sample_dir: Path,
    settings_backend_list: list[tuple[str, str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[FailureTaxonomyEntry]]:
    """Run full Preprocessing + OCR + KIE + Verification benchmark on the dataset."""
    settings = load_settings()
    preprocessor = PreprocessingPipeline(settings.preprocessing)
    verifier = VerificationEngine(settings.verification)

    # Pre-run preprocessing once so backend comparisons isolate inference differences fairly
    preprocessed_cache = []
    for rec in gt_records:
        path = sample_dir / rec["filename"]
        preprocessed_cache.append((rec, preprocessor.process_file(path)))

    backend_rows: list[dict[str, Any]] = []
    primary_roi: dict[str, Any] = {}
    taxonomy_entries: list[FailureTaxonomyEntry] = []

    for display_name, precision, backend_key in settings_backend_list:
        engine = OCRInferenceEngine(settings.inference)
        latencies: list[float] = []
        preds: list[dict[str, Any]] = []
        statuses: list[str] = []
        peak_mem = _current_memory_mb()
        local_failures: list[FailureTaxonomyEntry] = []

        # Warmup on first sample
        engine.run(preprocessed_cache[0][1].processed_bgr, backend=backend_key)

        for gt, pre_res in preprocessed_cache:
            t0 = time.perf_counter()
            ocr_res = engine.run(pre_res.processed_bgr, backend=backend_key)
            decision = verifier.verify(ocr_res.extracted, preprocess=pre_res)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            latencies.append(elapsed_ms)
            pred_dict = ocr_res.extracted.to_structured_dict()
            preds.append(pred_dict)
            statuses.append(decision.status)
            peak_mem = max(peak_mem, _current_memory_mb())

            # Record failure taxonomy entry for any flagged or mismatched sample
            gt_total = gt.get("total")
            pred_total = pred_dict.get("total")
            total_mismatch = gt_total is not None and (
                pred_total is None or abs(float(gt_total) - float(pred_total)) > 0.01
            )
            if decision.status == "NEEDS_REVIEW" or total_mismatch:
                reasons = [
                    msg for msgs in decision.flag_reasons.values() for msg in msgs
                ]
                reason_text = "; ".join(reasons[:2]) if reasons else "Field mismatch vs ground truth."
                local_failures.append(
                    classify_failure(
                        receipt_id=gt["receipt_id"],
                        blur_score=pre_res.raw_quality.blur_score,
                        contrast_std=pre_res.raw_quality.contrast_std,
                        is_low_contrast=pre_res.raw_quality.is_low_contrast,
                        skew_angle_deg=pre_res.skew_angle_deg,
                        predicted_status=decision.status,
                        error_reason=reason_text,
                        blur_threshold=settings.preprocessing.blur_threshold,
                    )
                )

        eval_summary = evaluate_predictions(gt_records, preds, statuses).to_dict()
        mean_ms = float(np.mean(latencies))
        p50_ms = float(np.percentile(latencies, 50))
        p95_ms = float(np.percentile(latencies, 95))

        row = {
            "backend": display_name,
            "backend_key": backend_key,
            "precision": precision,
            "mean_latency_ms": round(mean_ms, 2),
            "p50_latency_ms": round(p50_ms, 2),
            "p95_latency_ms": round(p95_ms, 2),
            "fps": round(1000.0 / max(mean_ms, 0.01), 2),
            "peak_memory_mb": round(peak_mem, 1),
            "cer": eval_summary["cer"],
            "wer": eval_summary["wer"],
            "entity_f1": eval_summary["entity_f1"],
            "auto_approval_rate": eval_summary["auto_approval_rate"],
            "error_catch_rate": eval_summary["error_catch_rate"],
            "status": "measured",
        }
        backend_rows.append(row)

        if backend_key == "onnx_fp32":
            primary_roi = eval_summary
            taxonomy_entries = local_failures

    # Append TensorRT target rows when TRT SDK is not installed locally
    has_trt = False
    try:
        import tensorrt as _trt  # noqa: F401

        has_trt = True
    except ImportError:
        has_trt = False

    if not has_trt:
        for prec in ("FP16", "INT8"):
            backend_rows.append(
                {
                    "backend": "TensorRT",
                    "backend_key": f"trt_{prec.lower()}",
                    "precision": prec,
                    "mean_latency_ms": None,
                    "p50_latency_ms": None,
                    "p95_latency_ms": None,
                    "fps": None,
                    "peak_memory_mb": None,
                    "cer": None,
                    "wer": None,
                    "entity_f1": None,
                    "auto_approval_rate": None,
                    "error_catch_rate": None,
                    "status": "Requires CUDA + TensorRT (run build_trt_engine.py)",
                }
            )

    return backend_rows, primary_roi, taxonomy_entries


def log_to_mlflow(
    benchmark_report: dict[str, Any],
    taxonomy_report: dict[str, Any],
    eval_dir: Path,
    prefix: str = "",
) -> None:
    """Log benchmark metrics and CSV/JSON evaluation artifacts to local MLflow tracking store."""
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow

    settings = load_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    suite_tag = benchmark_report.get("suite_name", "multi_layout")
    for row in benchmark_report["backends"]:
        if row["mean_latency_ms"] is None:
            continue
        run_name = f"{suite_tag}_{row['backend_key']}_{row['precision']}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "suite_name": suite_tag,
                    "backend": row["backend"],
                    "precision": row["precision"],
                    "num_samples": benchmark_report["num_samples"],
                    "device": benchmark_report["hardware"]["device_label"],
                }
            )
            mlflow.log_metrics(
                {
                    "mean_latency_ms": row["mean_latency_ms"],
                    "p50_latency_ms": row["p50_latency_ms"],
                    "p95_latency_ms": row["p95_latency_ms"],
                    "fps": row["fps"],
                    "peak_memory_mb": row["peak_memory_mb"],
                    "cer": row["cer"],
                    "wer": row["wer"],
                    "entity_f1_pct": row["entity_f1"],
                    "auto_approval_rate_pct": row["auto_approval_rate"],
                    "error_catch_rate_pct": row["error_catch_rate"],
                }
            )
            mlflow.log_artifact(str(eval_dir / f"{prefix}benchmark_summary.json"))
            mlflow.log_artifact(str(eval_dir / f"{prefix}failure_taxonomy.json"))


def save_reports(
    eval_dir: Path,
    benchmark_report: dict[str, Any],
    taxonomy_report: dict[str, Any],
    taxonomy_entries: list[FailureTaxonomyEntry],
    prefix: str = "",
) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / f"{prefix}benchmark_summary.json").write_text(
        json.dumps(benchmark_report, indent=2), encoding="utf-8"
    )
    (eval_dir / f"{prefix}failure_taxonomy.json").write_text(
        json.dumps(taxonomy_report, indent=2), encoding="utf-8"
    )

    csv_path = eval_dir / f"{prefix}benchmark_results.csv"
    fieldnames = [
        "backend",
        "precision",
        "mean_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "fps",
        "peak_memory_mb",
        "cer",
        "wer",
        "entity_f1",
        "auto_approval_rate",
        "error_catch_rate",
        "status",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in benchmark_report["backends"]:
            writer.writerow({k: row.get(k) for k in fieldnames})

    tax_csv_path = eval_dir / f"{prefix}failure_taxonomy.csv"
    tax_fields = [
        "receipt_id",
        "category",
        "blur_score",
        "contrast_std",
        "skew_angle_deg",
        "predicted_status",
        "was_caught_by_verification",
        "reason",
    ]
    with tax_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=tax_fields)
        writer.writeheader()
        for entry in taxonomy_entries:
            writer.writerow(entry.to_dict())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DocVerify-Edge benchmark & failure taxonomy.")
    parser.add_argument("--sample-dir", type=Path, default=PROJECT_ROOT / "data" / "sample_receipts")
    parser.add_argument("--eval-dir", type=Path, default=PROJECT_ROOT / "data" / "eval_reports")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "models")
    parser.add_argument("--suite-name", type=str, default="multi_layout")
    parser.add_argument("--prefix", type=str, default="", help="Optional output filename prefix (e.g. 'cord_').")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of documents (0 = all).")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow experiment logging.")
    args = parser.parse_args()

    gt_path = args.sample_dir / "ground_truth.json"
    if not gt_path.exists():
        raise FileNotFoundError(
            f"Ground truth not found at {gt_path}. Run `python scripts/prepare_dataset.py` first."
        )

    gt_records = json.loads(gt_path.read_text(encoding="utf-8"))
    if args.limit > 0:
        gt_records = gt_records[: args.limit]
    hardware = _detect_hardware_info()

    # Load preprocessed images for neural micro-benchmark
    preprocessor = PreprocessingPipeline()
    sample_images = [
        preprocessor.process_file(args.sample_dir / rec["filename"]).processed_bgr
        for rec in gt_records[:10]
    ]
    micro_rows = benchmark_neural_micro(sample_images, args.models_dir)

    backends_to_run = [
        ("PyTorch (Baseline)", "FP32", "pytorch_fp32"),
        ("ONNX Runtime", "FP32", "onnx_fp32"),
        ("ONNX Runtime (Quantized)", "INT8", "onnx_int8"),
    ]
    e2e_rows, primary_roi, taxonomy_entries = benchmark_end_to_end(
        gt_records, args.sample_dir, backends_to_run
    )

    benchmark_report = {
        "suite_name": args.suite_name,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "num_samples": len(gt_records),
        "hardware": hardware,
        "roi_metrics": primary_roi,
        "backends": e2e_rows,
        "neural_micro_benchmark": micro_rows,
    }
    taxonomy_report = {
        "suite_name": args.suite_name,
        "timestamp_utc": benchmark_report["timestamp_utc"],
        "total_failure_cases": len(taxonomy_entries),
        "summary": summarize_failure_taxonomy(taxonomy_entries),
        "cases": [e.to_dict() for e in taxonomy_entries],
    }

    save_reports(args.eval_dir, benchmark_report, taxonomy_report, taxonomy_entries, prefix=args.prefix)

    if not args.no_mlflow:
        log_to_mlflow(benchmark_report, taxonomy_report, args.eval_dir, prefix=args.prefix)

    print("\n=== END-TO-END BENCHMARK RESULTS ===")
    for row in e2e_rows:
        if row["mean_latency_ms"] is not None:
            print(
                f"{row['backend']:26s} | {row['precision']:4s} | "
                f"mean={row['mean_latency_ms']:7.1f} ms | P95={row['p95_latency_ms']:7.1f} ms | "
                f"mem={row['peak_memory_mb']:6.1f} MB | F1={row['entity_f1']:5.2f}% | "
                f"AutoApprove={row['auto_approval_rate']:5.1f}% | ErrorCatch={row['error_catch_rate']:5.1f}%"
            )
        else:
            print(f"{row['backend']:26s} | {row['precision']:4s} | {row['status']}")

    print("\n=== NEURAL MICRO-BENCHMARK (DBNetLite + PARSeqLite) ===")
    for row in micro_rows:
        print(
            f"{row['model_suite']:36s} | {row['precision']:4s} | "
            f"mean={row['mean_latency_ms']:6.1f} ms | P95={row['p95_latency_ms']:6.1f} ms | "
            f"FPS={row['fps']:5.2f}"
        )

    print("\n=== FAILURE TAXONOMY ===")
    for item in taxonomy_report["summary"]:
        print(
            f"{item['category']:25s} | count={item['count']:2d} ({item['percentage']:5.1f}%) | "
            f"caught={item['caught_by_verification']}/{item['count']}"
        )


if __name__ == "__main__":
    main()
