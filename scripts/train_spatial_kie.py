"""Train SpatialLayoutKIE (Mini 2D-Layout Transformer) on the ~5,000-doc corpus & export ONNX.

Usage:
    python scripts/train_spatial_kie.py
    python scripts/train_spatial_kie.py --epochs 20 --batch-size 64
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings
from src.models.spatial_kie import (
    KIE_LABELS,
    LABEL_TO_ID,
    NUM_KIE_CLASSES,
    ROW_FEATURE_DIM,
    RowInput,
    SpatialLayoutKIE,
    extract_receipt_row_features,
)

MAX_SEQ_LEN = 64


class ReceiptRowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Pre-featurized sequence dataset of receipt rows padded to MAX_SEQ_LEN."""

    def __init__(self, jsonl_path: Path) -> None:
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                rec = json.loads(line)
                raw_rows = rec["rows"][:MAX_SEQ_LEN]
                if not raw_rows:
                    continue
                row_inputs = [
                    RowInput(text=r["text"], bbox=r["bbox"], money_values=None)  # type: ignore[arg-type]
                    for r in raw_rows
                ]
                feats = extract_receipt_row_features(
                    row_inputs,
                    page_width=float(rec.get("page_width", 800.0)),
                    page_height=float(rec.get("page_height", 1200.0)),
                )
                labels = np.array([LABEL_TO_ID[r["label"]] for r in raw_rows], dtype=np.int64)
                self.samples.append((feats, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        feats, labels = self.samples[idx]
        seq_len = len(labels)
        padded_x = np.zeros((MAX_SEQ_LEN, ROW_FEATURE_DIM), dtype=np.float32)
        padded_y = np.full((MAX_SEQ_LEN,), -100, dtype=np.int64)
        padded_x[:seq_len] = feats
        padded_y[:seq_len] = labels
        return torch.from_numpy(padded_x), torch.from_numpy(padded_y)


def _compute_class_weights(dataset: ReceiptRowDataset) -> torch.Tensor:
    counts = np.ones(NUM_KIE_CLASSES, dtype=np.float64)
    for _, labels in dataset.samples:
        for lbl in labels:
            counts[int(lbl)] += 1.0
    # Gentle inverse-sqrt weighting boosts rare financial fields without destabilizing precision
    weights = np.sqrt(counts.sum() / (NUM_KIE_CLASSES * counts))
    weights = np.clip(weights, 0.5, 3.5)
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    all_true: list[int] = []
    all_pred: list[int] = []

    for x, y in loader:
        x = x.to(device)
        logits = model(x).cpu().numpy()
        y_np = y.numpy()
        mask = y_np != -100
        preds = np.argmax(logits, axis=-1)
        all_true.extend(y_np[mask].tolist())
        all_pred.extend(preds[mask].tolist())

    present_labels = sorted(set(all_true))
    macro_f1 = float(f1_score(all_true, all_pred, labels=present_labels, average="macro", zero_division=0))
    micro_f1 = float(f1_score(all_true, all_pred, labels=present_labels, average="micro", zero_division=0))
    per_class_raw = f1_score(all_true, all_pred, labels=list(range(NUM_KIE_CLASSES)), average=None, zero_division=0)
    per_class = {KIE_LABELS[i]: round(float(per_class_raw[i]) * 100.0, 2) for i in range(NUM_KIE_CLASSES)}

    return {
        "macro_f1": round(macro_f1 * 100.0, 2),
        "micro_f1": round(micro_f1 * 100.0, 2),
        "num_rows_evaluated": len(all_true),
        "per_class_f1": per_class,
    }


def export_kie_to_onnx(model: SpatialLayoutKIE, models_dir: Path) -> dict[str, Any]:
    models_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, MAX_SEQ_LEN, ROW_FEATURE_DIM, dtype=torch.float32)

    fp32_path = models_dir / "spatial_kie.onnx"
    int8_path = models_dir / "spatial_kie_int8.onnx"

    torch.onnx.export(
        model_cpu,
        dummy,
        str(fp32_path),
        opset_version=17,
        do_constant_folding=True,
        input_names=["row_features"],
        output_names=["logits"],
        dynamic_axes={
            "row_features": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    with torch.no_grad():
        torch_out = model_cpu(dummy).numpy()
    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"row_features": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))

    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
    ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    # Measure single-receipt inference latency via ONNX Runtime
    t0 = time.perf_counter()
    for _ in range(100):
        sess.run(None, {"row_features": dummy.numpy()})
    avg_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0

    return {
        "fp32_path": str(fp32_path),
        "int8_path": str(int8_path),
        "fp32_size_mb": round(fp32_path.stat().st_size / 1e6, 2),
        "int8_size_mb": round(int8_path.stat().st_size / 1e6, 2),
        "onnx_parity_max_diff": float(f"{max_diff:.2e}"),
        "onnx_avg_latency_ms": round(avg_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SpatialLayoutKIE Transformer and export ONNX.")
    parser.add_argument("--corpus-dir", type=Path, default=PROJECT_ROOT / "data" / "kie_corpus")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "models")
    parser.add_argument("--eval-dir", type=Path, default=PROJECT_ROOT / "data" / "eval_reports")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.2e-3)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SpatialLayoutKIE] Training on device: {device}", flush=True)

    train_ds = ReceiptRowDataset(args.corpus_dir / "train.jsonl")
    val_ds = ReceiptRowDataset(args.corpus_dir / "val.jsonl")
    cord_val_ds = ReceiptRowDataset(args.corpus_dir / "val_cord_only.jsonl")
    print(
        f"[Dataset] train={len(train_ds)} docs | val_all={len(val_ds)} docs | val_cord_real={len(cord_val_ds)} docs",
        flush=True,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    cord_val_loader = DataLoader(cord_val_ds, batch_size=args.batch_size, shuffle=False)

    model = SpatialLayoutKIE().to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[Model] SpatialLayoutKIE parameters: {param_count:,}", flush=True)

    class_weights = _compute_class_weights(train_ds).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits.reshape(-1, NUM_KIE_CLASSES), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        scheduler.step()

        avg_loss = total_loss / max(steps, 1)
        val_metrics = evaluate_model(model, val_loader, device)
        cord_metrics = evaluate_model(model, cord_val_loader, device)
        combined_score = 0.5 * val_metrics["macro_f1"] + 0.5 * cord_metrics["macro_f1"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_all_macro_f1": val_metrics["macro_f1"],
                "val_all_micro_f1": val_metrics["micro_f1"],
                "val_cord_macro_f1": cord_metrics["macro_f1"],
                "val_cord_micro_f1": cord_metrics["micro_f1"],
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"val_all_F1={val_metrics['macro_f1']:.2f}% (micro={val_metrics['micro_f1']:.2f}%) | "
            f"val_cord_F1={cord_metrics['macro_f1']:.2f}% (micro={cord_metrics['micro_f1']:.2f}%)",
            flush=True,
        )

        if combined_score > best_score:
            best_score = combined_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = round(time.perf_counter() - t_start, 1)
    assert best_state is not None
    model.load_state_dict(best_state)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.models_dir / "spatial_kie.pt")

    final_val = evaluate_model(model, val_loader, device)
    final_cord = evaluate_model(model, cord_val_loader, device)
    export_info = export_kie_to_onnx(model, args.models_dir)

    summary = {
        "model_name": "SpatialLayoutKIE",
        "parameters": param_count,
        "device": str(device),
        "epochs": args.epochs,
        "train_docs": len(train_ds),
        "val_docs": len(val_ds),
        "val_cord_docs": len(cord_val_ds),
        "train_time_seconds": train_seconds,
        "final_val_all": final_val,
        "final_val_cord": final_cord,
        "onnx_export": export_info,
        "history": history,
    }
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.eval_dir / "spatial_kie_training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Log training run to MLflow
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow

    settings = load_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    with mlflow.start_run(run_name="train_spatial_layout_kie"):
        mlflow.log_params(
            {
                "model": "SpatialLayoutKIE",
                "parameters": param_count,
                "train_docs": len(train_ds),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
            }
        )
        mlflow.log_metrics(
            {
                "val_all_macro_f1": final_val["macro_f1"],
                "val_all_micro_f1": final_val["micro_f1"],
                "val_cord_macro_f1": final_cord["macro_f1"],
                "val_cord_micro_f1": final_cord["micro_f1"],
                "onnx_size_mb": export_info["fp32_size_mb"],
                "onnx_int8_size_mb": export_info["int8_size_mb"],
                "onnx_latency_ms": export_info["onnx_avg_latency_ms"],
                "train_time_seconds": train_seconds,
            }
        )
        mlflow.log_artifact(str(summary_path))

    print("\n=== SPATIAL LAYOUT KIE TRAINING COMPLETE ===")
    print(f"Train time : {train_seconds}s | Params: {param_count:,}")
    print(f"Val All    : Macro-F1={final_val['macro_f1']}% | Micro-F1={final_val['micro_f1']}%")
    print(f"Val CORD   : Macro-F1={final_cord['macro_f1']}% | Micro-F1={final_cord['micro_f1']}%")
    print(
        f"ONNX Export: FP32={export_info['fp32_size_mb']} MB | INT8={export_info['int8_size_mb']} MB | "
        f"Latency={export_info['onnx_avg_latency_ms']} ms/receipt | Parity={export_info['onnx_parity_max_diff']}"
    )


if __name__ == "__main__":
    main()
