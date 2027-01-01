"""Export PyTorch DBNetLite & PARSeqLite to ONNX (FP32) and quantize models to INT8.

Also quantizes bundled pretrained PP-OCRv4 ONNX models to INT8 for real end-to-end
FP32 vs INT8 OCR benchmarking.

Usage:
    python scripts/export_onnx.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_TRT_CONFIG, load_yaml_file
from src.models.architectures import DBNetLite, PARSeqLite
from src.models.engine import get_rapidocr_bundled_model_paths


def _verify_onnx_parity(
    onnx_path: Path,
    torch_model: torch.nn.Module,
    dummy_input: torch.Tensor,
    input_name: str,
    atol: float = 1e-3,
) -> float:
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        torch_out = torch_model(dummy_input).cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {input_name: dummy_input.cpu().numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    if max_diff > atol:
        raise RuntimeError(
            f"ONNX parity check exceeded tolerance for {onnx_path.name}: max_diff={max_diff:.6f}"
        )
    return max_diff


def export_custom_models(output_dir: Path, opset: int = 17) -> dict[str, Path]:
    """Export DBNetLite and PARSeqLite PyTorch models to ONNX FP32 and INT8."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}

    # 1. DBNetLite Detector
    det_model = DBNetLite().eval()
    det_dummy = torch.randn(1, 3, 640, 640)
    det_fp32 = output_dir / "dbnet_det_fp32.onnx"
    torch.onnx.export(
        det_model,
        det_dummy,
        str(det_fp32),
        opset_version=opset,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["prob_map"],
        dynamic_axes={
            "image": {0: "batch_size", 2: "height", 3: "width"},
            "prob_map": {0: "batch_size", 2: "height", 3: "width"},
        },
    )
    det_diff = _verify_onnx_parity(det_fp32, det_model, det_dummy, "image")
    det_int8 = output_dir / "dbnet_det_int8.onnx"
    quantize_dynamic(str(det_fp32), str(det_int8), weight_type=QuantType.QUInt8)
    print(
        f"[DBNetLite] FP32={det_fp32.stat().st_size / 1e6:.2f} MB -> "
        f"INT8={det_int8.stat().st_size / 1e6:.2f} MB (max parity diff={det_diff:.2e})"
    )
    exported["det_fp32"] = det_fp32
    exported["det_int8"] = det_int8

    # 2. PARSeqLite Recognizer
    rec_model = PARSeqLite().eval()
    rec_dummy = torch.randn(1, 3, 32, 128)
    rec_fp32 = output_dir / "parseq_rec_fp32.onnx"
    torch.onnx.export(
        rec_model,
        rec_dummy,
        str(rec_fp32),
        opset_version=opset,
        do_constant_folding=True,
        input_names=["crop"],
        output_names=["logits"],
        dynamic_axes={"crop": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    rec_diff = _verify_onnx_parity(rec_fp32, rec_model, rec_dummy, "crop")
    rec_int8 = output_dir / "parseq_rec_int8.onnx"
    quantize_dynamic(str(rec_fp32), str(rec_int8), weight_type=QuantType.QUInt8)
    print(
        f"[PARSeqLite] FP32={rec_fp32.stat().st_size / 1e6:.2f} MB -> "
        f"INT8={rec_int8.stat().st_size / 1e6:.2f} MB (max parity diff={rec_diff:.2e})"
    )
    exported["rec_fp32"] = rec_fp32
    exported["rec_int8"] = rec_int8
    return exported


def quantize_pretrained_ppocr(output_dir: Path) -> dict[str, Path]:
    """Quantize bundled pretrained PP-OCRv4 DBNet & Rec ONNX models to INT8."""
    import shutil

    from onnxruntime.quantization.shape_inference import quant_pre_process

    output_dir.mkdir(parents=True, exist_ok=True)
    bundled = get_rapidocr_bundled_model_paths()
    quantized: dict[str, Path] = {}

    for key, target_name in (("det", "ppocr_v4_det_int8.onnx"), ("rec", "ppocr_v4_rec_int8.onnx")):
        src_path = bundled.get(key)
        if not src_path or not src_path.exists():
            print(f"[PP-OCRv4] Skipping {key}: bundled ONNX model not found.")
            continue

        local_fp32 = output_dir / f"ppocr_v4_{key}_fp32.onnx"
        pre_path = output_dir / f"ppocr_v4_{key}_pre.onnx"
        dst_path = output_dir / target_name
        shutil.copy2(src_path, local_fp32)

        try:
            quant_pre_process(str(local_fp32), str(pre_path), skip_symbolic_shape=True)
            quant_source = pre_path
        except Exception:
            quant_source = local_fp32

        try:
            quantize_dynamic(
                model_input=str(quant_source),
                model_output=str(dst_path),
                weight_type=QuantType.QUInt8,
            )
        except ValueError:
            # Paddle2ONNX Conv blocks may store weights as Constant nodes; quantize MatMul/Gemm layers cleanly
            quantize_dynamic(
                model_input=str(quant_source),
                model_output=str(dst_path),
                op_types_to_quantize=["MatMul", "Gemm"],
                weight_type=QuantType.QUInt8,
            )

        if pre_path.exists():
            pre_path.unlink(missing_ok=True)

        # Smoke test loading the quantized session
        ort.InferenceSession(str(dst_path), providers=["CPUExecutionProvider"])
        src_mb = local_fp32.stat().st_size / 1e6
        dst_mb = dst_path.stat().st_size / 1e6
        reduction = (1.0 - dst_mb / src_mb) * 100.0 if src_mb > 0 else 0.0
        print(
            f"[PP-OCRv4 {key.upper()}] FP32={src_mb:.2f} MB -> INT8={dst_mb:.2f} MB "
            f"({reduction:+.1f}% size reduction)"
        )
        quantized[f"ppocr_{key}_int8"] = dst_path

    return quantized


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and quantize DocVerify-Edge ONNX models.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "models",
        help="Destination folder for ONNX artifacts.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_TRT_CONFIG,
        help="Path to trt_config.yaml.",
    )
    args = parser.parse_args()

    cfg = load_yaml_file(args.config)
    opset = int(cfg.get("onnx_export", {}).get("opset_version", 17))

    export_custom_models(args.output_dir, opset=opset)
    quantize_pretrained_ppocr(args.output_dir)
    print(f"ONNX export & INT8 quantization complete -> {args.output_dir}")


if __name__ == "__main__":
    main()
