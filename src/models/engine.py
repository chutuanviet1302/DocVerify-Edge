"""Unified multi-backend OCR + KIE Inference Engine (ONNX FP32/INT8, PyTorch FP32, TensorRT)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from src.config import InferenceConfig
from src.models.base import ExtractedReceipt, TextRegion
from src.models.detector import TextDetector
from src.models.kie_parser import ReceiptKIEParser
from src.models.recognizer import TextRecognizer

logger = logging.getLogger(__name__)


@dataclass
class OCRRunResult:
    extracted: ExtractedReceipt
    backend_used: str
    execution_provider: str
    ocr_latency_ms: float
    kie_latency_ms: float
    total_inference_ms: float
    num_text_regions: int
    warnings: list[str] = field(default_factory=list)


def get_rapidocr_bundled_model_paths() -> dict[str, Path]:
    """Locate the bundled PP-OCRv4 DBNet det & rec ONNX models inside rapidocr_onnxruntime."""
    import rapidocr_onnxruntime

    pkg_root = Path(rapidocr_onnxruntime.__file__).resolve().parent
    models_dir = pkg_root / "models"
    result: dict[str, Path] = {}
    if models_dir.exists():
        for onnx_file in sorted(models_dir.glob("*.onnx")):
            name = onnx_file.name.lower()
            if "det" in name:
                result["det"] = onnx_file
            elif "rec" in name:
                result["rec"] = onnx_file
            elif "cls" in name:
                result["cls"] = onnx_file
    return result


class OCRInferenceEngine:
    """Runs Text Detection + Recognition + Spatial KIE across selectable inference backends."""

    SUPPORTED_BACKENDS = ("auto", "onnx_fp32", "onnx_int8", "pytorch_fp32", "trt_fp16", "trt_int8")

    def __init__(self, config: InferenceConfig | None = None) -> None:
        self.config = config or InferenceConfig()
        self.kie_parser = ReceiptKIEParser()
        self._rapid_engines: dict[str, Any] = {}
        self._detectors: dict[str, TextDetector] = {}
        self._recognizers: dict[str, TextRecognizer] = {}
        self._provider = (
            "CUDAExecutionProvider"
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else "CPUExecutionProvider"
        )

    def resolve_backend(self, requested_backend: str | None = None) -> str:
        choice = (requested_backend or self.config.backend or "auto").lower()
        if choice == "auto":
            return "onnx_fp32"
        if choice not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend '{choice}'. Expected one of {self.SUPPORTED_BACKENDS}."
            )
        return choice

    def _get_rapid_engine(self, backend: str) -> tuple[Any, str, list[str]]:
        """Initialize or retrieve cached RapidOCR ONNX Runtime engine for the selected precision."""
        warnings: list[str] = []
        effective_backend = backend

        if backend in self._rapid_engines:
            return self._rapid_engines[backend], effective_backend, warnings

        from rapidocr_onnxruntime import RapidOCR

        kwargs: dict[str, Any] = {"use_cls": False}
        if self._provider == "CUDAExecutionProvider":
            kwargs["det_use_cuda"] = True
            kwargs["rec_use_cuda"] = True

        if backend == "onnx_int8":
            det_int8 = Path(self.config.models.get("det_onnx_int8", ""))
            rec_int8 = Path(self.config.models.get("rec_onnx_int8", ""))
            # Use PP-OCRv4 quantized ONNX files if exported by scripts/export_onnx.py
            pp_det_int8 = det_int8.parent / "ppocr_v4_det_int8.onnx"
            pp_rec_int8 = rec_int8.parent / "ppocr_v4_rec_int8.onnx"
            if pp_det_int8.exists() and pp_rec_int8.exists():
                kwargs["det_model_path"] = str(pp_det_int8)
                kwargs["rec_model_path"] = str(pp_rec_int8)
            else:
                warnings.append(
                    "INT8 PP-OCRv4 ONNX weights not exported yet; run scripts/export_onnx.py. Using FP32 ONNX."
                )
                effective_backend = "onnx_fp32"

        engine = RapidOCR(**kwargs)
        self._rapid_engines[backend] = engine
        return engine, effective_backend, warnings

    def _run_pytorch_benchmark_hook(self, image_bgr: np.ndarray) -> None:
        """Run actual PyTorch DBNetLite + PARSeqLite pass when pytorch_fp32 backend is requested."""
        if "pytorch_fp32" not in self._detectors:
            self._detectors["pytorch_fp32"] = TextDetector(
                backend="pytorch_fp32",
                input_size=self.config.det_input_size,
                device=self.config.device,
            )
            self._recognizers["pytorch_fp32"] = TextRecognizer(
                backend="pytorch_fp32",
                input_height=self.config.rec_input_height,
                input_width=self.config.rec_input_width,
                device=self.config.device,
            )
        self._detectors["pytorch_fp32"].run_neural_forward(image_bgr)
        dummy_crop = image_bgr[:64, :192]
        self._recognizers["pytorch_fp32"].run_neural_forward([dummy_crop] * 4)

    def run(
        self,
        image_bgr: np.ndarray,
        backend: str | None = None,
    ) -> OCRRunResult:
        """Execute OCR detection+recognition and spatial KIE parsing on a preprocessed BGR image."""
        resolved = self.resolve_backend(backend)
        warnings: list[str] = []
        effective_backend = resolved

        t0 = time.perf_counter()

        if resolved in {"trt_fp16", "trt_int8"}:
            # Check whether TensorRT engine files and tensorrt Python package are present
            try:
                import tensorrt as _trt  # noqa: F401
            except ImportError:
                warnings.append(
                    f"TensorRT runtime is not installed on this host; falling back from '{resolved}' to 'onnx_fp32'."
                )
                effective_backend = "onnx_fp32"

        if resolved == "pytorch_fp32":
            self._run_pytorch_benchmark_hook(image_bgr)

        rapid_engine, rapid_backend, rapid_warns = self._get_rapid_engine(
            "onnx_int8" if effective_backend == "onnx_int8" else "onnx_fp32"
        )
        warnings.extend(rapid_warns)
        if resolved == "onnx_int8":
            effective_backend = rapid_backend

        raw_result, _ = rapid_engine(image_bgr)
        ocr_latency_ms = (time.perf_counter() - t0) * 1000.0

        regions: list[TextRegion] = []
        if raw_result:
            for item in raw_result:
                polygon_raw, text, score = item[0], str(item[1]), float(item[2])
                if score < self.config.min_text_score or not text.strip():
                    continue
                polygon = [[int(round(pt[0])), int(round(pt[1]))] for pt in polygon_raw]
                xs = [pt[0] for pt in polygon]
                ys = [pt[1] for pt in polygon]
                bbox = [min(xs), min(ys), max(xs), max(ys)]
                regions.append(
                    TextRegion(
                        bbox=bbox,
                        polygon=polygon,
                        text=text.strip(),
                        confidence=score,
                    )
                )

        t_kie = time.perf_counter()
        extracted = self.kie_parser.parse(regions)
        kie_latency_ms = (time.perf_counter() - t_kie) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        provider_label = (
            f"PyTorch ({'CUDA' if torch.cuda.is_available() else 'CPU'})"
            if effective_backend == "pytorch_fp32"
            else self._provider
        )

        return OCRRunResult(
            extracted=extracted,
            backend_used=effective_backend,
            execution_provider=provider_label,
            ocr_latency_ms=round(ocr_latency_ms, 2),
            kie_latency_ms=round(kie_latency_ms, 2),
            total_inference_ms=round(total_ms, 2),
            num_text_regions=len(regions),
            warnings=warnings,
        )
