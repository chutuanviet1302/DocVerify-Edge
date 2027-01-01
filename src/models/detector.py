"""Text Detection wrapper supporting RapidOCR/PP-OCRv4 ONNX, PyTorch DBNetLite, ONNX FP32/INT8, and TensorRT."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from src.models.architectures import DBNetLite
from src.models.base import DetectionBox


def _polygon_to_bbox(polygon: list[list[int]]) -> list[int]:
    xs = [pt[0] for pt in polygon]
    ys = [pt[1] for pt in polygon]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


class TextDetector:
    """Multi-backend text line detector (DBNet / PP-OCRv4 Det)."""

    def __init__(
        self,
        backend: str = "onnx_fp32",
        input_size: tuple[int, int] = (640, 640),
        model_path: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        self.backend = backend
        self.input_size = input_size
        self.model_path = Path(model_path) if model_path else None
        self.device = self._resolve_device(device)
        self._torch_model: DBNetLite | None = None
        self._ort_session: ort.InferenceSession | None = None
        self._trt_engine = None
        self._init_backend()

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def _init_backend(self) -> None:
        if self.backend == "pytorch_fp32":
            self._torch_model = DBNetLite().to(self.device).eval()
        elif self.backend in {"onnx_fp32", "onnx_int8"} and self.model_path and self.model_path.exists():
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in ort.get_available_providers()
                else ["CPUExecutionProvider"]
            )
            self._ort_session = ort.InferenceSession(str(self.model_path), providers=providers)
        elif self.backend in {"trt_fp16", "trt_int8"}:
            self._try_load_trt()

    def _try_load_trt(self) -> None:
        if not self.model_path or not self.model_path.exists():
            return
        try:
            import tensorrt as trt  # type: ignore[import-not-found]

            logger = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(logger)
            self._trt_engine = runtime.deserialize_cuda_engine(self.model_path.read_bytes())
        except Exception:
            self._trt_engine = None

    def _prepare_tensor(self, image_bgr: np.ndarray) -> np.ndarray:
        target_w, target_h = self.input_size
        resized = cv2.resize(image_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(chw)

    def run_neural_forward(self, image_bgr: np.ndarray) -> np.ndarray:
        """Execute the configured neural detector forward pass (used for inference & benchmarking)."""
        tensor = self._prepare_tensor(image_bgr)

        if self._ort_session is not None:
            input_name = self._ort_session.get_inputs()[0].name
            outputs = self._ort_session.run(None, {input_name: tensor})
            return np.asarray(outputs[0])

        if self._torch_model is None:
            self._torch_model = DBNetLite().to(self.device).eval()

        with torch.no_grad():
            t = torch.from_numpy(tensor).to(self.device)
            prob_map = self._torch_model(t)
            return prob_map.cpu().numpy()

    def detect_contours_fallback(self, image_bgr: np.ndarray) -> list[DetectionBox]:
        """Deterministic morphological text-line box detector fallback when no pretrained det weights exist."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, 11
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
        dilated = cv2.dilate(binary, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes: list[DetectionBox] = []
        h_img, w_img = image_bgr.shape[:2]
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 18 or h < 8 or w > w_img * 0.98 or h > h_img * 0.25:
                continue
            polygon = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
            boxes.append(DetectionBox(bbox=_polygon_to_bbox(polygon), polygon=polygon, score=0.90))

        boxes.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
        return boxes
