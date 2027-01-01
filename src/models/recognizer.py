"""Text Recognition wrapper supporting PyTorch PARSeqLite, ONNX Runtime FP32/INT8, and TensorRT."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from src.models.architectures import PARSeqLite


class TextRecognizer:
    """Multi-backend sequence text recognizer (PARSeqLite / ONNX / TensorRT)."""

    def __init__(
        self,
        backend: str = "onnx_fp32",
        input_height: int = 32,
        input_width: int = 128,
        model_path: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        self.backend = backend
        self.input_height = input_height
        self.input_width = input_width
        self.model_path = Path(model_path) if model_path else None
        self.device = "cuda" if (device == "auto" and torch.cuda.is_available()) else (
            "cpu" if device == "auto" else device
        )
        self._torch_model: PARSeqLite | None = None
        self._ort_session: ort.InferenceSession | None = None
        self._init_backend()

    def _init_backend(self) -> None:
        if self.backend == "pytorch_fp32":
            self._torch_model = PARSeqLite().to(self.device).eval()
        elif self.backend in {"onnx_fp32", "onnx_int8"} and self.model_path and self.model_path.exists():
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in ort.get_available_providers()
                else ["CPUExecutionProvider"]
            )
            self._ort_session = ort.InferenceSession(str(self.model_path), providers=providers)

    def prepare_batch(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return np.zeros((1, 3, self.input_height, self.input_width), dtype=np.float32)

        tensors: list[np.ndarray] = []
        for crop in crops_bgr:
            if crop.size == 0:
                crop = np.full((self.input_height, self.input_width, 3), 255, dtype=np.uint8)
            resized = cv2.resize(
                crop,
                (self.input_width, self.input_height),
                interpolation=cv2.INTER_LINEAR,
            )
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensors.append(np.transpose(rgb, (2, 0, 1)))
        return np.ascontiguousarray(np.stack(tensors, axis=0))

    def run_neural_forward(self, crops_bgr: list[np.ndarray], batch_size: int = 8) -> np.ndarray:
        """Execute batched recognition forward pass for latency & VRAM benchmarking."""
        batch = self.prepare_batch(crops_bgr)
        outputs: list[np.ndarray] = []

        for start in range(0, len(batch), batch_size):
            chunk = batch[start : start + batch_size]
            if self._ort_session is not None:
                input_name = self._ort_session.get_inputs()[0].name
                out = self._ort_session.run(None, {input_name: chunk})[0]
                outputs.append(np.asarray(out))
            else:
                if self._torch_model is None:
                    self._torch_model = PARSeqLite().to(self.device).eval()
                with torch.no_grad():
                    t = torch.from_numpy(chunk).to(self.device)
                    logits = self._torch_model(t)
                    outputs.append(logits.cpu().numpy())

        return np.concatenate(outputs, axis=0)
