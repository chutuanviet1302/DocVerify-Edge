"""High-level end-to-end DocVerify-Edge pipeline orchestrator and visual annotator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.config import AppSettings, load_settings
from src.models.base import ExtractedReceipt
from src.models.engine import OCRInferenceEngine, OCRRunResult
from src.preprocessing.pipeline import PreprocessingPipeline, PreprocessResult
from src.verification.business_rules import VerificationDecision, VerificationEngine


@dataclass
class PipelineExecutionResult:
    preprocess: PreprocessResult
    ocr: OCRRunResult
    verification: VerificationDecision
    annotated_bgr: np.ndarray
    total_latency_ms: float


def draw_verification_overlay(
    image_bgr: np.ndarray,
    extracted: ExtractedReceipt,
    verification: VerificationDecision,
    confidence_threshold: float = 0.85,
) -> np.ndarray:
    """Draw color-coded bounding boxes: green for verified fields, red for flagged fields."""
    canvas = image_bgr.copy()
    flagged_set = set(verification.flagged_fields)

    GREEN = (56, 178, 72)
    RED = (48, 56, 232)
    BLUE_MUTED = (180, 140, 80)

    # 1. Draw subtle boxes for all detected OCR tokens first
    for region in extracted.raw_regions:
        x1, y1, x2, y2 = region.bbox
        color = RED if region.confidence < confidence_threshold else BLUE_MUTED
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)

    # 2. Draw prominent semantic field boxes (green = verified, red = needs review)
    field_boxes: list[tuple[str, list[int] | None, float]] = [
        ("MERCHANT", extracted.merchant_name.bbox, extracted.merchant_name.confidence),
        ("DATE", extracted.date.bbox, extracted.date.confidence),
        ("SUBTOTAL", extracted.subtotal.bbox, extracted.subtotal.confidence),
        ("TAX", extracted.tax.bbox, extracted.tax.confidence),
        ("TOTAL", extracted.total.bbox, extracted.total.confidence),
    ]
    key_map = {
        "MERCHANT": "merchant_name",
        "DATE": "date",
        "SUBTOTAL": "subtotal",
        "TAX": "tax",
        "TOTAL": "total",
    }

    for label, bbox, conf in field_boxes:
        if not bbox:
            continue
        field_key = key_map[label]
        is_flagged = field_key in flagged_set or conf < confidence_threshold
        color = RED if is_flagged else GREEN
        x1, y1, x2, y2 = bbox
        cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), color, 2)
        tag = f"{label} {conf:.0%}" + (" [!]" if is_flagged else "")
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        ty = max(th + 4, y1 - 4)
        cv2.rectangle(canvas, (x1 - 2, ty - th - 4), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 1, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # 3. Draw line item boxes
    line_items_flagged = "line_items" in flagged_set
    for idx, item in enumerate(extracted.line_items, start=1):
        if not item.bbox:
            continue
        is_flagged = line_items_flagged or item.confidence < confidence_threshold
        color = RED if is_flagged else GREEN
        x1, y1, x2, y2 = item.bbox
        cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), color, 2)
        tag = f"ITEM#{idx} {item.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        ty = max(th + 4, y1 - 3)
        cv2.rectangle(canvas, (x1 - 2, ty - th - 3), (x1 + tw + 4, ty + 1), color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 1, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas


class DocVerifyPipeline:
    """Single entry point orchestrating Preprocessing -> OCR+KIE -> Verification -> Overlay."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or load_settings()
        self.preprocessor = PreprocessingPipeline(self.settings.preprocessing)
        self.inference_engine = OCRInferenceEngine(self.settings.inference)
        self.verifier = VerificationEngine(self.settings.verification)

    def run_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
        backend: str | None = None,
    ) -> PipelineExecutionResult:
        t0 = time.perf_counter()
        preprocess = self.preprocessor.process_bytes(raw_bytes, filename)
        ocr = self.inference_engine.run(preprocess.processed_bgr, backend=backend)
        verification = self.verifier.verify(ocr.extracted, preprocess=preprocess)
        annotated = draw_verification_overlay(
            preprocess.processed_bgr,
            ocr.extracted,
            verification,
            confidence_threshold=self.settings.verification.confidence_threshold,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return PipelineExecutionResult(
            preprocess=preprocess,
            ocr=ocr,
            verification=verification,
            annotated_bgr=annotated,
            total_latency_ms=round(total_ms, 2),
        )

    def run_file(
        self,
        path: Path | str,
        backend: str | None = None,
    ) -> PipelineExecutionResult:
        file_path = Path(path)
        return self.run_bytes(file_path.read_bytes(), file_path.name, backend=backend)
