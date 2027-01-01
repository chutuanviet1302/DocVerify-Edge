"""OCR inference models and Key Information Extraction (KIE) parser package."""

from src.models.architectures import DBNetLite, PARSeqLite
from src.models.base import (
    BBox,
    DetectionBox,
    ExtractedReceipt,
    FieldExtraction,
    ParsedLineItem,
    TextRegion,
)
from src.models.detector import TextDetector
from src.models.engine import OCRInferenceEngine, OCRRunResult
from src.models.kie_parser import ReceiptKIEParser
from src.models.recognizer import TextRecognizer

__all__ = [
    "BBox",
    "DBNetLite",
    "DetectionBox",
    "ExtractedReceipt",
    "FieldExtraction",
    "OCRInferenceEngine",
    "OCRRunResult",
    "PARSeqLite",
    "ParsedLineItem",
    "ReceiptKIEParser",
    "TextDetector",
    "TextRecognizer",
    "TextRegion",
]
