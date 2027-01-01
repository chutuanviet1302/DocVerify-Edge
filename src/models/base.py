"""Core data structures shared across OCR detection, recognition, KIE, and verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

BBox = list[int]  # [x1, y1, x2, y2]


@dataclass
class DetectionBox:
    bbox: BBox
    polygon: list[list[int]]
    score: float


@dataclass
class TextRegion:
    bbox: BBox
    polygon: list[list[int]]
    text: str
    confidence: float

    @property
    def center_x(self) -> float:
        return 0.5 * (self.bbox[0] + self.bbox[2])

    @property
    def center_y(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])

    @property
    def height(self) -> int:
        return max(1, self.bbox[3] - self.bbox[1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": self.bbox,
            "polygon": self.polygon,
            "text": self.text,
            "confidence": round(float(self.confidence), 4),
        }


@dataclass
class FieldExtraction:
    value: Any
    confidence: float
    bbox: BBox | None = None
    raw_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "confidence": round(float(self.confidence), 4),
            "bbox": self.bbox,
            "raw_text": self.raw_text,
        }


@dataclass
class ParsedLineItem:
    name: str
    quantity: int
    unit_price: float
    line_total: float
    confidence: float
    bbox: BBox | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "quantity": int(self.quantity),
            "unit_price": round(float(self.unit_price), 2),
            "line_total": round(float(self.line_total), 2),
            "confidence": round(float(self.confidence), 4),
            "bbox": self.bbox,
        }


@dataclass
class ExtractedReceipt:
    merchant_name: FieldExtraction
    date: FieldExtraction
    receipt_no: FieldExtraction
    currency: str
    line_items: list[ParsedLineItem] = field(default_factory=list)
    subtotal: FieldExtraction = field(default_factory=lambda: FieldExtraction(None, 0.0))
    tax: FieldExtraction = field(default_factory=lambda: FieldExtraction(0.0, 1.0))
    discount: FieldExtraction = field(default_factory=lambda: FieldExtraction(0.0, 1.0))
    total: FieldExtraction = field(default_factory=lambda: FieldExtraction(None, 0.0))
    raw_regions: list[TextRegion] = field(default_factory=list)

    def to_structured_dict(self) -> dict[str, Any]:
        return {
            "merchant_name": self.merchant_name.value,
            "date": self.date.value,
            "receipt_no": self.receipt_no.value,
            "currency": self.currency,
            "line_items": [item.to_dict() for item in self.line_items],
            "subtotal": self.subtotal.value,
            "tax": self.tax.value,
            "discount": self.discount.value,
            "total": self.total.value,
            "field_confidences": {
                "merchant_name": round(float(self.merchant_name.confidence), 4),
                "date": round(float(self.date.confidence), 4),
                "receipt_no": round(float(self.receipt_no.confidence), 4),
                "subtotal": round(float(self.subtotal.confidence), 4),
                "tax": round(float(self.tax.confidence), 4),
                "discount": round(float(self.discount.confidence), 4),
                "total": round(float(self.total.confidence), 4),
                "line_items": round(
                    sum(i.confidence for i in self.line_items) / len(self.line_items), 4
                )
                if self.line_items
                else 0.0,
            },
            "field_bboxes": {
                "merchant_name": self.merchant_name.bbox,
                "date": self.date.bbox,
                "receipt_no": self.receipt_no.bbox,
                "subtotal": self.subtotal.bbox,
                "tax": self.tax.bbox,
                "discount": self.discount.bbox,
                "total": self.total.bbox,
            },
        }
