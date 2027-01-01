"""Lightweight 2D-Spatial Layout Transformer (SpatialLayoutKIE) for receipt/invoice line classification.

Designed for NVIDIA GTX 1650 (4GB VRAM) and Edge CPU deployment:
  - ~950K parameters (~3.8 MB FP32 ONNX, ~1.0 MB INT8 ONNX)
  - Language-agnostic hashed character n-grams + 2D normalized layout + financial/arithmetic cues
  - 3-layer Transformer Encoder enabling full-page cross-row context attention
  - ~2-4 ms inference latency per receipt via ONNX Runtime
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

KIE_LABELS: tuple[str, ...] = (
    "OTHER",
    "MERCHANT",
    "DATE_META",
    "ITEM_LINE",
    "ITEM_NAME_CONT",
    "ITEM_PRICE_CONT",
    "SUBTOTAL",
    "TAX_SERVICE",
    "DISCOUNT",
    "TOTAL",
    "PAYMENT_IGNORE",
)
LABEL_TO_ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(KIE_LABELS)}
NUM_KIE_CLASSES = len(KIE_LABELS)

CHAR_HASH_DIM = 128
SPATIAL_DIM = 12
STRUCTURAL_DIM = 20
ROW_FEATURE_DIM = CHAR_HASH_DIM + SPATIAL_DIM + STRUCTURAL_DIM  # 160

_DATE_RE = re.compile(r"\b(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\b")
_QTY_PREFIX_RE = re.compile(r"^\s*\d{1,2}\s*[xX*@]\s*\S")
_QTY_PRICE_CONT_RE = re.compile(r"^\s*\d{1,2}\s*[xX*@]\s*[$＄€£¥￥Rp.\s]*\d")
_MONEY_SIMPLE_RE = re.compile(
    r"(?:[$＄€£¥￥]|RP\.?)\s*\d[\d.,]*|\d{1,3}(?:[.,]\d{3})+(?:\.\d{2})?|\d+\.\d{2}|\b\d{2,5}00\b",
    re.IGNORECASE,
)
_CURRENCY_SYM_RE = re.compile(r"[$＄€£¥￥]|VND|VNĐ|USD|EUR|JPY|RP\.?|円", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u3040-\u9FFF]")


@dataclass(frozen=True)
class RowInput:
    """Minimal representation of a visual receipt line for feature extraction."""

    text: str
    bbox: list[int]  # [x1, y1, x2, y2]
    money_values: list[float]


def _stable_hash(token: str) -> int:
    """Deterministic FNV-1a 32-bit hash (invariant across Python processes & platforms)."""
    h = 2166136261
    for byte in token.encode("utf-8", errors="ignore"):
        h ^= byte
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def _char_ngram_vector(text: str, dim: int = CHAR_HASH_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    cleaned = re.sub(r"\d+", "#", text.upper().strip())
    if not cleaned:
        return vec
    padded = f"^{cleaned}$"
    # Character 2-grams and 3-grams capture multilingual roots & tolerate OCR typos (e.g. SUSTSTAL)
    for n in (2, 3):
        for i in range(len(padded) - n + 1):
            gram = padded[i : i + n]
            h = _stable_hash(gram)
            idx = h % dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec[idx] += sign

    # Word unigrams (normalized)
    for word in re.findall(r"[A-Z\u00C0-\u1EF9\u3040-\u9FFF]{2,}", cleaned):
        h = _stable_hash(f"W:{word}")
        vec[h % dim] += 1.5 if ((h >> 8) & 1) == 0 else -1.5

    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def _quick_money_values(text: str) -> list[float]:
    masked = _DATE_RE.sub(" ", text)
    vals: list[float] = []
    for m in _MONEY_SIMPLE_RE.finditer(masked):
        raw = re.sub(r"[^0-9.,]", "", m.group(0))
        if not raw:
            continue
        if re.match(r"^\d{1,3}([.,]\d{3})+$", raw):
            raw = raw.replace(".", "").replace(",", "")
        else:
            raw = raw.replace(",", "")
        try:
            v = abs(float(raw))
            if v > 0:
                vals.append(v)
        except ValueError:
            continue
    return vals


def extract_receipt_row_features(
    rows: list[RowInput],
    page_width: float | None = None,
    page_height: float | None = None,
) -> np.ndarray:
    """Build [num_rows, ROW_FEATURE_DIM] float32 matrix for a receipt's visual rows."""
    n = len(rows)
    if n == 0:
        return np.zeros((0, ROW_FEATURE_DIM), dtype=np.float32)

    max_x = page_width or float(max((r.bbox[2] for r in rows), default=1))
    max_y = page_height or float(max((r.bbox[3] for r in rows), default=1))
    max_x = max(max_x, 1.0)
    max_y = max(max_y, 1.0)

    row_moneys: list[list[float]] = [
        r.money_values if r.money_values is not None else _quick_money_values(r.text)
        for r in rows
    ]
    all_amounts = [v for vals in row_moneys for v in vals if v > 0]
    doc_max_money = max(all_amounts) if all_amounts else 1.0

    feats = np.zeros((n, ROW_FEATURE_DIM), dtype=np.float32)
    running_sum = 0.0

    for i, row in enumerate(rows):
        text = row.text.strip()
        x1, y1, x2, y2 = row.bbox
        x1_n = min(1.0, max(0.0, x1 / max_x))
        y1_n = min(1.0, max(0.0, y1 / max_y))
        x2_n = min(1.0, max(0.0, x2 / max_x))
        y2_n = min(1.0, max(0.0, y2 / max_y))
        cx_n = 0.5 * (x1_n + x2_n)
        cy_n = 0.5 * (y1_n + y2_n)
        w_n = max(0.0, x2_n - x1_n)
        h_n = max(0.0, y2_n - y1_n)

        gap_above = (y1 - rows[i - 1].bbox[3]) / max_y if i > 0 else y1_n
        gap_below = (rows[i + 1].bbox[1] - y2) / max_y if i < n - 1 else (1.0 - y2_n)
        row_pos = i / float(max(n - 1, 1))

        # 1. Char n-gram vector [0:128]
        feats[i, :CHAR_HASH_DIM] = _char_ngram_vector(text, CHAR_HASH_DIM)

        # 2. Spatial geometry [128:140]
        feats[i, CHAR_HASH_DIM : CHAR_HASH_DIM + SPATIAL_DIM] = [
            x1_n,
            y1_n,
            x2_n,
            y2_n,
            cx_n,
            cy_n,
            w_n,
            h_n,
            row_pos,
            max(-0.2, min(1.0, gap_above)),
            max(-0.2, min(1.0, gap_below)),
            1.0 if row_pos < 0.25 else 0.0,
        ]

        # 3. Structural & financial cues [140:160]
        vals = row_moneys[i]
        row_max_val = max(vals) if vals else 0.0
        length = max(len(text), 1)
        digits = sum(c.isdigit() for c in text)
        alphas = sum(c.isalpha() for c in text)
        uppers = sum(c.isupper() for c in text)
        puncts = sum(not c.isalnum() and not c.isspace() for c in text)
        words = text.split()

        matches_running = 0.0
        if row_max_val > 0 and running_sum > 0:
            rel_err = abs(row_max_val - running_sum) / max(running_sum, 1.0)
            if rel_err <= 0.015:
                matches_running = 1.0
            elif 0.03 <= (row_max_val - running_sum) / max(running_sum, 1.0) <= 0.22:
                # Within typical 5%-20% tax/service band above running subtotal
                matches_running = 0.5

        feats[i, CHAR_HASH_DIM + SPATIAL_DIM :] = [
            min(len(vals), 4) / 4.0,
            1.0 if _CURRENCY_SYM_RE.search(text) else 0.0,
            1.0 if _QTY_PREFIX_RE.match(text) else 0.0,
            1.0 if _QTY_PRICE_CONT_RE.match(text) else 0.0,
            1.0 if _DATE_RE.search(text) else 0.0,
            1.0 if "-" in text else 0.0,
            1.0 if "%" in text else 0.0,
            digits / float(length),
            alphas / float(length),
            uppers / float(max(alphas, 1)),
            puncts / float(length),
            min(math.log1p(length) / 5.0, 1.0),
            min(len(words) / 12.0, 1.0),
            min(math.log1p(row_max_val) / 15.0, 1.0),
            min(row_max_val / doc_max_money, 1.0) if row_max_val > 0 else 0.0,
            1.0 if (row_max_val > 0 and abs(row_max_val - doc_max_money) / doc_max_money < 0.005) else 0.0,
            matches_running,
            1.0 if row_pos >= 0.5 else 0.0,
            1.0 if row_pos >= 0.67 else 0.0,
            1.0 if _CJK_RE.search(text) else 0.0,
        ]

        # Accumulate plausible line-item sum for downstream subtotal/total arithmetic cues
        if vals and row_pos < 0.78 and matches_running == 0.0:
            running_sum += vals[-1]

    return feats


class SpatialLayoutKIE(nn.Module):
    """Mini 2D-Layout Transformer Encoder classifying every visual row on a receipt."""

    def __init__(
        self,
        input_dim: int = ROW_FEATURE_DIM,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 3,
        num_classes: int = NUM_KIE_CLASSES,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: [batch_size, seq_len, input_dim] float32 row features
        Returns:
            logits: [batch_size, seq_len, num_classes]
        """
        h = self.input_proj(x)
        encoded = self.encoder(h)
        return self.head(encoded)


MAX_SEQ_LEN = 64


class SpatialLayoutKIEPredictor:
    """Fast ONNX Runtime predictor for trained SpatialLayoutKIE (~1.5 ms/receipt)."""

    def __init__(self, model_path: Path | str) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"SpatialLayoutKIE ONNX model not found: {self.model_path}")
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def predict_rows(
        self,
        rows: list[RowInput],
        page_width: float | None = None,
        page_height: float | None = None,
    ) -> list[dict[str, Any]]:
        if not rows:
            return []
        capped_rows = rows[:MAX_SEQ_LEN]
        feats = extract_receipt_row_features(capped_rows, page_width=page_width, page_height=page_height)
        padded = np.zeros((1, MAX_SEQ_LEN, ROW_FEATURE_DIM), dtype=np.float32)
        padded[0, : len(capped_rows)] = feats

        logits_full = self.session.run(None, {self.input_name: padded})[0][0]  # [64, C]
        logits = logits_full[: len(capped_rows)]
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(shifted)
        probs /= np.sum(probs, axis=-1, keepdims=True)

        predictions: list[dict[str, Any]] = []
        for idx in range(len(rows)):
            if idx < len(capped_rows):
                cls_id = int(np.argmax(probs[idx]))
                predictions.append(
                    {
                        "label": KIE_LABELS[cls_id],
                        "confidence": float(probs[idx, cls_id]),
                        "probs": {KIE_LABELS[c]: float(probs[idx, c]) for c in range(NUM_KIE_CLASSES)},
                    }
                )
            else:
                predictions.append({"label": "OTHER", "confidence": 0.5, "probs": {}})
        return predictions
