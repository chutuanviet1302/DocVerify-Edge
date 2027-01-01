"""Multilingual, Multi-Layout Spatial Key Information Extraction (KIE) parser for receipts & invoices.

Supports:
  - Standard single-line thermal receipts (EN / USD)
  - 2-line POS receipts (Line 1: Item Name, Line 2: QTY x UNIT_PRICE ... LINE_TOTAL)
  - 4-column structured tables & B2B VAT invoices (ITEM | QTY | UNIT | TOTAL)
  - Vietnamese receipts (VND thousand-dot format, TAM TINH / THUE GTGT / TONG CONG)
  - Japanese Konbini / restaurant receipts (JPY ¥, 小計 / 消費税 / 合計)
  - Real CORD v2 receipts (IDR thousand-comma/dot prices, PB1/PPN/SVC service charges, TUNAI/KEMBALI)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz

from src.models.base import (
    BBox,
    ExtractedReceipt,
    FieldExtraction,
    ParsedLineItem,
    TextRegion,
)
from src.models.spatial_kie import RowInput, SpatialLayoutKIEPredictor

DEFAULT_SPATIAL_KIE_ONNX = Path(__file__).resolve().parent.parent.parent / "artifacts" / "models" / "spatial_kie.onnx"

# Matches decimal prices ($18.70, 1,250.50), thousand-grouped ints (55.000, 125,000), or JPY/VND/Rp tagged numbers
MONEY_TOKEN_REGEX = re.compile(
    r"(?P<sign>-?)\s*"
    r"(?:"
    r"(?P<prefix_curr>[$＄€£¥￥]|RP\.?|USD|EUR|JPY)\s*(?P<num_prefixed>\d{1,3}(?:[.,]\d{3})+|\d+(?:\.\d{2})?)"
    r"|"
    r"(?P<num_plain>\d{1,3}(?:[.,]\d{3})+(?:\.\d{2})?|\d+\.\d{2}|\d{2,5}00)"
    r"(?:\s*(?P<suffix_curr>VND|VNĐ|Đ|D|USD|EUR|JPY|円|RP))?"
    r")(?![0-9A-Za-z])",
    re.IGNORECASE,
)

DATE_REGEX = re.compile(
    r"\b(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\b"
)
RECEIPT_NO_REGEX = re.compile(
    r"(?:NO|INV|RECEIPT|HD|POS|TBL|VAT|#)\s*[:#-]?\s*([A-Z0-9-]{4,})",
    re.IGNORECASE,
)
QTY_PREFIX_REGEX = re.compile(r"^(\d{1,2})\s*[xX*@]\s*([A-Za-z\u00C0-\u1EF9\u3040-\u9FFF].+)$")
QTY_ONLY_LINE_REGEX = re.compile(r"^\s*(\d{1,2})\s*[xX*@]\s*(.+)$")
LEADING_INT_QTY_REGEX = re.compile(r"^(\d{1,2})\s+([A-Za-z\u00C0-\u1EF9\u3040-\u9FFF].+)$")

SUMMARY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "subtotal": (
        "SUBTOTAL",
        "SUB TOTAL",
        "SUB-TOTAL",
        "SUBTL",
        "TAM TINH",
        "TẠM TÍNH",
        "CONG TIEN HANG",
        "小計",
    ),
    "tax": (
        "TAX",
        "VAT",
        "GST",
        "IVA",
        "PPN",
        "PB1",
        "PB 1",
        "THUE",
        "THUẾ",
        "GTGT",
        "消費税",
        "内消費税",
        "外税",
        "SERVICE",
        "SERV CHG",
        "SVC",
    ),
    "discount": (
        "DISCOUNT",
        "DISC",
        "DISKON",
        "COUPON",
        "GIAM GIA",
        "GIẢM GIÁ",
        "CHIET KHAU",
        "割引",
        "値引",
    ),
    "total": (
        "GRAND TOTAL",
        "AMOUNT DUE",
        "BALANCE DUE",
        "NET TOTAL",
        "TOTAL DUE",
        "TOTAL",
        "TONG CONG",
        "TỔNG CỘNG",
        "TONG THANH TOAN",
        "THANH TOAN",
        "合計",
        "お買上計",
        "お会計",
    ),
}

PAYMENT_STOP_KEYWORDS = (
    "CASH",
    "CHANGE",
    "TENDERED",
    "CREDIT CARD",
    "DEBIT",
    "VISA",
    "MASTERCARD",
    "TUNAI",
    "KEMBALI",
    "KEMBALIAN",
    "TIEN MAT",
    "TIEN THUA",
    "お預り",
    "お釣り",
    "GO-PAY",
    "GOPAY",
    "OVO",
    "QRIS",
    "EDC ",
    "CIMB",
    "MANDIRI",
    "BCA ",
)

TOTAL_EXCLUDE_KEYWORDS = (
    "SUBTOTAL",
    "SUB TOTAL",
    "SUB-TOTAL",
    "TOTAL QTY",
    "TOTAL ITEM",
    "TOTAL PCS",
    "TOTAL UNIT",
)

IGNORED_HEADER_TOKENS = (
    "DATE",
    "NGAY",
    "日付",
    "TIME",
    "NO:",
    "INV:",
    "MST:",
    "TAX INVOICE",
    "QTY",
    "ITEM",
    "AMOUNT",
    "PRICE",
    "TEN HANG",
    "THANH TIEN",
    "SL ",
    "品名",
    "金額",
    "RECEIPT",
    "THANK YOU",
    "CAM ON",
    "ありがとう",
    "TEL",
    "PHONE",
    "DESCRIPTION",
    "UNIT",
    "TOTAL",
    "PAID",
)


@dataclass
class VisualRow:
    regions: list[TextRegion]
    y_center: float

    @property
    def text(self) -> str:
        ordered = sorted(self.regions, key=lambda r: r.bbox[0])
        return " ".join(r.text.strip() for r in ordered if r.text.strip())

    @property
    def bbox(self) -> BBox:
        x1 = min(r.bbox[0] for r in self.regions)
        y1 = min(r.bbox[1] for r in self.regions)
        x2 = max(r.bbox[2] for r in self.regions)
        y2 = max(r.bbox[3] for r in self.regions)
        return [x1, y1, x2, y2]

    @property
    def mean_confidence(self) -> float:
        if not self.regions:
            return 0.0
        return sum(r.confidence for r in self.regions) / len(self.regions)


@dataclass
class MoneyMatch:
    value: float
    currency: str | None
    start: int
    end: int
    raw: str


def _is_divider_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    return len(re.sub(r"[-=_*.\s|]", "", stripped)) == 0


def _merge_bboxes(b1: BBox, b2: BBox) -> BBox:
    return [min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3])]


def _normalize_money_number(raw_num: str, currency: str | None) -> float | None:
    """Convert decimal ($18.70) or thousand-grouped (55.000 / 25,000 / 1,280) strings into float."""
    cleaned = raw_num.strip()
    if not cleaned:
        return None
    # Thousand-grouped integer without fractional cents: e.g. 55.000, 1.250.000, 25,000
    if re.match(r"^\d{1,3}([.,]\d{3})+$", cleaned):
        digits = cleaned.replace(".", "").replace(",", "")
        try:
            return float(digits)
        except ValueError:
            return None
    # Standard decimal with optional thousand commas: e.g. 1,250.50 or 18.70
    normalized = cleaned.replace(",", "")
    try:
        val = float(normalized)
        return round(val, 0 if currency in {"VND", "JPY", "IDR"} else 2)
    except ValueError:
        return None


def _extract_money_matches(text: str) -> list[MoneyMatch]:
    """Extract all monetary amounts from a visual row while ignoring dates and phone/tax IDs."""
    # Mask ISO/slash dates first so "2026.03.14" is never parsed as money
    masked = DATE_REGEX.sub(lambda m: " " * len(m.group(0)), text)
    currency_map = {
        "$": "USD",
        "＄": "USD",
        "€": "EUR",
        "£": "GBP",
        "¥": "JPY",
        "￥": "JPY",
        "円": "JPY",
        "VND": "VND",
        "VNĐ": "VND",
        "Đ": "VND",
        "D": "VND",
        "RP": "IDR",
        "RP.": "IDR",
    }

    matches: list[MoneyMatch] = []
    for m in MONEY_TOKEN_REGEX.finditer(masked):
        raw_num = m.group("num_prefixed") or m.group("num_plain")
        if not raw_num:
            continue
        curr_raw = (m.group("prefix_curr") or m.group("suffix_curr") or "").upper()
        currency = currency_map.get(curr_raw, curr_raw or None)

        # Allow bare 4-7 digit integers ending in 00 (common IDR/VND prices like 17500, 91000)
        is_round_hundreds = raw_num.isdigit() and len(raw_num) >= 4 and raw_num.endswith("00")
        if not curr_raw and "." not in raw_num and "," not in raw_num and not is_round_hundreds:
            continue

        # Detect implicit IDR when thousand-dot or round-hundreds integer appears without symbol
        if currency is None and (re.match(r"^\d{1,3}(\.\d{3})+$", raw_num) or is_round_hundreds):
            currency = "IDR"

        val = _normalize_money_number(raw_num, currency)
        if val is None:
            continue
        if m.group("sign") == "-":
            val = -abs(val)

        matches.append(
            MoneyMatch(
                value=val,
                currency=currency,
                start=m.start(),
                end=m.end(),
                raw=m.group(0),
            )
        )
    return matches


def _normalize_date(raw_date: str) -> str:
    cleaned = raw_date.replace("/", "-").replace(".", "-")
    parts = cleaned.split("-")
    if len(parts) == 3:
        if len(parts[0]) == 4:
            return f"{parts[0]}-{int(parts[1]):02d}-{int(parts[2]):02d}"
        if len(parts[2]) == 4:
            return f"{parts[2]}-{int(parts[1]):02d}-{int(parts[0]):02d}"
    return cleaned


def _group_regions_into_rows(regions: list[TextRegion]) -> list[VisualRow]:
    """Group OCR text boxes into horizontal visual lines based on vertical alignment."""
    valid = [r for r in regions if r.text.strip() and not _is_divider_text(r.text)]
    if not valid:
        return []

    sorted_regions = sorted(valid, key=lambda r: (r.center_y, r.bbox[0]))
    rows: list[VisualRow] = []

    for region in sorted_regions:
        placed = False
        for row in rows:
            avg_h = sum(r.height for r in row.regions) / len(row.regions)
            tolerance = max(10.0, 0.56 * max(avg_h, region.height))
            if abs(region.center_y - row.y_center) <= tolerance:
                row.regions.append(region)
                row.y_center = sum(r.center_y for r in row.regions) / len(row.regions)
                placed = True
                break
        if not placed:
            rows.append(VisualRow(regions=[region], y_center=region.center_y))

    for row in rows:
        row.regions.sort(key=lambda r: r.bbox[0])
    rows.sort(key=lambda r: r.y_center)
    return rows


def _is_header_or_metadata(upper_text: str) -> bool:
    if any(tok in upper_text for tok in IGNORED_HEADER_TOKENS):
        return True
    # Pure address-like rows (street numbers + city names)
    if re.search(r"\b(TOKYO|HCMC|HANOI|DA NANG|QUAN \d|SHIBUYA|SHINJUKU|DIST \d|TOWER)\b", upper_text):
        return True
    return False


class ReceiptKIEParser:
    """Hybrid KIE Parser combining learned SpatialLayoutKIE (ONNX Transformer) + multi-currency rules."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        use_learned_kie: bool = True,
    ) -> None:
        self._predictor: SpatialLayoutKIEPredictor | None = None
        self.kie_mode = "rule_based"
        if use_learned_kie:
            resolved = Path(model_path) if model_path else DEFAULT_SPATIAL_KIE_ONNX
            if resolved.exists():
                self._predictor = SpatialLayoutKIEPredictor(resolved)
                self.kie_mode = "hybrid_spatial_kie_onnx"

    def parse(self, regions: list[TextRegion]) -> ExtractedReceipt:
        rows = _group_regions_into_rows(regions)
        currency = "USD"
        merchant = FieldExtraction(value=None, confidence=0.0)
        date_field = FieldExtraction(value=None, confidence=0.0)
        receipt_no = FieldExtraction(value=None, confidence=0.0)
        subtotal = FieldExtraction(value=None, confidence=1.0)
        tax = FieldExtraction(value=0.0, confidence=1.0)
        discount = FieldExtraction(value=0.0, confidence=1.0)
        total = FieldExtraction(value=None, confidence=0.0)
        line_items: list[ParsedLineItem] = []

        row_money_lists = [_extract_money_matches(r.text) for r in rows]

        # Run learned 2D-Layout Transformer ONNX model (~1.5 ms/receipt) when enabled
        learned_preds: list[dict[str, object]] | None = None
        if self._predictor is not None and rows:
            row_inputs = [
                RowInput(
                    text=r.text,
                    bbox=r.bbox,
                    money_values=[abs(m.value) for m in mlist],
                )
                for r, mlist in zip(rows, row_money_lists, strict=False)
            ]
            learned_preds = self._predictor.predict_rows(row_inputs)

        # 1. Detect merchant name (learned MERCHANT label or top-most non-metadata row without price)
        merchant_row_idx = -1
        if learned_preds is not None:
            for idx, (row, pred) in enumerate(zip(rows[:5], learned_preds[:5], strict=False)):
                if (
                    pred["label"] == "MERCHANT"
                    and float(pred["confidence"]) >= 0.55
                    and not row_money_lists[idx]
                    and not DATE_REGEX.search(row.text)
                    and sum(ch.isalpha() for ch in row.text) >= 4
                ):
                    merchant = FieldExtraction(
                        value=row.text.strip(),
                        confidence=row.mean_confidence,
                        bbox=row.bbox,
                        raw_text=row.text,
                    )
                    merchant_row_idx = idx
                    break

        if merchant.value is None:
            for idx, row in enumerate(rows[:4]):
                upper = row.text.upper()
                if any(tok in upper for tok in ("DATE", "NGAY", "日付", "NO:", "QTY", "ITEM", "AMOUNT", "TAX INVOICE")):
                    continue
                if DATE_REGEX.search(row.text) or row_money_lists[idx]:
                    continue
                if sum(ch.isalpha() for ch in row.text) >= 4:
                    merchant = FieldExtraction(
                        value=row.text.strip(),
                        confidence=row.mean_confidence,
                        bbox=row.bbox,
                        raw_text=row.text,
                    )
                    merchant_row_idx = idx
                    break

        # 2. Scan rows sequentially with Hybrid (Learned Transformer + Exact Keyword) classification
        has_seen_summary = False
        has_seen_payment = False
        pending_name_row: VisualRow | None = None
        tax_accum = 0.0
        tax_confs: list[float] = []
        tax_bbox: BBox | None = None

        for idx, row in enumerate(rows):
            text = row.text.strip()
            upper = text.upper()
            money_matches = row_money_lists[idx]
            pred_label = str(learned_preds[idx]["label"]) if learned_preds is not None else None
            pred_conf = float(learned_preds[idx]["confidence"]) if learned_preds is not None else 0.0

            if date_field.value is None:
                date_match = DATE_REGEX.search(text)
                if date_match:
                    date_region = next(
                        (r for r in row.regions if DATE_REGEX.search(r.text)),
                        row.regions[0],
                    )
                    date_field = FieldExtraction(
                        value=_normalize_date(date_match.group(1)),
                        confidence=date_region.confidence,
                        bbox=date_region.bbox,
                        raw_text=date_region.text,
                    )

            if receipt_no.value is None:
                no_match = RECEIPT_NO_REGEX.search(text)
                if no_match:
                    no_region = next(
                        (r for r in row.regions if RECEIPT_NO_REGEX.search(r.text)),
                        row.regions[-1],
                    )
                    receipt_no = FieldExtraction(
                        value=no_match.group(1),
                        confidence=no_region.confidence,
                        bbox=no_region.bbox,
                        raw_text=no_region.text,
                    )

            for mm in money_matches:
                if mm.currency:
                    currency = mm.currency

            # Ignore payment/tender rows (CASH, CHANGE, TUNAI, KEMBALI, EDC, or learned PAYMENT_IGNORE)
            is_payment_row = any(kw in upper for kw in PAYMENT_STOP_KEYWORDS) or (
                pred_label == "PAYMENT_IGNORE" and pred_conf >= 0.65
            )
            if is_payment_row:
                has_seen_payment = True
                pending_name_row = None
                continue

            if has_seen_payment and learned_preds is None:
                continue

            if money_matches:
                rightmost = money_matches[-1]
                price_region = row.regions[-1]
                rule_summary = self._match_summary_label(upper)

                # Fuse exact keyword signal with learned 2D-Layout Transformer prediction
                matched_summary = rule_summary
                if matched_summary is None and pred_label is not None and pred_conf >= 0.55:
                    learned_to_summary = {
                        "SUBTOTAL": "subtotal",
                        "TAX_SERVICE": "tax",
                        "DISCOUNT": "discount",
                        "TOTAL": "total",
                    }
                    matched_summary = learned_to_summary.get(pred_label)
                elif (
                    pred_label in {"ITEM_LINE", "ITEM_PRICE_CONT"}
                    and pred_conf >= 0.85
                    and rule_summary not in {"subtotal", "total"}
                ):
                    # Learned Transformer overrides weak fuzzy false positives on item names
                    matched_summary = None

                if matched_summary == "subtotal":
                    has_seen_summary = True
                    pending_name_row = None
                    subtotal = FieldExtraction(
                        value=abs(rightmost.value),
                        confidence=price_region.confidence,
                        bbox=row.bbox,
                        raw_text=text,
                    )
                    continue
                if matched_summary == "tax":
                    has_seen_summary = True
                    pending_name_row = None
                    tax_accum = round(tax_accum + abs(rightmost.value), 2)
                    tax_confs.append(price_region.confidence)
                    tax_bbox = row.bbox if tax_bbox is None else _merge_bboxes(tax_bbox, row.bbox)
                    tax = FieldExtraction(
                        value=tax_accum,
                        confidence=min(tax_confs),
                        bbox=tax_bbox,
                        raw_text=text,
                    )
                    continue
                if matched_summary == "discount":
                    has_seen_summary = True
                    pending_name_row = None
                    discount = FieldExtraction(
                        value=abs(rightmost.value),
                        confidence=price_region.confidence,
                        bbox=row.bbox,
                        raw_text=text,
                    )
                    continue
                if matched_summary == "total":
                    has_seen_summary = True
                    pending_name_row = None
                    total = FieldExtraction(
                        value=abs(rightmost.value),
                        confidence=price_region.confidence,
                        bbox=row.bbox,
                        raw_text=text,
                    )
                    continue

                # Skip non-item metadata rows flagged confidently as OTHER / DATE_META by Transformer
                if pred_label in {"OTHER", "DATE_META", "MERCHANT"} and pred_conf >= 0.80:
                    pending_name_row = None
                    continue

                is_allowed_item = (
                    (not has_seen_summary and idx != merchant_row_idx)
                    or (pred_label in {"ITEM_LINE", "ITEM_PRICE_CONT"} and pred_conf >= 0.65)
                )
                if is_allowed_item and idx != merchant_row_idx:
                    item = self._parse_line_item_row(row, money_matches, pending_name_row)
                    if item is not None:
                        line_items.append(item)
                        pending_name_row = None
            else:
                # Row with no price: Line 1 of a 2-line POS item
                is_learned_name_cont = pred_label == "ITEM_NAME_CONT" and pred_conf >= 0.50
                is_rule_name_cont = (
                    not has_seen_summary
                    and idx > merchant_row_idx
                    and not _is_header_or_metadata(upper)
                    and not DATE_REGEX.search(text)
                    and sum(ch.isalpha() for ch in text) >= 3
                )
                if is_learned_name_cont or (is_rule_name_cont and not (pred_label == "OTHER" and pred_conf >= 0.80)):
                    pending_name_row = row
                else:
                    pending_name_row = None

        if subtotal.value is None and line_items:
            inferred_sub = round(sum(i.line_total for i in line_items), 2)
            mean_item_conf = sum(i.confidence for i in line_items) / len(line_items)
            subtotal = FieldExtraction(value=inferred_sub, confidence=mean_item_conf)

        return ExtractedReceipt(
            merchant_name=merchant,
            date=date_field,
            receipt_no=receipt_no,
            currency=currency,
            line_items=line_items,
            subtotal=subtotal,
            tax=tax,
            discount=discount,
            total=total,
            raw_regions=regions,
        )

    @staticmethod
    def _match_summary_label(upper_text: str) -> str | None:
        # Check exact substring matches first (subtotal BEFORE total because SUBTOTAL contains TOTAL)
        for field_name in ("subtotal", "tax", "discount"):
            if any(kw in upper_text for kw in SUMMARY_KEYWORDS[field_name]):
                return field_name
        if any(ex in upper_text for ex in TOTAL_EXCLUDE_KEYWORDS):
            return None
        if any(kw in upper_text for kw in SUMMARY_KEYWORDS["total"]):
            return "total"

        # Fuzzy fallback for noisy thermal OCR typos (e.g. "SUSTSTAL", "DISOOONT", "TOTAI")
        label_tokens = [tok for tok in re.findall(r"[A-Z]{4,12}", upper_text)]
        fuzzy_targets = (
            ("subtotal", ("SUBTOTAL",)),
            ("discount", ("DISCOUNT", "DISKON")),
            ("total", ("TOTAL", "GRANDTOTAL")),
        )
        for tok in label_tokens:
            for field_name, targets in fuzzy_targets:
                if any(fuzz.ratio(tok, target) >= 74.0 for target in targets):
                    return field_name
        return None

    @staticmethod
    def _parse_line_item_row(
        row: VisualRow,
        money_matches: list[MoneyMatch],
        pending_name_row: VisualRow | None,
    ) -> ParsedLineItem | None:
        full_text = row.text.strip()
        upper = full_text.upper()
        if any(tok in upper for tok in ("DATE:", "NGAY:", "NO:", "MST:", "THANK YOU", "CAM ON")):
            return None

        line_total = abs(money_matches[-1].value)

        # Case 1: 2-line POS continuation row (e.g., "2 x $3.50    $7.00") paired with pending_name_row
        qty_only = QTY_ONLY_LINE_REGEX.match(full_text)
        if pending_name_row is not None and qty_only:
            qty = max(1, int(qty_only.group(1)))
            unit_price = (
                abs(money_matches[0].value) if len(money_matches) >= 2 else round(line_total / qty, 2)
            )
            combined_conf = 0.5 * (pending_name_row.mean_confidence + row.mean_confidence)
            return ParsedLineItem(
                name=pending_name_row.text.strip(),
                quantity=qty,
                unit_price=round(unit_price, 2),
                line_total=round(line_total, 2),
                confidence=combined_conf,
                bbox=_merge_bboxes(pending_name_row.bbox, row.bbox),
            )

        # Case 2: 4-column table row (e.g., "USB-C CABLE 2M   2   $11.50   $23.00")
        if len(money_matches) >= 2:
            first_money = money_matches[0]
            prefix = full_text[: first_money.start].strip()
            unit_price = abs(first_money.value)
            # Check trailing integer quantity right before unit price
            tail_qty = re.match(r"^(.+?)\s+(\d{1,2})\s*[xX*@]?$", prefix)
            if tail_qty:
                name = tail_qty.group(1).strip()
                qty = max(1, int(tail_qty.group(2)))
                return ParsedLineItem(
                    name=name,
                    quantity=qty,
                    unit_price=round(unit_price, 2),
                    line_total=round(line_total, 2),
                    confidence=row.mean_confidence,
                    bbox=row.bbox,
                )
            if prefix and len(prefix) >= 2:
                qty = max(1, int(round(line_total / unit_price))) if unit_price > 0 else 1
                return ParsedLineItem(
                    name=prefix,
                    quantity=qty,
                    unit_price=round(unit_price, 2),
                    line_total=round(line_total, 2),
                    confidence=row.mean_confidence,
                    bbox=row.bbox,
                )

        # Case 3: Standard single-line receipt row ("2x ICED LATTE $9.00" or "2 ICED LATTE 44,000")
        desc_part = full_text[: money_matches[-1].start].strip()
        if not desc_part or len(desc_part) < 2:
            if pending_name_row is not None:
                return ParsedLineItem(
                    name=pending_name_row.text.strip(),
                    quantity=1,
                    unit_price=round(line_total, 2),
                    line_total=round(line_total, 2),
                    confidence=0.5 * (pending_name_row.mean_confidence + row.mean_confidence),
                    bbox=_merge_bboxes(pending_name_row.bbox, row.bbox),
                )
            return None

        qty = 1
        name = desc_part
        qty_match = QTY_PREFIX_REGEX.match(desc_part)
        if qty_match:
            qty = max(1, int(qty_match.group(1)))
            name = qty_match.group(2).strip()
        else:
            alt_qty = LEADING_INT_QTY_REGEX.match(desc_part)
            if alt_qty:
                qty = max(1, int(alt_qty.group(1)))
                name = alt_qty.group(2).strip()

        unit_price = round(line_total / qty, 2)
        return ParsedLineItem(
            name=name,
            quantity=qty,
            unit_price=unit_price,
            line_total=round(line_total, 2),
            confidence=row.mean_confidence,
            bbox=row.bbox,
        )
