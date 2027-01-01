"""Unit tests for multilingual multi-layout KIE parser, verification rules, metrics & taxonomy."""

from __future__ import annotations

from src.models.base import ExtractedReceipt, FieldExtraction, ParsedLineItem, TextRegion
from src.models.kie_parser import ReceiptKIEParser
from src.verification import (
    VerificationEngine,
    classify_failure,
    compute_cer,
    compute_entity_f1,
    compute_wer,
    summarize_failure_taxonomy,
)


def _region(text: str, x1: int, y1: int, x2: int, y2: int, conf: float = 0.97) -> TextRegion:
    return TextRegion(
        bbox=[x1, y1, x2, y2],
        polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        text=text,
        confidence=conf,
    )


def test_kie_parser_extracts_standard_receipt() -> None:
    regions = [
        _region("TOKYO ROASTERY COFFEE", 120, 40, 480, 70, 0.99),
        _region("DATE: 2026-03-14", 40, 110, 200, 130, 0.98),
        _region("NO: INV-1001", 460, 110, 600, 130, 0.99),
        _region("2x ICED LATTE", 40, 210, 210, 234, 0.95),
        _region("$9.00", 530, 210, 600, 234, 0.99),
        _region("1XCOLD BREW", 40, 250, 200, 274, 0.94),
        _region("$4.00", 530, 250, 600, 274, 0.99),
        _region("SUBTOTAL", 40, 320, 150, 344, 0.99),
        _region("$13.00", 520, 320, 600, 344, 0.99),
        _region("TAX (10%)", 40, 360, 160, 384, 0.98),
        _region("$1.30", 530, 360, 600, 384, 0.99),
        _region("TOTAL", 40, 420, 120, 446, 0.99),
        _region("$14.30", 515, 420, 600, 446, 0.99),
    ]
    parsed = ReceiptKIEParser().parse(regions)

    assert parsed.merchant_name.value == "TOKYO ROASTERY COFFEE"
    assert parsed.date.value == "2026-03-14"
    assert len(parsed.line_items) == 2
    assert parsed.line_items[0].quantity == 2
    assert parsed.line_items[1].name == "COLD BREW"
    assert parsed.total.value == 14.30


def test_kie_parser_multiline_pos_and_4col_table() -> None:
    pos_regions = [
        _region("CIRCLE EDGE MART", 120, 30, 460, 60, 0.99),
        _region("COLD BREW BOTTLE", 40, 160, 280, 185, 0.96),
        _region("2 x $3.50", 60, 195, 180, 218, 0.95),
        _region("$7.00", 530, 195, 600, 218, 0.99),
        _region("SUBTOTAL", 40, 260, 150, 285, 0.99),
        _region("$7.00", 530, 260, 600, 285, 0.99),
        _region("TAX (10%)", 40, 300, 150, 325, 0.99),
        _region("$0.70", 530, 300, 600, 325, 0.99),
        _region("TOTAL", 40, 350, 130, 378, 0.99),
        _region("$7.70", 530, 350, 600, 378, 0.99),
    ]
    parsed_pos = ReceiptKIEParser().parse(pos_regions)
    assert len(parsed_pos.line_items) == 1
    assert parsed_pos.line_items[0].name == "COLD BREW BOTTLE"
    assert parsed_pos.line_items[0].quantity == 2
    assert parsed_pos.line_items[0].unit_price == 3.50
    assert parsed_pos.line_items[0].line_total == 7.00

    table_regions = [
        _region("APEX HARDWARE SUPPLY", 120, 30, 480, 60, 0.99),
        _region("USB-C CABLE 2M", 40, 160, 240, 185, 0.97),
        _region("2", 420, 160, 440, 185, 0.99),
        _region("$11.50", 500, 160, 580, 185, 0.99),
        _region("$23.00", 620, 160, 700, 185, 0.99),
        _region("TOTAL", 40, 250, 120, 278, 0.99),
        _region("$23.00", 620, 250, 700, 278, 0.99),
    ]
    parsed_tbl = ReceiptKIEParser().parse(table_regions)
    assert len(parsed_tbl.line_items) == 1
    assert parsed_tbl.line_items[0].name == "USB-C CABLE 2M"
    assert parsed_tbl.line_items[0].quantity == 2
    assert parsed_tbl.line_items[0].unit_price == 11.50
    assert parsed_tbl.line_items[0].line_total == 23.00


def test_kie_parser_vietnamese_japanese_and_cord_formats() -> None:
    vn_regions = [
        _region("PHUC LONG COFFEE", 120, 30, 460, 60, 0.99),
        _region("2x TRA DAO CAM SA", 40, 160, 260, 185, 0.97),
        _region("110.000 VND", 480, 160, 600, 185, 0.99),
        _region("THUE GTGT (8%)", 40, 220, 200, 245, 0.98),
        _region("8.800 VND", 490, 220, 600, 245, 0.99),
        _region("TONG CONG", 40, 280, 180, 308, 0.99),
        _region("118.800 VND", 480, 280, 600, 308, 0.99),
    ]
    vn = ReceiptKIEParser().parse(vn_regions)
    assert vn.currency == "VND"
    assert vn.tax.value == 8800.0
    assert vn.total.value == 118800.0
    assert VerificationEngine().verify(vn).status == "AUTO_APPROVED"

    jp_regions = [
        _region("SEVEN-ELEVEN SHIBUYA", 120, 30, 460, 60, 0.99),
        _region("2x SALMON ONIGIRI", 40, 160, 260, 185, 0.98),
        _region("￥320", 530, 160, 600, 185, 0.92),
        _region("消費税 TAX (10%)", 40, 220, 220, 245, 0.95),
        _region("￥32", 540, 220, 600, 245, 0.92),
        _region("合計 TOTAL", 40, 280, 180, 308, 0.98),
        _region("￥352", 530, 280, 600, 308, 0.95),
    ]
    jp = ReceiptKIEParser().parse(jp_regions)
    assert jp.currency == "JPY"
    assert jp.tax.value == 32.0
    assert jp.total.value == 352.0
    assert VerificationEngine().verify(jp).status == "AUTO_APPROVED"

    # Real CORD noisy OCR + bare IDR integer prices + payment stop-word
    cord_regions = [
        _region("J.STB PROMO", 40, 120, 220, 145, 0.93),
        _region("17500", 520, 120, 600, 145, 0.99),
        _region("Y.B.BAT", 40, 160, 200, 185, 0.95),
        _region("46000", 520, 160, 600, 185, 0.99),
        _region("SUSTSTAL", 40, 220, 180, 245, 0.88),
        _region("63500", 520, 220, 600, 245, 0.99),
        _region("TOTAL", 40, 270, 140, 295, 0.99),
        _region("63500", 520, 270, 600, 295, 0.99),
        _region("CASH", 40, 320, 140, 345, 0.99),
        _region("100000", 520, 320, 600, 345, 0.99),
    ]
    cord = ReceiptKIEParser().parse(cord_regions)
    assert len(cord.line_items) == 2
    assert cord.subtotal.value == 63500.0
    assert cord.total.value == 63500.0


def test_verification_auto_approves_consistent_high_confidence_receipt() -> None:
    receipt = ExtractedReceipt(
        merchant_name=FieldExtraction("TOKYO CAFE", 0.96, [10, 10, 200, 40]),
        date=FieldExtraction("2026-03-14", 0.95, [10, 50, 150, 75]),
        receipt_no=FieldExtraction("INV-1", 0.98, [200, 50, 300, 75]),
        currency="USD",
        line_items=[
            ParsedLineItem("LATTE", 2, 4.50, 9.00, 0.94, [10, 100, 300, 125]),
            ParsedLineItem("MUFFIN", 1, 3.00, 3.00, 0.92, [10, 130, 300, 155]),
        ],
        subtotal=FieldExtraction(12.00, 0.97),
        tax=FieldExtraction(1.20, 0.98),
        discount=FieldExtraction(0.0, 1.0),
        total=FieldExtraction(13.20, 0.99),
    )
    decision = VerificationEngine().verify(receipt)

    assert decision.status == "AUTO_APPROVED"
    assert decision.passed_confidence
    assert decision.passed_business_rules
    assert decision.flagged_fields == []
    assert decision.arithmetic.is_consistent


def test_verification_catches_arithmetic_mismatch_and_low_confidence() -> None:
    receipt = ExtractedReceipt(
        merchant_name=FieldExtraction("GRILL HOUSE", 0.95),
        date=FieldExtraction("2026-04-01", 0.94),
        receipt_no=FieldExtraction("INV-9", 0.95),
        currency="USD",
        line_items=[
            ParsedLineItem("STEAK", 1, 28.00, 28.00, 0.92),
            ParsedLineItem("SALAD", 1, 10.00, 10.00, 0.72),
        ],
        subtotal=FieldExtraction(38.00, 0.95),
        tax=FieldExtraction(3.80, 0.95),
        discount=FieldExtraction(0.0, 1.0),
        total=FieldExtraction(44.80, 0.96),
    )
    decision = VerificationEngine().verify(receipt)

    assert decision.status == "NEEDS_REVIEW"
    assert not decision.passed_confidence
    assert not decision.passed_business_rules
    assert "total" in decision.flagged_fields
    assert "line_items" in decision.flagged_fields
    assert decision.arithmetic.discrepancy == 3.0


def test_metrics_and_failure_taxonomy() -> None:
    assert compute_cer("TOKYO COFFEE", "TOKYO COFFEE") == 0.0
    assert compute_wer("ICED LATTE", "ICED TEA") == 0.5

    gt = [{"merchant_name": "CAFE", "date": "2026-03-14", "tax": 1.0, "total": 11.0, "line_items": [{"name": "LATTE", "line_total": 10.0}]}]
    p, r, f1 = compute_entity_f1(gt, gt)
    assert p == 1.0 and r == 1.0 and f1 == 1.0

    entries = [
        classify_failure("r1", 15.0, 25.0, False, 0.5, "NEEDS_REVIEW", "Blur"),
        classify_failure("r2", 300.0, 18.0, True, 0.5, "NEEDS_REVIEW", "Faded"),
        classify_failure("r3", 400.0, 35.0, False, -16.5, "NEEDS_REVIEW", "Skew"),
        classify_failure("r4", 500.0, 38.0, False, 0.2, "NEEDS_REVIEW", "Digit 0/8"),
    ]
    summary = summarize_failure_taxonomy(entries)
    assert len(summary) == 4
    assert all(row["count"] == 1 and row["percentage"] == 25.0 for row in summary)


def test_spatial_kie_feature_extractor_and_transformer() -> None:
    import torch

    from src.models.spatial_kie import (
        NUM_KIE_CLASSES,
        ROW_FEATURE_DIM,
        RowInput,
        SpatialLayoutKIE,
        extract_receipt_row_features,
    )

    rows = [
        RowInput("TOKYO COFFEE", [120, 30, 480, 60], []),
        RowInput("2x ICED LATTE $9.00", [40, 140, 580, 165], [9.0]),
        RowInput("TOTAL $9.00", [40, 240, 580, 270], [9.0]),
    ]
    feats = extract_receipt_row_features(rows, page_width=640, page_height=400)
    assert feats.shape == (3, ROW_FEATURE_DIM)

    model = SpatialLayoutKIE().eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(feats[None, :, :]))
    assert logits.shape == (1, 3, NUM_KIE_CLASSES)
