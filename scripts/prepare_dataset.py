"""Generate diverse multi-layout receipts/invoices and download real CORD v2 test samples.

Supported layouts:
  - standard      : Classic thermal receipt (QTYx ITEM ... $AMOUNT)
  - multiline_pos : 2-line POS format (Line 1: Item Name, Line 2: QTY x UNIT ... TOTAL)
  - table_4col    : 4-column retail table (ITEM | QTY | UNIT | TOTAL)
  - vn_receipt    : Vietnamese thermal receipt (VND thousand dots, Thuế GTGT, Tổng cộng)
  - jp_receipt    : Japanese Konbini/Izakaya receipt (JPY ¥, 小計, 消費税, 合計)
  - vat_invoice   : B2B VAT Invoice with bordered table & tax code (PNG & PDF)

Degradations:
  - clean, skewed, blur, shadow, math_mismatch, symbol_noise,
    perspective_3d (phone angled capture on dark desk), fold_crease, red_stamp

Usage:
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --download-cord --cord-limit 100
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas as pdf_canvas

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_receipts"
DEFAULT_CORD_DIR = PROJECT_ROOT / "data" / "cord_v2"


@dataclass(frozen=True)
class ReceiptSpec:
    receipt_id: str
    merchant_name: str
    address: str
    date: str
    receipt_no: str
    items: list[tuple[str, int, float]]  # (name, qty, unit_price)
    tax_rate: float
    discount: float = 0.0
    currency: str = "USD"
    layout: str = "standard"  # standard | multiline_pos | table_4col | vn_receipt | jp_receipt | vat_invoice
    degradation: str = "clean"
    skew_angle_deg: float = 0.0
    printed_total_override: float | None = None
    expected_status: str = "AUTO_APPROVED"
    notes: str = ""


SAMPLE_RECEIPT_SPECS: list[ReceiptSpec] = [
    # --- GROUP A: Standard Thermal Receipts (EN / USD) ---
    ReceiptSpec(
        receipt_id="sample_01_coffee_clean",
        merchant_name="TOKYO ROASTERY COFFEE",
        address="2-14-8 SHIBUYA, TOKYO",
        date="2026-03-14",
        receipt_no="INV-1001",
        items=[("ICED LATTE", 2, 4.50), ("MATCHA CROISSANT", 1, 3.75), ("COLD BREW", 1, 4.25)],
        tax_rate=0.10,
        notes="Clean standard thermal receipt.",
    ),
    ReceiptSpec(
        receipt_id="sample_02_bakery_clean",
        merchant_name="ARTISAN BREAD HOUSE",
        address="45 NGUYEN HUE, HCMC",
        date="2026-03-15",
        receipt_no="INV-1002",
        items=[("SOURDOUGH LOAF", 1, 6.50), ("BUTTER BRIOCHE", 2, 3.20), ("ESPRESSO SHOT", 1, 2.50)],
        tax_rate=0.08,
        notes="Clean bakery receipt.",
    ),
    ReceiptSpec(
        receipt_id="sample_03_mart_clean",
        merchant_name="GREENLEAF FRESH MART",
        address="108 LE LOI, DA NANG",
        date="2026-03-16",
        receipt_no="INV-1003",
        items=[
            ("ORGANIC MILK 1L", 2, 3.40),
            ("FREE RANGE EGGS", 1, 4.80),
            ("AVOCADO PACK", 1, 5.20),
            ("GREEK YOGURT", 2, 2.90),
        ],
        tax_rate=0.05,
        notes="Supermarket receipt with 4 items.",
    ),
    ReceiptSpec(
        receipt_id="sample_04_bistro_clean",
        merchant_name="SAKURA RAMEN BISTRO",
        address="1-9-3 SHINJUKU, TOKYO",
        date="2026-03-17",
        receipt_no="INV-1004",
        items=[("TONKOTSU RAMEN", 2, 12.50), ("PORK GYOZA 6PC", 1, 6.00), ("GREEN TEA", 2, 2.50)],
        tax_rate=0.10,
        notes="Restaurant dining receipt.",
    ),
    ReceiptSpec(
        receipt_id="sample_05_pharmacy_clean",
        merchant_name="METRO CARE PHARMACY",
        address="88 HAI BA TRUNG, HANOI",
        date="2026-03-18",
        receipt_no="INV-1005",
        items=[("VITAMIN C 1000MG", 1, 9.50), ("HAND SANITIZER", 2, 3.25), ("FACIAL TISSUES", 1, 2.00)],
        tax_rate=0.08,
        notes="Pharmacy receipt.",
    ),
    ReceiptSpec(
        receipt_id="sample_06_books_discount",
        merchant_name="KINOKUNIYA BOOKSTORE",
        address="3-17-7 SHINJUKU, TOKYO",
        date="2026-03-19",
        receipt_no="INV-1006",
        items=[("DEEP LEARNING BOOK", 1, 42.00), ("NOTEBOOK A5 GRID", 2, 4.50), ("GEL PEN BLACK", 3, 1.80)],
        tax_rate=0.10,
        discount=2.40,
        notes="Bookstore receipt with loyalty discount.",
    ),
    # --- GROUP B: Multi-Line POS Receipts (Item Name on line 1, Qty x Unit ... Total on line 2) ---
    ReceiptSpec(
        receipt_id="sample_07_pos_multiline_clean",
        merchant_name="CIRCLE EDGE MART",
        address="240 PASTEUR, DIST 3, HCMC",
        date="2026-03-20",
        receipt_no="POS-2041",
        items=[
            ("COLD BREW BOTTLE 350ML", 2, 3.50),
            ("TERIYAKI CHICKEN ONIGIRI", 3, 2.20),
            ("SPARKLING LEMON WATER", 1, 1.80),
        ],
        tax_rate=0.10,
        layout="multiline_pos",
        notes="2-line POS format (name on row 1, qty x unit_price & line_total on row 2).",
    ),
    ReceiptSpec(
        receipt_id="sample_08_pos_multiline_discount",
        merchant_name="URBAN GROCER MARKET",
        address="5-12-4 ROPPONGI, TOKYO",
        date="2026-03-21",
        receipt_no="POS-2042",
        items=[
            ("IMPORTED OLIVE OIL 500ML", 1, 14.50),
            ("WHOLE WHEAT PASTA", 2, 3.25),
            ("PARMESAN CHEESE BLOCK", 1, 8.00),
        ],
        tax_rate=0.08,
        discount=2.00,
        layout="multiline_pos",
        notes="2-line POS supermarket receipt with promo discount.",
    ),
    ReceiptSpec(
        receipt_id="sample_09_pos_multiline_mismatch",
        merchant_name="EXPRESS CORNER POS",
        address="19 LE THANH TON, HCMC",
        date="2026-03-22",
        receipt_no="POS-2043",
        items=[
            ("ENERGY DRINK CAN", 3, 2.50),
            ("PROTEIN BAR CHOC", 2, 3.00),
        ],
        tax_rate=0.10,
        printed_total_override=16.85,  # True: 13.50 + 1.35 = 14.85 (off by +2.00)
        layout="multiline_pos",
        degradation="math_mismatch",
        expected_status="NEEDS_REVIEW",
        notes="2-line POS receipt with +$2.00 arithmetic error caught by business rules.",
    ),
    # --- GROUP C: 4-Column Table Receipts (ITEM | QTY | UNIT | TOTAL) ---
    ReceiptSpec(
        receipt_id="sample_10_table4col_clean",
        merchant_name="APEX HARDWARE SUPPLY",
        address="4-2-1 AKIHABARA, TOKYO",
        date="2026-03-23",
        receipt_no="TBL-3011",
        items=[
            ("USB-C CABLE 2M", 2, 11.50),
            ("HDMI ADAPTER 4K", 1, 18.00),
            ("THERMAL PASTE", 2, 6.50),
        ],
        tax_rate=0.10,
        layout="table_4col",
        notes="4-column structured table layout (ITEM | QTY | UNIT | TOTAL).",
    ),
    ReceiptSpec(
        receipt_id="sample_11_table4col_office",
        merchant_name="MUJI OFFICE DEPOT",
        address="7-1-1 GINZA, TOKYO",
        date="2026-03-24",
        receipt_no="TBL-3012",
        items=[
            ("DESK ORGANIZER", 1, 15.00),
            ("STICKY NOTES PACK", 3, 2.50),
            ("HIGHLIGHTER SET", 2, 4.25),
        ],
        tax_rate=0.10,
        layout="table_4col",
        notes="4-column retail table receipt.",
    ),
    # --- GROUP D: Vietnamese Receipts (VND thousand dots, Vietnamese labels) ---
    ReceiptSpec(
        receipt_id="sample_12_vn_cafe_clean",
        merchant_name="PHUC LONG COFFEE & TEA",
        address="42 NGO DUC KE, QUAN 1, HCM",
        date="2026-03-25",
        receipt_no="HD-8801",
        items=[
            ("TRA DAO CAM SA", 2, 55000.0),
            ("CA PHE SUA DA", 1, 39000.0),
            ("BANH TIRAMISU", 1, 45000.0),
        ],
        tax_rate=0.08,
        currency="VND",
        layout="vn_receipt",
        notes="Vietnamese cafe receipt with VND thousand-dot formatting and 8% VAT.",
    ),
    ReceiptSpec(
        receipt_id="sample_13_vn_mart_clean",
        merchant_name="WINMART SIEU THI TIEN LOI",
        address="120 TRAN PHU, HA NOI",
        date="2026-03-26",
        receipt_no="HD-8802",
        items=[
            ("SUA TUOI VINAMILK 1L", 2, 34000.0),
            ("TRUNG GA SACH 10Q", 1, 38000.0),
            ("BANH MI SANDWICH", 1, 24000.0),
        ],
        tax_rate=0.08,
        discount=10000.0,
        currency="VND",
        layout="vn_receipt",
        notes="Vietnamese supermarket receipt with VND currency, VAT, and discount.",
    ),
    ReceiptSpec(
        receipt_id="sample_14_vn_math_mismatch",
        merchant_name="COM TAM CALI EXPRESS",
        address="88 VO VAN TAN, QUAN 3, HCM",
        date="2026-03-27",
        receipt_no="HD-8803",
        items=[
            ("COM SUON BI CHA", 2, 65000.0),
            ("CANH KHO QUA", 1, 25000.0),
            ("TRA DA CHANH", 2, 15000.0),
        ],
        tax_rate=0.08,
        printed_total_override=215000.0,  # True: 185,000 + 14,800 = 199,800
        currency="VND",
        layout="vn_receipt",
        degradation="math_mismatch",
        expected_status="NEEDS_REVIEW",
        notes="Vietnamese receipt with VND arithmetic mismatch caught by verifier.",
    ),
    # --- GROUP E: Japanese Konbini / Dining Receipts (JPY ¥) ---
    ReceiptSpec(
        receipt_id="sample_15_jp_konbini_clean",
        merchant_name="SEVEN-ELEVEN SHIBUYA",
        address="TOKYO-TO SHIBUYA-KU 2-14",
        date="2026-03-28",
        receipt_no="JP-5011",
        items=[
            ("SALMON ONIGIRI", 2, 160.0),
            ("MATCHA LATTE PET", 1, 180.0),
            ("CHICKEN BENTO", 1, 580.0),
        ],
        tax_rate=0.10,
        currency="JPY",
        layout="jp_receipt",
        notes="Japanese convenience store receipt with JPY (¥) & bilingual labels.",
    ),
    ReceiptSpec(
        receipt_id="sample_16_jp_ramen_clean",
        merchant_name="ICHIRAN RAMEN SHINJUKU",
        address="TOKYO-TO SHINJUKU-KU 3-34",
        date="2026-03-29",
        receipt_no="JP-5012",
        items=[
            ("TONKOTSU RAMEN", 2, 980.0),
            ("EXTRA CHASHU", 1, 260.0),
            ("MATCHA PUDDING", 1, 380.0),
        ],
        tax_rate=0.10,
        currency="JPY",
        layout="jp_receipt",
        notes="Japanese restaurant receipt (JPY ¥, 合計/消費税).",
    ),
    # --- GROUP F: B2B VAT Invoice (Bordered Table) ---
    ReceiptSpec(
        receipt_id="sample_17_vat_b2b_invoice",
        merchant_name="TECHBRIDGE SOLUTIONS JSC",
        address="TOWER A, KEANGNAM, HANOI",
        date="2026-03-30",
        receipt_no="VAT-2026-091",
        items=[
            ("GPU SERVER RENTAL", 1, 320.00),
            ("EDGE CAMERA KIT", 2, 85.00),
            ("ON-PREMISE SETUP", 1, 110.00),
        ],
        tax_rate=0.10,
        layout="vat_invoice",
        notes="B2B VAT invoice with bordered table header and tax registration number.",
    ),
    # --- GROUP G: Real-World Camera Degradations (Skew, 3D Warp, Blur, Shadow, Fold, Stamp, Math) ---
    ReceiptSpec(
        receipt_id="sample_18_skewed_10deg",
        merchant_name="HARBOR COFFEE LAB",
        address="102 BACH DANG, DA NANG",
        date="2026-03-26",
        receipt_no="INV-1013",
        items=[("FLAT WHITE", 2, 4.20), ("BANANA BREAD", 1, 3.60)],
        tax_rate=0.10,
        degradation="skewed",
        skew_angle_deg=10.5,
        notes="Phone capture tilted +10.5 deg testing OpenCV deskew recovery.",
    ),
    ReceiptSpec(
        receipt_id="sample_19_skewed_17deg",
        merchant_name="SHIBUYA NOODLE BAR",
        address="2-21-1 SHIBUYA, TOKYO",
        date="2026-03-27",
        receipt_no="INV-1014",
        items=[("SHOYU RAMEN", 1, 11.00), ("CHICKEN KARAAGE", 1, 7.50), ("ICED OOLONG TEA", 1, 2.50)],
        tax_rate=0.10,
        degradation="skewed",
        skew_angle_deg=-16.5,
        expected_status="NEEDS_REVIEW",
        notes="Severely tilted receipt (-16.5 deg > 15 deg warning threshold).",
    ),
    ReceiptSpec(
        receipt_id="sample_20_perspective_3d_warp",
        merchant_name="SKYLINE ROASTERS",
        address="1-4-2 MARUNOUCHI, TOKYO",
        date="2026-03-31",
        receipt_no="INV-1021",
        items=[("POUR OVER V60", 1, 6.00), ("ALMOND CROISSANT", 2, 3.50), ("OAT LATTE", 1, 5.00)],
        tax_rate=0.10,
        degradation="perspective_3d",
        notes="3D perspective angled phone photo on dark desk surface.",
    ),
    ReceiptSpec(
        receipt_id="sample_21_fold_crease",
        merchant_name="SUNRISE CORNER DELI",
        address="204 LY TU TRONG, HCMC",
        date="2026-04-01",
        receipt_no="INV-1022",
        items=[("TURKEY CLUB WRAP", 1, 8.50), ("ORANGE JUICE", 1, 3.50), ("FRUIT SALAD CUP", 1, 4.00)],
        tax_rate=0.08,
        degradation="fold_crease",
        notes="Pocket-folded thermal receipt with horizontal crease shadow.",
    ),
    ReceiptSpec(
        receipt_id="sample_22_red_stamp_paid",
        merchant_name="KYOTO MATCHA HOUSE",
        address="19 PASTEUR, HCMC",
        date="2026-04-01",
        receipt_no="INV-1023",
        items=[("HOJICHA LATTE", 2, 4.80), ("MOCHI TRIO", 1, 5.40)],
        tax_rate=0.10,
        degradation="red_stamp",
        notes="Receipt with translucent red 'PAID' stamp over summary region.",
    ),
    ReceiptSpec(
        receipt_id="sample_23_blur_mild",
        merchant_name="CITY EXPRESS MARKET",
        address="33 PHAN CHU TRINH",
        date="2026-03-28",
        receipt_no="INV-1015",
        items=[("MINERAL WATER", 3, 1.50), ("CHICKEN SANDWICH", 1, 6.50), ("DARK CHOCOLATE", 1, 3.00)],
        tax_rate=0.08,
        degradation="blur",
        expected_status="NEEDS_REVIEW",
        notes="Out-of-focus / motion blur receipt triggering Laplacian blur alert.",
    ),
    ReceiptSpec(
        receipt_id="sample_24_blur_heavy",
        merchant_name="MIDNIGHT CONV STORE",
        address="9-4-2 ROPPONGI, TOKYO",
        date="2026-03-29",
        receipt_no="INV-1016",
        items=[("ONIGIRI SALMON", 2, 2.20), ("CANNED COFFEE", 1, 1.80), ("CUP NOODLES", 1, 2.80)],
        tax_rate=0.10,
        degradation="blur",
        expected_status="NEEDS_REVIEW",
        notes="Heavily blurred mobile capture (Motion/Focus Blur class).",
    ),
    ReceiptSpec(
        receipt_id="sample_25_shadow_lowcontrast",
        merchant_name="THERMAL EXPRESS CAFE",
        address="77 DIEN BIEN PHU, HCMC",
        date="2026-03-30",
        receipt_no="INV-1017",
        items=[("AMERICANO HOT", 2, 3.50), ("CHEESE DANISH", 1, 4.00)],
        tax_rate=0.10,
        degradation="shadow",
        expected_status="NEEDS_REVIEW",
        notes="Uneven lighting shadow + faded ink testing CLAHE illumination normalization.",
    ),
    ReceiptSpec(
        receipt_id="sample_26_faded_thermal",
        merchant_name="QUICKPRINT STATIONERY",
        address="15 LANG HA, HANOI",
        date="2026-03-31",
        receipt_no="INV-1018",
        items=[("A4 PAPER REAM", 1, 7.20), ("BALLPOINT BOX", 1, 5.80), ("STAPLER MINI", 1, 4.00)],
        tax_rate=0.08,
        degradation="shadow",
        expected_status="NEEDS_REVIEW",
        notes="Faded thermal receipt (Low Contrast / Shadow class).",
    ),
    ReceiptSpec(
        receipt_id="sample_27_math_mismatch",
        merchant_name="DOWNTOWN GRILL HOUSE",
        address="61 VO VAN TAN, HCMC",
        date="2026-04-01",
        receipt_no="INV-1019",
        items=[("RIBEYE STEAK", 1, 28.00), ("CAESAR SALAD", 1, 9.50), ("SPARKLING WATER", 2, 3.25)],
        tax_rate=0.10,
        printed_total_override=51.40,  # True: 44.00 + 4.40 = 48.40 (+3.00 discrepancy)
        degradation="math_mismatch",
        expected_status="NEEDS_REVIEW",
        notes="Arithmetic mismatch (+$3.00 overcharge) caught by cross-check rule.",
    ),
    ReceiptSpec(
        receipt_id="sample_28_symbol_confusion",
        merchant_name="METRO HARDWARE DEPOT",
        address="410 CACH MANG THANG 8",
        date="2026-04-02",
        receipt_no="INV-1020",
        items=[("LED BULB 10W", 2, 5.00), ("POWER STRIP 6M", 1, 14.00), ("AA BATTERY PACK", 1, 6.00)],
        tax_rate=0.10,
        printed_total_override=33.80,  # True: 33.00 (+0.80 digit confusion)
        degradation="symbol_noise",
        expected_status="NEEDS_REVIEW",
        notes="Thermal smudge & digit confusion caught by arithmetic cross-check.",
    ),
]


def _load_font(size: int, prefer_cjk: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cjk_fonts = [
        "C:/Windows/Fonts/msgothic.ttc",
        "C:/Windows/Fonts/YuGothM.ttc",
        "C:/Windows/Fonts/meiryo.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    mono_fonts = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/cour.ttf",
        "C:/Windows/Fonts/lucon.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ]
    candidates = (cjk_fonts + mono_fonts) if prefer_cjk else mono_fonts
    for font_path in candidates:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


def _format_money(amount: float, currency: str) -> str:
    if currency == "VND":
        return f"{int(round(amount)):,}".replace(",", ".") + " VND"
    if currency == "JPY":
        return f"¥{int(round(amount)):,}"
    return f"${amount:.2f}"


def _compute_amounts(spec: ReceiptSpec) -> dict[str, Any]:
    is_int_currency = spec.currency in {"VND", "JPY", "IDR"}
    line_items = []
    subtotal = 0.0
    for name, qty, unit_price in spec.items:
        line_total = round(qty * unit_price, 0 if is_int_currency else 2)
        subtotal += line_total
        line_items.append(
            {
                "name": name,
                "quantity": qty,
                "unit_price": round(unit_price, 0 if is_int_currency else 2),
                "line_total": line_total,
            }
        )
    subtotal = round(subtotal, 0 if is_int_currency else 2)
    tax = round(subtotal * spec.tax_rate, 0 if is_int_currency else 2)
    true_total = round(subtotal + tax - spec.discount, 0 if is_int_currency else 2)
    printed_total = (
        round(spec.printed_total_override, 0 if is_int_currency else 2)
        if spec.printed_total_override is not None
        else true_total
    )
    return {
        "line_items": line_items,
        "subtotal": subtotal,
        "tax": tax,
        "discount": round(spec.discount, 0 if is_int_currency else 2),
        "true_total": true_total,
        "printed_total": printed_total,
    }


def _apply_degradation(image_bgr: np.ndarray, spec: ReceiptSpec, rng: random.Random) -> np.ndarray:
    img = image_bgr.copy()
    h, w = img.shape[:2]

    np_rng = np.random.default_rng(abs(hash(spec.receipt_id)) % (2**32))
    grain = np_rng.normal(0, 2.2, img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + grain, 0, 255).astype(np.uint8)

    if spec.degradation == "skewed":
        angle = spec.skew_angle_deg or rng.choice([-12.0, 12.0])
        pad = 90
        canvas = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(215, 212, 206))
        ch, cw = canvas.shape[:2]
        rot_mat = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle, 1.0)
        img = cv2.warpAffine(
            canvas, rot_mat, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(215, 212, 206)
        )
    elif spec.degradation == "perspective_3d":
        # Simulate angled smartphone capture resting on a dark desk
        pad = 70
        canvas = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(52, 58, 66))
        ch, cw = canvas.shape[:2]
        src = np.float32([[pad, pad], [cw - pad, pad], [cw - pad, ch - pad], [pad, ch - pad]])
        dst = np.float32(
            [
                [pad + 34, pad + 18],
                [cw - pad - 18, pad + 4],
                [cw - pad + 10, ch - pad - 12],
                [pad - 12, ch - pad - 6],
            ]
        )
        mat = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(
            canvas, mat, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(52, 58, 66)
        )
    elif spec.degradation == "fold_crease":
        # Horizontal crease shadow band across middle of thermal paper
        y_fold = int(h * 0.48)
        y_grid = np.arange(h, dtype=np.float32)[:, None]
        crease = 1.0 - 0.24 * np.exp(-0.5 * ((y_grid - y_fold) / 14.0) ** 2)
        img = np.clip(img.astype(np.float32) * crease[..., None], 0, 255).astype(np.uint8)
    elif spec.degradation == "red_stamp":
        # Translucent red PAID stamp in lower-middle area
        overlay = img.copy()
        cx, cy = int(w * 0.56), int(h * 0.72)
        cv2.ellipse(overlay, (cx, cy), (95, 36), -12, 0, 360, (55, 55, 215), 3)
        cv2.putText(
            overlay, "PAID", (cx - 48, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (55, 55, 215), 3, cv2.LINE_AA
        )
        img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    elif spec.degradation == "blur":
        is_heavy = "heavy" in spec.receipt_id
        kernel_size = 11 if is_heavy else 7
        img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 3.0 if is_heavy else 1.8)
        if is_heavy:
            motion_k = np.zeros((9, 9), dtype=np.float32)
            motion_k[4, :] = 1.0 / 9.0
            img = cv2.filter2D(img, -1, motion_k)
    elif spec.degradation == "shadow":
        is_faded = "faded" in spec.receipt_id
        y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
        shadow_mask = 0.55 + 0.45 * np.sin(math.pi * x_grid / max(w, 1)) * np.cos(0.5 * math.pi * y_grid / max(h, 1))
        if is_faded:
            img = np.clip(img.astype(np.float32) * 0.42 + 128.0, 0, 255)
            shadow_mask = 0.72 + 0.25 * (x_grid / max(w, 1))
        img = np.clip(img.astype(np.float32) * shadow_mask[..., None], 0, 255).astype(np.uint8)
    elif spec.degradation == "symbol_noise":
        y_start = int(h * 0.68)
        img[y_start:h, :] = cv2.GaussianBlur(img[y_start:h, :], (3, 3), 0.9)

    return img


def render_receipt_image(spec: ReceiptSpec, output_path: Path, rng: random.Random) -> dict[str, Any]:
    """Render diverse receipt & invoice templates (standard, multiline POS, 4-col, VN, JP, VAT)."""
    amounts = _compute_amounts(spec)
    is_jp = spec.layout == "jp_receipt"
    is_vn = spec.layout == "vn_receipt"
    is_vat = spec.layout == "vat_invoice"

    width = 760 if spec.layout in {"table_4col", "vat_invoice"} else 660
    extra_rows = len(amounts["line_items"]) * (2 if spec.layout == "multiline_pos" else 1)
    height = max(620, 440 + extra_rows * 40 + (40 if spec.discount > 0 else 0))

    bg_color = (255, 255, 255) if is_vat else (248, 246, 240)
    pil_img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(pil_img)

    font_title = _load_font(28, prefer_cjk=is_jp)
    font_regular = _load_font(21, prefer_cjk=is_jp)
    font_small = _load_font(18, prefer_cjk=is_jp)
    font_total = _load_font(25, prefer_cjk=is_jp)

    ink = (24, 24, 28)
    muted_ink = (78, 80, 88)
    left = 44
    right = width - 44

    y = 42
    # Header
    title_w = draw.textbbox((0, 0), spec.merchant_name, font=font_title)[2]
    draw.text(((width - title_w) // 2, y), spec.merchant_name, fill=ink, font=font_title)
    y += 42

    addr_w = draw.textbbox((0, 0), spec.address, font=font_small)[2]
    draw.text(((width - addr_w) // 2, y), spec.address, fill=muted_ink, font=font_small)
    y += 34

    if is_vat:
        vat_hdr = "TAX INVOICE / MST: 0108923412"
        vh_w = draw.textbbox((0, 0), vat_hdr, font=font_small)[2]
        draw.text(((width - vh_w) // 2, y), vat_hdr, fill=ink, font=font_small)
        y += 34

    date_label = "NGAY" if is_vn else ("日付" if is_jp else "DATE")
    draw.text((left, y), f"{date_label}: {spec.date}", fill=ink, font=font_small)
    inv_txt = f"NO: {spec.receipt_no}"
    draw.text((right - draw.textbbox((0, 0), inv_txt, font=font_small)[2], y), inv_txt, fill=ink, font=font_small)
    y += 34

    divider = "-" * (52 if width > 700 else 44)
    draw.text((left, y), divider, fill=muted_ink, font=font_regular)
    y += 32

    # Body by layout type
    if spec.layout == "multiline_pos":
        draw.text((left, y), "ITEM DESCRIPTION", fill=muted_ink, font=font_small)
        hdr_r = "TOTAL"
        draw.text((right - draw.textbbox((0, 0), hdr_r, font=font_small)[2], y), hdr_r, fill=muted_ink, font=font_small)
        y += 32
        for item in amounts["line_items"]:
            draw.text((left, y), item["name"], fill=ink, font=font_regular)
            y += 30
            qty_line = f"  {item['quantity']} x {_format_money(item['unit_price'], spec.currency)}"
            amt_str = _format_money(item["line_total"], spec.currency)
            draw.text((left, y), qty_line, fill=muted_ink, font=font_small)
            draw.text((right - draw.textbbox((0, 0), amt_str, font=font_regular)[2], y - 2), amt_str, fill=ink, font=font_regular)
            y += 38
    elif spec.layout in {"table_4col", "vat_invoice"}:
        col_qty = width - 300
        col_unit = width - 210
        if is_vat:
            draw.rectangle([left - 8, y - 6, right + 8, y + 28], outline=(60, 65, 75), width=2)
        draw.text((left, y), "ITEM", fill=ink, font=font_small)
        draw.text((col_qty, y), "QTY", fill=ink, font=font_small)
        draw.text((col_unit, y), "UNIT", fill=ink, font=font_small)
        draw.text((right - draw.textbbox((0, 0), "TOTAL", font=font_small)[2], y), "TOTAL", fill=ink, font=font_small)
        y += 38
        for item in amounts["line_items"]:
            draw.text((left, y), item["name"], fill=ink, font=font_regular)
            draw.text((col_qty + 8, y), str(item["quantity"]), fill=ink, font=font_regular)
            draw.text((col_unit, y), _format_money(item["unit_price"], spec.currency), fill=ink, font=font_regular)
            amt_str = _format_money(item["line_total"], spec.currency)
            draw.text((right - draw.textbbox((0, 0), amt_str, font=font_regular)[2], y), amt_str, fill=ink, font=font_regular)
            y += 38
    else:
        # Standard, Vietnamese, or Japanese single-line layout
        hdr_l = "SL   TEN HANG" if is_vn else ("品名" if is_jp else "QTY  ITEM")
        hdr_r = "THANH TIEN" if is_vn else ("金額" if is_jp else "AMOUNT")
        draw.text((left, y), hdr_l, fill=muted_ink, font=font_small)
        draw.text((right - draw.textbbox((0, 0), hdr_r, font=font_small)[2], y), hdr_r, fill=muted_ink, font=font_small)
        y += 34
        for item in amounts["line_items"]:
            left_text = f"{item['quantity']}x {item['name']}"
            price_text = _format_money(item["line_total"], spec.currency)
            draw.text((left, y), left_text, fill=ink, font=font_regular)
            draw.text((right - draw.textbbox((0, 0), price_text, font=font_regular)[2], y), price_text, fill=ink, font=font_regular)
            y += 38

    draw.text((left, y), divider, fill=muted_ink, font=font_regular)
    y += 34

    sub_lbl = "TAM TINH" if is_vn else ("小計 SUBTOTAL" if is_jp else "SUBTOTAL")
    tax_lbl = (
        f"THUE GTGT ({int(round(spec.tax_rate * 100))}%)"
        if is_vn
        else (f"消費税 TAX ({int(round(spec.tax_rate * 100))}%)" if is_jp else f"TAX ({int(round(spec.tax_rate * 100))}%)")
    )
    disc_lbl = "GIAM GIA" if is_vn else ("割引 DISCOUNT" if is_jp else "DISCOUNT")
    tot_lbl = "TONG CONG" if is_vn else ("合計 TOTAL" if is_jp else "TOTAL")

    summary_rows: list[tuple[str, str]] = [
        (sub_lbl, _format_money(amounts["subtotal"], spec.currency)),
        (tax_lbl, _format_money(amounts["tax"], spec.currency)),
    ]
    if spec.discount > 0:
        summary_rows.append((disc_lbl, "-" + _format_money(amounts["discount"], spec.currency)))

    for label, value in summary_rows:
        draw.text((left, y), label, fill=ink, font=font_regular)
        draw.text((right - draw.textbbox((0, 0), value, font=font_regular)[2], y), value, fill=ink, font=font_regular)
        y += 36

    draw.text((left, y), "=" * (52 if width > 700 else 44), fill=ink, font=font_regular)
    y += 34

    total_str = _format_money(amounts["printed_total"], spec.currency)
    draw.text((left, y), tot_lbl, fill=ink, font=font_total)
    draw.text((right - draw.textbbox((0, 0), total_str, font=font_total)[2], y), total_str, fill=ink, font=font_total)
    y += 48

    footer = "CAM ON QUY KHACH!" if is_vn else ("ありがとうございました" if is_jp else "THANK YOU FOR YOUR PURCHASE!")
    draw.text(((width - draw.textbbox((0, 0), footer, font=font_small)[2]) // 2, y), footer, fill=muted_ink, font=font_small)

    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    img_bgr = _apply_degradation(img_bgr, spec, rng)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), img_bgr)

    return {
        "receipt_id": spec.receipt_id,
        "filename": output_path.name,
        "merchant_name": spec.merchant_name,
        "date": spec.date,
        "currency": spec.currency,
        "layout": spec.layout,
        "line_items": amounts["line_items"],
        "subtotal": amounts["subtotal"],
        "tax": amounts["tax"],
        "discount": amounts["discount"],
        "total": amounts["printed_total"],
        "true_total": amounts["true_total"],
        "degradation": spec.degradation,
        "skew_angle_deg": spec.skew_angle_deg,
        "expected_status": spec.expected_status,
        "notes": spec.notes,
    }


def generate_sample_pdf_invoice(output_path: Path) -> dict[str, Any]:
    """Generate a clean multi-item PDF invoice to verify PDF ingestion via pypdfium2."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = pdf_canvas.Canvas(str(output_path), pagesize=A4)
    _, page_h = A4

    c.setFont("Courier-Bold", 18)
    c.drawString(72, page_h - 80, "CLOUD EDGE HARDWARE INC.")
    c.setFont("Courier", 12)
    c.drawString(72, page_h - 105, "2-8-1 MARUNOUCHI, CHIYODA, TOKYO")
    c.drawString(72, page_h - 135, "DATE: 2026-04-03")
    c.drawString(340, page_h - 135, "NO: PDF-2026-001")
    c.drawString(72, page_h - 160, "-" * 54)

    items = [
        {"name": "JETSON ORIN NANO KIT", "quantity": 1, "unit_price": 249.00, "line_total": 249.00},
        {"name": "NVME SSD 512GB", "quantity": 2, "unit_price": 45.50, "line_total": 91.00},
        {"name": "USB CAMERA 1080P", "quantity": 1, "unit_price": 32.00, "line_total": 32.00},
    ]

    y = page_h - 190
    c.setFont("Courier-Bold", 12)
    c.drawString(72, y, "QTY  ITEM")
    c.drawRightString(460, y, "AMOUNT")
    y -= 28

    c.setFont("Courier", 12)
    for item in items:
        c.drawString(72, y, f"{item['quantity']}x {item['name']}")
        c.drawRightString(460, y, f"${item['line_total']:.2f}")
        y -= 26

    c.drawString(72, y - 6, "-" * 54)
    y -= 34
    subtotal, tax, total = 372.00, 37.20, 409.20
    c.drawString(72, y, "SUBTOTAL")
    c.drawRightString(460, y, f"${subtotal:.2f}")
    y -= 24
    c.drawString(72, y, "TAX (10%)")
    c.drawRightString(460, y, f"${tax:.2f}")
    y -= 28
    c.setFont("Courier-Bold", 14)
    c.drawString(72, y, "TOTAL")
    c.drawRightString(460, y, f"${total:.2f}")
    c.showPage()
    c.save()

    return {
        "receipt_id": "sample_29_pdf_invoice",
        "filename": output_path.name,
        "merchant_name": "CLOUD EDGE HARDWARE INC.",
        "date": "2026-04-03",
        "currency": "USD",
        "layout": "pdf_invoice",
        "line_items": items,
        "subtotal": subtotal,
        "tax": tax,
        "discount": 0.0,
        "total": total,
        "true_total": total,
        "degradation": "clean",
        "skew_angle_deg": 0.0,
        "expected_status": "AUTO_APPROVED",
        "notes": "PDF invoice rendered via pypdfium2 at 200 DPI.",
    }


def _parse_cord_number(raw: Any) -> float | None:
    """Parse Indonesian/international receipt numbers in CORD v2 (e.g. '25,000', '25.000', 'Rp 15,000')."""
    if raw is None:
        return None
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    # Keep digits, dots, commas, minus
    cleaned = re.sub(r"[^0-9.,-]", "", text)
    if not cleaned:
        return None
    # Handle Indonesian thousand separators like "25.000" or "1.250.000" or "25,000"
    if re.match(r"^-?\d{1,3}([.,]\d{3})+$", cleaned):
        cleaned = cleaned.replace(".", "").replace(",", "")
    else:
        cleaned = cleaned.replace(",", "")
    try:
        return round(abs(float(cleaned)), 2)
    except ValueError:
        return None


def download_cord_subset(output_dir: Path = DEFAULT_CORD_DIR, limit: int = 100) -> list[dict[str, Any]]:
    """Download real photographed receipts from HuggingFace naver-clova-ix/cord-v2 test split."""
    from itertools import islice

    from datasets import load_dataset

    output_dir.mkdir(parents=True, exist_ok=True)
    # streaming=True fetches only the test parquet shard instead of all 2GB train shards
    dataset = load_dataset("naver-clova-ix/cord-v2", split="test", streaming=True)
    records: list[dict[str, Any]] = []

    for idx, row in enumerate(islice(dataset, limit)):
        if (idx + 1) % 25 == 0 or idx == 0:
            print(f"[CORD v2] Streaming sample {idx + 1}/{limit}...", flush=True)
        img = row["image"].convert("RGB")
        filename = f"cord_test_{idx:04d}.png"
        img.save(output_dir / filename)

        gt_raw = json.loads(row["ground_truth"]).get("gt_parse", {})
        menu = gt_raw.get("menu", [])
        if isinstance(menu, dict):
            menu = [menu]

        parsed_items = []
        for entry in menu:
            if not isinstance(entry, dict):
                continue
            price_val = _parse_cord_number(entry.get("price"))
            if price_val is None or price_val <= 0:
                continue
            cnt_val = _parse_cord_number(entry.get("cnt"))
            qty = max(1, int(cnt_val)) if (cnt_val and cnt_val <= 50) else 1
            nm = entry.get("nm", "ITEM")
            if isinstance(nm, list):
                nm = " ".join(str(x) for x in nm)
            parsed_items.append(
                {
                    "name": str(nm).strip() or "ITEM",
                    "quantity": qty,
                    "unit_price": round(price_val / qty, 2),
                    "line_total": price_val,
                }
            )

        sub_block = gt_raw.get("sub_total") or {}
        if isinstance(sub_block, list):
            sub_block = sub_block[0] if sub_block else {}
        tot_block = gt_raw.get("total") or {}
        if isinstance(tot_block, list):
            tot_block = tot_block[0] if tot_block else {}

        subtotal_val = _parse_cord_number(sub_block.get("subtotal_price"))
        tax_val = (_parse_cord_number(sub_block.get("tax_price")) or 0.0) + (
            _parse_cord_number(sub_block.get("service_price")) or 0.0
        )
        discount_val = _parse_cord_number(sub_block.get("discount_price")) or 0.0
        total_val = _parse_cord_number(tot_block.get("total_price"))
        if total_val is None and parsed_items:
            total_val = round(sum(i["line_total"] for i in parsed_items) + tax_val - discount_val, 2)

        records.append(
            {
                "receipt_id": f"cord_test_{idx:04d}",
                "filename": filename,
                "merchant_name": None,  # CORD v2 annotations do not label store header name
                "date": None,
                "currency": "IDR",
                "layout": "cord_real",
                "line_items": parsed_items,
                "subtotal": subtotal_val,
                "tax": round(tax_val, 2),
                "discount": round(discount_val, 2),
                "total": total_val,
                "true_total": total_val,
                "degradation": "cord_real",
                "skew_angle_deg": 0.0,
                "expected_status": "AUTO_APPROVED",
                "notes": "Real photographed receipt from CORD v2 test split.",
            }
        )

    gt_path = output_dir / "ground_truth.json"
    gt_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def generate_sample_dataset(output_dir: Path = DEFAULT_SAMPLE_DIR) -> list[dict[str, Any]]:
    """Generate all 29 diverse multi-layout sample receipts + PDF invoice + ground_truth.json."""
    rng = random.Random(42)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Clean legacy sample PNGs/PDFs so directory matches updated specs cleanly
    for old in list(output_dir.glob("sample_*.png")) + list(output_dir.glob("sample_*.pdf")):
        old.unlink(missing_ok=True)

    ground_truth: list[dict[str, Any]] = []
    for spec in SAMPLE_RECEIPT_SPECS:
        img_path = output_dir / f"{spec.receipt_id}.png"
        record = render_receipt_image(spec, img_path, rng)
        ground_truth.append(record)

    pdf_record = generate_sample_pdf_invoice(output_dir / "sample_29_pdf_invoice.pdf")
    ground_truth.append(pdf_record)

    # Also copy 3 representative real CORD receipts into sample_receipts if data/cord_v2 exists
    if (DEFAULT_CORD_DIR / "ground_truth.json").exists():
        import shutil

        cord_gt = json.loads((DEFAULT_CORD_DIR / "ground_truth.json").read_text(encoding="utf-8"))
        # Pick 3 clean multi-item real CORD receipts for 1-click Web Demo
        picked = [r for r in cord_gt if len(r.get("line_items", [])) >= 2 and r.get("total")][:3]
        for idx, rec in enumerate(picked, start=30):
            src_img = DEFAULT_CORD_DIR / rec["filename"]
            if src_img.exists():
                dst_name = f"sample_{idx:02d}_real_cord_{rec['receipt_id']}.png"
                shutil.copy2(src_img, output_dir / dst_name)
                copied = dict(rec)
                copied["receipt_id"] = f"sample_{idx:02d}_real_cord"
                copied["filename"] = dst_name
                copied["merchant_name"] = f"Real CORD Photo ({rec['receipt_id']})"
                copied["notes"] = f"Real photographed store receipt from CORD v2 ({rec['receipt_id']})."
                ground_truth.append(copied)

    gt_file = output_dir / "ground_truth.json"
    gt_file.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    return ground_truth


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DocVerify-Edge multi-layout & CORD v2 datasets.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SAMPLE_DIR)
    parser.add_argument("--cord-dir", type=Path, default=DEFAULT_CORD_DIR)
    parser.add_argument("--download-cord", action="store_true", help="Download real CORD v2 test receipts.")
    parser.add_argument("--cord-limit", type=int, default=100, help="Number of CORD v2 test receipts to download.")
    args = parser.parse_args()

    if args.download_cord:
        cord_records = download_cord_subset(args.cord_dir, limit=args.cord_limit)
        print(f"Downloaded {len(cord_records)} real CORD v2 test receipts into {args.cord_dir}")

    records = generate_sample_dataset(args.output_dir)
    print(f"Generated {len(records)} multi-layout sample documents in {args.output_dir}")


if __name__ == "__main__":
    main()
