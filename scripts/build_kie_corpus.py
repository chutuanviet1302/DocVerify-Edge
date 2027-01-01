"""Build unified ~5,000-document 2D-Layout KIE training corpus (train.jsonl & val.jsonl).

Combines three complementary sources (ZERO leakage with CORD v2 test split):
  1. Official CORD v2 train (800) + validation (100) real photographed receipts via
     columnar Parquet HTTP Range reads of `ground_truth` (valid_line 2D boxes & labels).
  2. HuggingFace `mychen76/invoices-and-receipts_ocr_v1` (~2,043 real B2B invoices & receipts).
  3. Diverse Multi-Layout Synthetic Generator (2,100 documents covering Standard EN,
     2-Line POS, 4-Column Table, Vietnamese VND, Japanese JPY, VAT B2B, and noisy IDR).

Usage:
    python scripts/build_kie_corpus.py
"""

from __future__ import annotations

import ast
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import fsspec
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.spatial_kie import LABEL_TO_ID

DEFAULT_CORPUS_DIR = PROJECT_ROOT / "data" / "kie_corpus"

CORD_TRAIN_PARQUETS = [
    f"https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/refs%2Fconvert%2Fparquet/default/train/{i:04d}.parquet"
    for i in range(4)
]
CORD_VAL_PARQUET = (
    "https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet"
)
HF_INVOICES_TRAIN_PARQUET = (
    "https://huggingface.co/datasets/mychen76/invoices-and-receipts_ocr_v1/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
HF_INVOICES_VAL_PARQUET = (
    "https://huggingface.co/datasets/mychen76/invoices-and-receipts_ocr_v1/resolve/refs%2Fconvert%2Fparquet/default/valid/0000.parquet"
)

OCR_CONFUSIONS = {"O": "0", "0": "O", "I": "1", "L": "1", "S": "5", "B": "8", "A": "4", "T": "I"}


def _corrupt_ocr_text(text: str, rng: random.Random, prob: float = 0.08) -> str:
    chars = list(text)
    for i, ch in enumerate(chars):
        up = ch.upper()
        if up in OCR_CONFUSIONS and rng.random() < prob:
            chars[i] = OCR_CONFUSIONS[up]
    return "".join(chars)


def _group_words_to_rows(
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group word-level dicts {text, bbox, category} into horizontal visual rows."""
    if not items:
        return []
    sorted_items = sorted(items, key=lambda w: (0.5 * (w["bbox"][1] + w["bbox"][3]), w["bbox"][0]))
    rows: list[list[dict[str, Any]]] = []
    row_ys: list[float] = []

    for w in sorted_items:
        x1, y1, x2, y2 = w["bbox"]
        cy = 0.5 * (y1 + y2)
        h = max(1, y2 - y1)
        placed = False
        for r_idx, row in enumerate(rows):
            avg_h = sum(max(1, it["bbox"][3] - it["bbox"][1]) for it in row) / len(row)
            tol = max(10.0, 0.56 * max(avg_h, h))
            if abs(cy - row_ys[r_idx]) <= tol:
                row.append(w)
                row_ys[r_idx] = sum(0.5 * (it["bbox"][1] + it["bbox"][3]) for it in row) / len(row)
                placed = True
                break
        if not placed:
            rows.append([w])
            row_ys.append(cy)

    grouped: list[dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda it: it["bbox"][0])
        text = " ".join(it["text"].strip() for it in row if it["text"].strip())
        if not text:
            continue
        bbox = [
            min(it["bbox"][0] for it in row),
            min(it["bbox"][1] for it in row),
            max(it["bbox"][2] for it in row),
            max(it["bbox"][3] for it in row),
        ]
        cats = [it["category"] for it in row]
        grouped.append({"text": text, "bbox": bbox, "categories": cats})
    grouped.sort(key=lambda r: 0.5 * (r["bbox"][1] + r["bbox"][3]))
    return grouped


def _map_cord_row_label(categories: list[str]) -> str:
    """Map CORD v2 word-level categories present on a visual row to our 11-class schema."""
    cat_set = set(categories)

    # Priority order: payment -> total -> subtotal -> tax/service -> discount -> items -> other
    if any(
        c in cat_set
        for c in ("total.cashprice", "total.changeprice", "total.creditcardprice", "total.emoneyprice")
    ):
        return "PAYMENT_IGNORE"
    if "total.total_price" in cat_set:
        return "TOTAL"
    if "sub_total.subtotal_price" in cat_set:
        return "SUBTOTAL"
    if any(
        c in cat_set
        for c in ("sub_total.tax_price", "sub_total.service_price", "sub_total.othersvc_price")
    ):
        return "TAX_SERVICE"
    if any(c in cat_set for c in ("sub_total.discount_price", "menu.discountprice")):
        return "DISCOUNT"

    has_item_name = any(c in cat_set for c in ("menu.nm", "menu.sub_nm"))
    has_item_price = any(c in cat_set for c in ("menu.price", "menu.sub_price", "menu.unitprice"))
    has_item_cnt = any(c in cat_set for c in ("menu.cnt", "menu.sub_cnt"))

    if has_item_name and has_item_price:
        return "ITEM_LINE"
    if has_item_name and not has_item_price:
        return "ITEM_NAME_CONT"
    if has_item_price or has_item_cnt:
        return "ITEM_PRICE_CONT"
    return "OTHER"


def load_cord_split_documents(urls: list[str], split_label: str) -> list[dict[str, Any]]:
    """Stream ONLY `ground_truth` column from CORD v2 Parquet shards via HTTP Range requests."""
    docs: list[dict[str, Any]] = []
    for shard_idx, url in enumerate(urls):
        print(f"[CORD {split_label}] Reading metadata column from shard {shard_idx + 1}/{len(urls)}...", flush=True)
        with fsspec.open(url, "rb") as f:
            table = pq.read_table(f, columns=["ground_truth"])
        for row_idx in range(table.num_rows):
            gt = json.loads(table["ground_truth"][row_idx].as_py())
            meta_size = gt.get("meta", {}).get("image_size", {})
            img_w = float(meta_size.get("width", 800))
            img_h = float(meta_size.get("height", 1200))

            word_items: list[dict[str, Any]] = []
            for line in gt.get("valid_line") or []:
                category = str(line.get("category", "other"))
                for w in line.get("words") or []:
                    txt = str(w.get("text", "")).strip()
                    quad = w.get("quad") or {}
                    if not txt or "x1" not in quad:
                        continue
                    xs = [int(quad.get(k, 0)) for k in ("x1", "x2", "x3", "x4")]
                    ys = [int(quad.get(k, 0)) for k in ("y1", "y2", "y3", "y4")]
                    word_items.append(
                        {
                            "text": txt,
                            "bbox": [min(xs), min(ys), max(xs), max(ys)],
                            "category": category,
                        }
                    )

            rows = _group_words_to_rows(word_items)
            if len(rows) < 2:
                continue

            labeled_rows = [
                {
                    "text": r["text"],
                    "bbox": r["bbox"],
                    "label": _map_cord_row_label(r["categories"]),
                }
                for r in rows
            ]
            docs.append(
                {
                    "doc_id": f"cord_{split_label}_{shard_idx}_{row_idx}",
                    "source": f"cord_{split_label}",
                    "page_width": img_w,
                    "page_height": img_h,
                    "rows": labeled_rows,
                }
            )
    return docs


def _safe_parse_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            val = ast.literal_eval(raw)
            return val if isinstance(val, dict) else {}
        except Exception:
            return {}


def _safe_parse_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        val = json.loads(raw)
        return val if isinstance(val, list) else []
    except json.JSONDecodeError:
        try:
            val = ast.literal_eval(raw)
            return val if isinstance(val, list) else []
        except Exception:
            return []


def _normalize_alnum(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def load_hf_invoices_documents(url: str, split_label: str, limit: int = 2050) -> list[dict[str, Any]]:
    """Read real B2B invoices & receipts from mychen76/invoices-and-receipts_ocr_v1."""
    print(f"[HF Invoices {split_label}] Reading OCR + JSON columns...", flush=True)
    with fsspec.open(url, "rb") as f:
        table = pq.read_table(f, columns=["id", "parsed_data", "raw_data"])

    docs: list[dict[str, Any]] = []
    n_rows = min(table.num_rows, limit)
    for idx in range(n_rows):
        parsed_outer = _safe_parse_dict(table["parsed_data"][idx].as_py())
        parsed = _safe_parse_dict(parsed_outer.get("json"))
        raw_outer = _safe_parse_dict(table["raw_data"][idx].as_py())
        words = _safe_parse_list(raw_outer.get("ocr_words"))
        boxes = _safe_parse_list(raw_outer.get("ocr_boxes"))

        if not words or len(words) < 5:
            continue

        # Build bounding boxes (use provided ocr_boxes if aligned, otherwise clean vertical layout)
        word_items: list[dict[str, Any]] = []
        has_valid_boxes = len(boxes) == len(words)
        for wi, wtxt in enumerate(words):
            txt = str(wtxt).strip()
            if not txt:
                continue
            if has_valid_boxes:
                b = boxes[wi]
                if isinstance(b, list) and len(b) == 4 and isinstance(b[0], int | float):
                    bbox = [int(b[0]), int(b[1]), int(b[2]), int(b[3])]
                elif isinstance(b, list) and len(b) >= 4 and isinstance(b[0], list):
                    xs = [int(pt[0]) for pt in b]
                    ys = [int(pt[1]) for pt in b]
                    bbox = [min(xs), min(ys), max(xs), max(ys)]
                else:
                    bbox = [40, 40 + wi * 28, 560, 62 + wi * 28]
            else:
                bbox = [40, 40 + wi * 28, 560, 62 + wi * 28]
            word_items.append({"text": txt, "bbox": bbox, "category": "other"})

        rows = _group_words_to_rows(word_items)
        if len(rows) < 4:
            continue

        header = parsed.get("header") or {}
        items = parsed.get("items") or []
        summary = parsed.get("summary") or {}

        seller_norm = _normalize_alnum(str(header.get("seller", "")))[:20]
        date_str = str(header.get("invoice_date", "")).strip()
        item_descs = [_normalize_alnum(str(it.get("item_desc", "")))[:16] for it in items if isinstance(it, dict)]
        tot_gross = str(summary.get("total_gross_worth", "")).replace(" ", "")
        tot_net = str(summary.get("total_net_worth", "")).replace(" ", "")
        tot_vat = str(summary.get("total_vat", "")).replace(" ", "")

        labeled_rows: list[dict[str, Any]] = []
        merchant_labeled = False
        for r_i, r in enumerate(rows):
            txt = r["text"]
            up = txt.upper()
            norm = _normalize_alnum(txt)
            label = "OTHER"

            if not merchant_labeled and seller_norm and len(norm) >= 5 and norm[:12] in seller_norm:
                label = "MERCHANT"
                merchant_labeled = True
            elif date_str and date_str in txt:
                label = "DATE_META"
            elif tot_gross and tot_gross in txt.replace(" ", "") and ("TOTAL" in up or "GROSS" in up or r_i >= len(rows) - 3):
                label = "TOTAL"
            elif tot_net and tot_net in txt.replace(" ", "") and ("SUBTOTAL" in up or "NET" in up or "SUMMARY" in up):
                label = "SUBTOTAL"
            elif tot_vat and tot_vat in txt.replace(" ", "") and ("VAT" in up or "TAX" in up):
                label = "TAX_SERVICE"
            elif any(d and len(d) >= 6 and d[:10] in norm for d in item_descs):
                label = "ITEM_LINE" if re.search(r"\d+[.,]\d{2}", txt) else "ITEM_NAME_CONT"
            elif "TOTAL" in up and "SUBTOTAL" not in up and re.search(r"\d+[.,]\d{2}", txt):
                label = "TOTAL"
            elif "SUBTOTAL" in up and re.search(r"\d+[.,]\d{2}", txt):
                label = "SUBTOTAL"
            elif ("VAT" in up or "TAX" in up) and "TAX ID" not in up and re.search(r"\d+[.,]\d{2}", txt):
                label = "TAX_SERVICE"

            labeled_rows.append({"text": txt, "bbox": r["bbox"], "label": label})

        max_x = float(max(r["bbox"][2] for r in labeled_rows))
        max_y = float(max(r["bbox"][3] for r in labeled_rows))
        docs.append(
            {
                "doc_id": f"hfinv_{split_label}_{idx}",
                "source": f"hf_invoices_{split_label}",
                "page_width": max(max_x, 1.0),
                "page_height": max(max_y, 1.0),
                "rows": labeled_rows,
            }
        )
    return docs


def generate_synthetic_multilayout_docs(count: int = 2100, seed: int = 42) -> list[dict[str, Any]]:
    """Generate 2,100 diverse 2D-layout receipts across EN, VN, JP, ID, POS 2-line, 4-col, and VAT."""
    rng = random.Random(seed)
    merchants = {
        "en": ["TOKYO ROASTERY COFFEE", "ARTISAN BREAD HOUSE", "GREENLEAF MART", "APEX HARDWARE", "URBAN GROCER"],
        "vn": ["PHUC LONG COFFEE", "WINMART TIEN LOI", "HIGHLANDS COFFEE", "COM TAM CALI", "BACH HOA XANH"],
        "jp": ["SEVEN-ELEVEN SHIBUYA", "FAMILYMART SHINJUKU", "LAWSON GINZA", "ICHIRAN RAMEN", "MUJI TOKYO"],
        "id": ["KOPI KENANGAN", "BAKMI GM", "HOKBEN EXPRESS", "J.CO DONUTS", "STARBUCKS JAKARTA"],
    }
    item_pools = {
        "en": ["ICED LATTE", "MATCHA CROISSANT", "COLD BREW", "ORGANIC MILK", "USB-C CABLE", "RIBEYE STEAK", "SALAD BOWL"],
        "vn": ["TRA DAO CAM SA", "CA PHE SUA DA", "BANH MI THIT", "SUA TUOI 1L", "COM SUON BI CHA", "TRA SEN VANG"],
        "jp": ["SALMON ONIGIRI", "MATCHA LATTE PET", "CHICKEN BENTO", "TONKOTSU RAMEN", "GYOZA 6PC", "OOLONG TEA"],
        "id": ["NASI GORENG", "ES KOPI SUSU", "AYAM BAKAR", "DONAT GULA", "MIE AYAM BAKSO", "TEH BOTOL", "J.STB PROMO"],
    }
    layouts = ("standard", "multiline_pos", "table_4col", "vn_receipt", "jp_receipt", "cord_idr", "vat_invoice")

    docs: list[dict[str, Any]] = []
    for idx in range(count):
        layout = layouts[idx % len(layouts)]
        lang = (
            "vn"
            if layout == "vn_receipt"
            else ("jp" if layout == "jp_receipt" else ("id" if layout == "cord_idr" else "en"))
        )
        page_w = 760.0 if layout in {"table_4col", "vat_invoice"} else 660.0
        rows: list[dict[str, Any]] = []
        y = 40

        def add_row(
            text: str,
            label: str,
            x1: int = 40,
            x2: int | None = None,
            h: int = 26,
            _idx: int = idx,
            _rows: list[dict[str, Any]] = rows,
            _page_w: float = page_w,
        ) -> None:
            nonlocal y
            # Random small OCR jitter + occasional noise on 20% of synthetic docs
            if _idx % 5 == 0 and label in {"SUBTOTAL", "TAX_SERVICE", "DISCOUNT", "TOTAL", "ITEM_LINE"}:
                text = _corrupt_ocr_text(text, rng, prob=0.06)
            jx = rng.randint(-4, 4)
            jy = rng.randint(-2, 2)
            _rows.append(
                {
                    "text": text,
                    "bbox": [max(0, x1 + jx), max(0, y + jy), int((x2 or (_page_w - 40)) + jx), int(y + h + jy)],
                    "label": label,
                }
            )
            y += h + rng.randint(8, 16)

        add_row(rng.choice(merchants[lang]), "MERCHANT", x1=140, x2=int(page_w - 140), h=32)
        if rng.random() < 0.7:
            add_row(f"{rng.randint(1, 250)} MAIN STREET DIST {rng.randint(1, 9)}", "OTHER", x1=160, x2=int(page_w - 160), h=20)
        date_str = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        date_lbl = "NGAY" if lang == "vn" else ("日付" if lang == "jp" else "DATE")
        add_row(f"{date_lbl}: {date_str}   NO: INV-{1000 + idx}", "DATE_META", h=22)

        if layout in {"table_4col", "vat_invoice"}:
            add_row("ITEM   QTY   UNIT   TOTAL", "OTHER", h=22)

        def fmt(val: float, _lang: str = lang) -> str:
            if _lang == "vn":
                return f"{int(round(val)):,}".replace(",", ".") + (" VND" if rng.random() < 0.7 else "d")
            if _lang == "jp":
                sym = rng.choice(["¥", "￥"])
                return f"{sym}{int(round(val)):,}"
            if _lang == "id":
                style = rng.choice(["comma", "dot", "plain"])
                iv = int(round(val))
                if style == "comma":
                    return f"{iv:,}"
                if style == "dot":
                    return f"{iv:,}".replace(",", ".")
                return str(iv)
            return f"${val:.2f}"

        num_items = rng.randint(2, 6)
        subtotal = 0.0
        for _ in range(num_items):
            name = rng.choice(item_pools[lang])
            qty = rng.randint(1, 4)
            if lang == "vn":
                unit = float(rng.choice([15000, 25000, 35000, 45000, 55000, 65000]))
            elif lang == "id":
                unit = float(rng.choice([11000, 15000, 17500, 22000, 28000, 35000, 46000]))
            elif lang == "jp":
                unit = float(rng.choice([160, 180, 260, 380, 580, 880, 980]))
            else:
                unit = round(rng.uniform(2.0, 35.0), 2)
            line_tot = round(qty * unit, 0 if lang in {"vn", "jp", "id"} else 2)
            subtotal += line_tot

            if layout == "multiline_pos":
                add_row(name, "ITEM_NAME_CONT", x2=int(page_w * 0.65))
                add_row(f"{qty} x {fmt(unit)}   {fmt(line_tot)}", "ITEM_PRICE_CONT")
            elif layout in {"table_4col", "vat_invoice"}:
                add_row(f"{name}   {qty}   {fmt(unit)}   {fmt(line_tot)}", "ITEM_LINE")
            else:
                prefix = f"{qty}x " if rng.random() < 0.7 else f"{qty} "
                add_row(f"{prefix}{name}   {fmt(line_tot)}", "ITEM_LINE")

        tax_rate = rng.choice([0.0, 0.05, 0.08, 0.10])
        tax_val = round(subtotal * tax_rate, 0 if lang in {"vn", "jp", "id"} else 2)
        disc_val = (
            round(subtotal * 0.1, 0 if lang in {"vn", "jp", "id"} else 2)
            if rng.random() < 0.28
            else 0.0
        )
        total_val = round(subtotal + tax_val - disc_val, 0 if lang in {"vn", "jp", "id"} else 2)

        if rng.random() < 0.8:
            sub_kw = (
                "TAM TINH"
                if lang == "vn"
                else ("小計 SUBTOTAL" if lang == "jp" else rng.choice(["SUBTOTAL", "SUB TOTAL", "SUBTL"]))
            )
            add_row(f"{sub_kw}   {fmt(subtotal)}", "SUBTOTAL")

        if tax_val > 0:
            tax_kw = (
                "THUE GTGT (8%)"
                if lang == "vn"
                else (
                    "消費税 TAX (10%)"
                    if lang == "jp"
                    else (rng.choice(["PB1 10%", "PPN", "TAX 10%", "SERVICE"]) if lang == "id" else "TAX (10%)")
                )
            )
            add_row(f"{tax_kw}   {fmt(tax_val)}", "TAX_SERVICE")

        if disc_val > 0:
            disc_kw = (
                "GIAM GIA"
                if lang == "vn"
                else ("割引 DISCOUNT" if lang == "jp" else rng.choice(["DISCOUNT", "DISC", "DISKON"]))
            )
            add_row(f"{disc_kw}   -{fmt(disc_val)}", "DISCOUNT")

        tot_kw = (
            "TONG CONG"
            if lang == "vn"
            else ("合計 TOTAL" if lang == "jp" else rng.choice(["TOTAL", "GRAND TOTAL", "AMOUNT DUE"]))
        )
        add_row(f"{tot_kw}   {fmt(total_val)}", "TOTAL", h=30)

        if rng.random() < 0.55:
            cash_val = total_val + (10000 if lang in {"vn", "id"} else (500 if lang == "jp" else 5.0))
            pay_kw = "TIEN MAT" if lang == "vn" else ("お預り CASH" if lang == "jp" else rng.choice(["CASH", "TUNAI", "DEBIT"]))
            chg_kw = "TIEN THUA" if lang == "vn" else ("お釣り CHANGE" if lang == "jp" else rng.choice(["CHANGE", "KEMBALI"]))
            add_row(f"{pay_kw}   {fmt(cash_val)}", "PAYMENT_IGNORE")
            add_row(f"{chg_kw}   {fmt(cash_val - total_val)}", "PAYMENT_IGNORE")

        add_row("THANK YOU!", "OTHER", x1=180, x2=int(page_w - 180), h=20)
        docs.append(
            {
                "doc_id": f"synth_{layout}_{idx:04d}",
                "source": f"synthetic_{layout}",
                "page_width": page_w,
                "page_height": float(y + 40),
                "rows": rows,
            }
        )
    return docs


def augment_cord_train(cord_docs: list[dict[str, Any]], seed: int = 123) -> list[dict[str, Any]]:
    """Create 1x realistic OCR-noise + bbox-jitter augmented copy of CORD train receipts."""
    rng = random.Random(seed)
    augmented: list[dict[str, Any]] = []
    for doc in cord_docs:
        new_rows = []
        for r in doc["rows"]:
            x1, y1, x2, y2 = r["bbox"]
            jx = rng.randint(-6, 6)
            jy = rng.randint(-4, 4)
            new_rows.append(
                {
                    "text": _corrupt_ocr_text(r["text"], rng, prob=0.07),
                    "bbox": [max(0, x1 + jx), max(0, y1 + jy), max(1, x2 + jx), max(1, y2 + jy)],
                    "label": r["label"],
                }
            )
        augmented.append(
            {
                "doc_id": f"{doc['doc_id']}_aug",
                "source": "cord_train_aug",
                "page_width": doc["page_width"],
                "page_height": doc["page_height"],
                "rows": new_rows,
            }
        )
    return augmented


def _write_jsonl(path: Path, docs: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for doc in docs:
            # Verify all labels are valid
            valid_rows = [r for r in doc["rows"] if r["label"] in LABEL_TO_ID]
            if valid_rows:
                rec = dict(doc)
                rec["rows"] = valid_rows
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    DEFAULT_CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    cord_train = load_cord_split_documents(CORD_TRAIN_PARQUETS, "train")
    cord_val = load_cord_split_documents([CORD_VAL_PARQUET], "val")
    cord_train_aug = augment_cord_train(cord_train)

    hf_inv_train = load_hf_invoices_documents(HF_INVOICES_TRAIN_PARQUET, "train", limit=2050)
    hf_inv_val = load_hf_invoices_documents(HF_INVOICES_VAL_PARQUET, "val", limit=150)

    synth_all = generate_synthetic_multilayout_docs(count=2100, seed=42)
    synth_train = synth_all[:1950]
    synth_val = synth_all[1950:]

    train_docs = cord_train + cord_train_aug + hf_inv_train + synth_train
    val_docs = cord_val + hf_inv_val + synth_val

    rng = random.Random(42)
    rng.shuffle(train_docs)

    _write_jsonl(DEFAULT_CORPUS_DIR / "train.jsonl", train_docs)
    _write_jsonl(DEFAULT_CORPUS_DIR / "val.jsonl", val_docs)
    _write_jsonl(DEFAULT_CORPUS_DIR / "val_cord_only.jsonl", cord_val)

    total_train_rows = sum(len(d["rows"]) for d in train_docs)
    total_val_rows = sum(len(d["rows"]) for d in val_docs)
    summary = {
        "total_documents": len(train_docs) + len(val_docs),
        "train_documents": len(train_docs),
        "val_documents": len(val_docs),
        "train_rows": total_train_rows,
        "val_rows": total_val_rows,
        "breakdown": {
            "cord_v2_train_real": len(cord_train),
            "cord_v2_train_ocr_aug": len(cord_train_aug),
            "cord_v2_val_real": len(cord_val),
            "hf_invoices_train_real": len(hf_inv_train),
            "hf_invoices_val_real": len(hf_inv_val),
            "synthetic_multilayout_train": len(synth_train),
            "synthetic_multilayout_val": len(synth_val),
        },
    }
    (DEFAULT_CORPUS_DIR / "corpus_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
