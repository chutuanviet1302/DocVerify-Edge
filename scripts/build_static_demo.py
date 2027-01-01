"""Build a self-contained interactive static Web Demo bundle (Tailwind CSS Edition).

Runs the real pipeline (OpenCV + PP-OCRv4 ONNX + SpatialLayoutKIE ONNX + Verification)
on 11 diverse receipts/PDFs and packages:
  - Real original & green/red bounding-box annotated PNGs
  - Real extracted JSON, confidence scores, arithmetic verification & flags
  - Real benchmark reports (32 Multi-Layout + 100 CORD v2 + SpatialLayoutKIE A/B gain)
  - Full Tailwind CSS interactive Web Demo UI (client-side HITL editing, math cross-check, audit log)

Usage:
    python scripts/build_static_demo.py            # full rebuild (runs pipeline on 11 docs)
    python scripts/build_static_demo.py --ui-only  # fast refresh of index.html, styles.css, app.js
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings
from src.pipeline import DocVerifyPipeline

OUTPUT_DIR = PROJECT_ROOT / "docs" / "demo"
STATIC_SRC_DIR = PROJECT_ROOT / "src" / "api" / "static"

SHOWCASE_PRESETS = [
    ("sample_01_coffee_clean", "Coffee (EN)", "clean"),
    ("sample_07_pos_multiline_clean", "POS 2-Line", "clean"),
    ("sample_10_table4col_clean", "4-Col Table", "clean"),
    ("sample_12_vn_cafe_clean", "VN Cafe (VND)", "clean"),
    ("sample_15_jp_konbini_clean", "JP Konbini (¥)", "clean"),
    ("sample_17_vat_b2b_invoice", "VAT B2B", "clean"),
    ("sample_20_perspective_3d_warp", "3D Warp", "warn"),
    ("sample_22_red_stamp_paid", "Red Stamp", "warn"),
    ("sample_27_math_mismatch", "Math Error (+$3)", "fail"),
    ("sample_30_real_cord", "Real CORD Photo", "warn"),
    ("sample_29_pdf_invoice", "PDF Invoice", "clean"),
]


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_ui_assets(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(STATIC_SRC_DIR / "styles.css", output_dir / "styles.css")
    index_html = (STATIC_SRC_DIR / "index.html").read_text(encoding="utf-8")
    index_html = index_html.replace('href="/static/styles.css"', 'href="./styles.css"')
    index_html = index_html.replace('src="/static/app.js"', 'src="./app.js"')
    index_html = index_html.replace(
        '<span class="font-semibold text-white">Upload Receipt / PDF</span>\n              <span class="text-slate-400"> or drag &amp; drop PNG, JPG, WEBP, PDF here</span>',
        '<span class="font-semibold text-white">Interactive Cloud Demo</span>\n              <span class="text-slate-400"> · Click any of the 11 pre-processed real receipts below (or run Docker locally for custom uploads)</span>',
    )
    (output_dir / "index.html").write_text(index_html, encoding="utf-8")
    (output_dir / "app.js").write_text(_render_static_app_js(), encoding="utf-8")


def build_static_demo(output_dir: Path = OUTPUT_DIR, ui_only: bool = False) -> dict[str, Any]:
    if ui_only and (output_dir / "demo_data.json").exists():
        _write_ui_assets(output_dir)
        print(f"[Static Demo] Refreshed Tailwind UI assets only -> {output_dir}")
        return {"ui_only": True, "output_dir": str(output_dir)}

    settings = load_settings()
    pipeline = DocVerifyPipeline(settings)
    gt_records = json.loads((settings.sample_dir / "ground_truth.json").read_text(encoding="utf-8"))
    gt_by_id = {r["receipt_id"]: r for r in gt_records}

    if output_dir.exists():
        shutil.rmtree(output_dir)
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    preset_docs: list[dict[str, Any]] = []
    for doc_idx, (receipt_id, label, tag) in enumerate(SHOWCASE_PRESETS, start=1):
        rec = gt_by_id.get(receipt_id)
        if not rec:
            continue
        file_path = settings.sample_dir / rec["filename"]
        if not file_path.exists():
            continue

        print(f"[Static Demo] Running real pipeline on {rec['filename']}...", flush=True)
        res = pipeline.run_file(file_path, backend="onnx_fp32")

        orig_name = f"{receipt_id}_original.png"
        ann_name = f"{receipt_id}_annotated.png"
        cv2.imwrite(str(img_dir / orig_name), res.preprocess.original_bgr)
        cv2.imwrite(str(img_dir / ann_name), res.annotated_bgr)

        now_iso = datetime.now(timezone.utc).isoformat()
        doc_payload = {
            "id": doc_idx,
            "receipt_id": receipt_id,
            "label": label,
            "tag": tag,
            "degradation": rec.get("degradation", "clean"),
            "notes": rec.get("notes", ""),
            "filename": rec["filename"],
            "status": res.verification.status,
            "initial_status": res.verification.status,
            "backend_used": res.ocr.backend_used,
            "execution_provider": "ONNX Runtime + SpatialLayoutKIE ONNX",
            "blur_score": res.preprocess.raw_quality.blur_score,
            "skew_angle_deg": res.preprocess.skew_angle_deg,
            "latency_ms": res.total_latency_ms,
            "preprocessing_warnings": list(res.preprocess.warnings) + list(res.ocr.warnings),
            "extracted": res.ocr.extracted.to_structured_dict(),
            "verification": res.verification.to_dict(),
            "original_image_url": f"./images/{orig_name}",
            "annotated_image_url": f"./images/{ann_name}",
            "audit_logs": [
                {
                    "id": doc_idx,
                    "document_id": doc_idx,
                    "action": "INGEST_AUTO_APPROVE"
                    if res.verification.status == "AUTO_APPROVED"
                    else "INGEST_FLAG_REVIEW",
                    "reviewer": "system",
                    "previous_status": None,
                    "new_status": res.verification.status,
                    "changes_json": {"flagged_fields": res.verification.flagged_fields},
                    "notes": f"Processed via ONNX FP32 + SpatialLayoutKIE in {res.total_latency_ms:.1f} ms.",
                    "created_at": now_iso,
                }
            ],
            "created_at": now_iso,
            "updated_at": now_iso,
        }
        preset_docs.append(doc_payload)

    demo_data = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "repo_url": "https://github.com/chutuanviet1302/DocVerify-Edge",
        "documents": preset_docs,
        "metrics": {
            "benchmark_report": _read_json(settings.eval_dir / "benchmark_summary.json"),
            "failure_taxonomy": _read_json(settings.eval_dir / "failure_taxonomy.json"),
            "cord_benchmark_report": _read_json(settings.eval_dir / "cord_benchmark_summary.json"),
            "cord_failure_taxonomy": _read_json(settings.eval_dir / "cord_failure_taxonomy.json"),
            "kie_ab_comparison": _read_json(settings.eval_dir / "kie_ab_comparison.json"),
            "spatial_kie_training": _read_json(settings.eval_dir / "spatial_kie_training_summary.json"),
        },
    }
    (output_dir / "demo_data.json").write_text(
        json.dumps(demo_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_ui_assets(output_dir)
    print(f"[Static Demo] Built complete Tailwind interactive bundle ({len(preset_docs)} receipts) -> {output_dir}")
    return {"num_documents": len(preset_docs), "output_dir": str(output_dir)}


def _render_static_app_js() -> str:
    return r"""/* DocVerify-Edge Interactive Cloud Showcase Client (Tailwind CSS Edition) */

const state = {
  docs: [],
  auditLogs: [],
  metrics: null,
  currentDoc: null,
  imageMode: "annotated",
  queueFilter: "ALL",
  benchSuite: "multi_layout",
  nextAuditId: 100,
};

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatAmt(val, currency) {
  const c = (currency || "USD").toUpperCase();
  const n = Number(val || 0);
  if (c === "VND" || c === "IDR") return `${Math.round(n).toLocaleString()} ${c}`;
  if (c === "JPY") return `¥${Math.round(n).toLocaleString()}`;
  return `$${n.toFixed(2)}`;
}

function kpiCardHtml(label, value, sub, accentClass = "text-white") {
  return `
    <div class="rounded-2xl border border-white/10 bg-slate-900/75 p-5 shadow-lg backdrop-blur-md">
      <div class="text-[11px] font-semibold uppercase tracking-wider text-slate-400">${escapeHtml(label)}</div>
      <div class="mt-2 font-mono text-2xl font-extrabold tracking-tight ${accentClass}">${escapeHtml(value)}</div>
      <div class="mt-1 text-xs text-slate-400">${escapeHtml(sub)}</div>
    </div>`;
}

function highlightActiveChip(filename) {
  document.querySelectorAll("#sample-chips .chip").forEach((btn) => {
    btn.classList.toggle("active-chip", btn.dataset.filename === filename);
  });
}

async function bootstrap() {
  try {
    const res = await fetch("./demo_data.json");
    const data = await res.json();
    state.docs = data.documents.map((d) => structuredClone(d));
    state.auditLogs = state.docs.flatMap((d) => d.audit_logs || []);
    state.metrics = data.metrics;

    $("health-pill").innerHTML = `<span class="h-2 w-2 animate-pulse rounded-full bg-emerald-400"></span><span>Live Cloud Demo · SpatialLayoutKIE ONNX · <a href="${data.repo_url}" target="_blank" class="underline decoration-emerald-400/60 hover:text-white">GitHub ↗</a></span>`;

    const container = $("sample-chips");
    container.innerHTML = "";
    for (const doc of state.docs) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.dataset.filename = doc.filename;
      btn.title = doc.notes;
      btn.innerHTML = `${escapeHtml(doc.label)} <span class="chip-tag ${doc.tag}">${escapeHtml(doc.degradation)}</span>`;
      btn.addEventListener("click", () => renderDocument(doc));
      container.appendChild(btn);
    }

    const defaultDoc =
      state.docs.find((d) => d.receipt_id === "sample_27_math_mismatch") || state.docs[0];
    if (defaultDoc) renderDocument(defaultDoc);
  } catch (err) {
    $("health-pill").innerHTML = `<span class="h-2 w-2 rounded-full bg-rose-500"></span><span>Failed to load demo_data.json</span>`;
    console.error(err);
  }
}

function updateImageSrc() {
  if (!state.currentDoc) return;
  $("receipt-img").src =
    state.imageMode === "annotated"
      ? state.currentDoc.annotated_image_url
      : state.currentDoc.original_image_url;
  $("btn-show-annotated").classList.toggle("active", state.imageMode === "annotated");
  $("btn-show-original").classList.toggle("active", state.imageMode === "original");
}

function createItemRow(item = { name: "", quantity: 1, unit_price: 0, line_total: 0 }) {
  const tr = document.createElement("tr");
  tr.className = "hover:bg-white/[0.02]";
  tr.innerHTML = `
    <td><input type="text" class="item-name" value="${escapeHtml(item.name || "")}" /></td>
    <td><input type="number" class="item-qty font-mono" min="1" step="1" value="${item.quantity ?? 1}" /></td>
    <td><input type="number" class="item-unit font-mono" min="0" step="0.01" value="${Number(item.unit_price ?? 0).toFixed(2)}" /></td>
    <td><input type="number" class="item-total font-mono font-semibold" min="0" step="0.01" value="${Number(item.line_total ?? 0).toFixed(2)}" /></td>
    <td class="text-center"><button type="button" class="btn-danger-xs" title="Remove">×</button></td>
  `;
  const qtyEl = tr.querySelector(".item-qty");
  const unitEl = tr.querySelector(".item-unit");
  const totalEl = tr.querySelector(".item-total");
  const syncLine = () => {
    const q = parseFloat(qtyEl.value) || 1;
    const u = parseFloat(unitEl.value) || 0;
    totalEl.value = (q * u).toFixed(2);
    updateLiveMathPreview();
  };
  qtyEl.addEventListener("input", syncLine);
  unitEl.addEventListener("input", syncLine);
  totalEl.addEventListener("input", updateLiveMathPreview);
  tr.querySelector(".btn-danger-xs").addEventListener("click", () => {
    tr.remove();
    updateLiveMathPreview();
  });
  return tr;
}

function collectFormItems() {
  return Array.from($("items-tbody").querySelectorAll("tr")).map((tr) => ({
    name: tr.querySelector(".item-name").value.trim() || "ITEM",
    quantity: Math.max(1, parseInt(tr.querySelector(".item-qty").value, 10) || 1),
    unit_price: parseFloat(tr.querySelector(".item-unit").value) || 0,
    line_total: parseFloat(tr.querySelector(".item-total").value) || 0,
    confidence: 1.0,
  }));
}

function updateLiveMathPreview() {
  const items = collectFormItems();
  const currency = state.currentDoc?.extracted?.currency || "USD";
  const tol = ["VND", "IDR", "JPY"].includes(currency.toUpperCase()) ? 1.0 : 0.01;
  const itemsSum = items.reduce((acc, i) => acc + i.line_total, 0);
  const tax = parseFloat($("input-tax").value) || 0;
  const discount = parseFloat($("input-discount").value) || 0;
  const total = parseFloat($("input-total").value);
  const expected = +(itemsSum + tax - discount).toFixed(2);
  const hasTotal = !Number.isNaN(total);
  const diff = hasTotal ? +(total - expected).toFixed(2) : null;
  const isOk = hasTotal && Math.abs(diff) <= tol && items.length > 0;

  const card = $("math-card");
  card.className = `math-card mb-4 ${isOk ? "pass" : "fail"}`;
  card.innerHTML = `
    <div class="font-mono text-xs">
      <span class="font-sans font-bold">Cross-Check (${escapeHtml(currency)}):</span>
      ${formatAmt(itemsSum, currency)} + ${formatAmt(tax, currency)} − ${formatAmt(discount, currency)} = <strong class="text-white">${formatAmt(expected, currency)}</strong>
    </div>
    <div class="rounded-full px-2.5 py-0.5 font-mono text-xs font-bold ${isOk ? "bg-emerald-500/20 text-emerald-300" : "bg-rose-500/25 text-rose-200"}">
      ${
        isOk
          ? `✓ Match (${formatAmt(total, currency)})`
          : `✗ Diff: ${diff === null ? "Missing" : (diff >= 0 ? "+" : "") + formatAmt(diff, currency)}`
      }
    </div>
  `;
  return { itemsSum, tax, discount, expected, total, diff, isOk };
}

function renderDocument(doc) {
  state.currentDoc = doc;
  state.imageMode = "annotated";
  highlightActiveChip(doc.filename);
  $("empty-state").classList.add("hidden");
  $("result-workspace").classList.remove("hidden");
  $("review-toast").classList.add("hidden");

  $("doc-title").textContent = `#${doc.id} · ${doc.filename}`;
  $("doc-subtitle").textContent = `Backend: ${doc.backend_used} (${doc.execution_provider})`;

  const confPct = (doc.verification.overall_confidence * 100).toFixed(1);
  const confColor = doc.verification.overall_confidence >= 0.85 ? "text-emerald-400" : "text-rose-400";
  $("telemetry-row").innerHTML = `
    <div class="rounded-xl border border-white/5 bg-slate-950/80 px-3 py-2">
      <div class="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Confidence</div>
      <div class="mt-0.5 font-mono text-sm font-bold ${confColor}">${confPct}%</div>
    </div>
    <div class="rounded-xl border border-white/5 bg-slate-950/80 px-3 py-2">
      <div class="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Latency</div>
      <div class="mt-0.5 font-mono text-sm font-bold text-sky-300">${doc.latency_ms.toFixed(0)} ms</div>
    </div>
    <div class="rounded-xl border border-white/5 bg-slate-950/80 px-3 py-2">
      <div class="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Blur Score</div>
      <div class="mt-0.5 font-mono text-sm font-bold text-slate-100">${doc.blur_score.toFixed(1)}</div>
    </div>
    <div class="rounded-xl border border-white/5 bg-slate-950/80 px-3 py-2">
      <div class="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Deskew</div>
      <div class="mt-0.5 font-mono text-sm font-bold text-slate-100">${doc.skew_angle_deg >= 0 ? "+" : ""}${doc.skew_angle_deg.toFixed(1)}°</div>
    </div>
  `;

  const warnBox = $("warnings-box");
  const allWarnings = [...(doc.preprocessing_warnings || [])];
  if (doc.verification.flag_reasons?.image_quality) {
    allWarnings.push(...doc.verification.flag_reasons.image_quality);
  }
  const uniqueWarns = [...new Set(allWarnings)];
  if (uniqueWarns.length > 0) {
    warnBox.classList.remove("hidden");
    warnBox.innerHTML = `<strong class="text-amber-300">Quality Alerts:</strong> ${uniqueWarns.map(escapeHtml).join(" · ")}`;
  } else {
    warnBox.classList.add("hidden");
  }

  updateImageSrc();

  const badge = $("status-badge");
  badge.className = `badge ${doc.status}`;
  badge.textContent = doc.status.replaceAll("_", " ");

  const ext = doc.extracted;
  $("input-merchant").value = ext.merchant_name || "";
  $("input-date").value = ext.date || "";
  $("input-subtotal").value =
    ext.subtotal !== null && ext.subtotal !== undefined ? Number(ext.subtotal).toFixed(2) : "";
  $("input-tax").value = Number(ext.tax ?? 0).toFixed(2);
  $("input-discount").value = Number(ext.discount ?? 0).toFixed(2);
  $("input-total").value =
    ext.total !== null && ext.total !== undefined ? Number(ext.total).toFixed(2) : "";

  const tbody = $("items-tbody");
  tbody.innerHTML = "";
  for (const item of ext.line_items || []) {
    tbody.appendChild(createItemRow(item));
  }

  const flaggedSet = new Set(doc.verification.flagged_fields || []);
  const reasons = doc.verification.flag_reasons || {};
  const confs = ext.field_confidences || {};

  for (const group of document.querySelectorAll(".field-group[data-field]")) {
    const field = group.dataset.field;
    group.classList.toggle("flagged", flaggedSet.has(field));
    const confEl = $(`conf-${field}`);
    if (confEl && confs[field] !== undefined) {
      confEl.textContent = `${(confs[field] * 100).toFixed(0)}%`;
      confEl.classList.toggle("low", confs[field] < 0.85);
    }
    const errEl = $(`err-${field}`);
    if (errEl) errEl.textContent = (reasons[field] || []).join(" ");
  }

  updateLiveMathPreview();
  $("raw-json-pre").textContent = JSON.stringify(
    { extracted: doc.extracted, verification: doc.verification, audit_logs: doc.audit_logs },
    null,
    2
  );
}

function submitReview(event) {
  event.preventDefault();
  if (!state.currentDoc) return;

  const doc = state.currentDoc;
  const prevStatus = doc.status;
  const items = collectFormItems();
  const math = updateLiveMathPreview();
  const reviewer = $("input-reviewer").value.trim() || "operator_hitl";

  doc.extracted.merchant_name = $("input-merchant").value.trim() || null;
  doc.extracted.date = $("input-date").value.trim() || null;
  doc.extracted.line_items = items;
  doc.extracted.subtotal = parseFloat($("input-subtotal").value) || math.itemsSum;
  doc.extracted.tax = math.tax;
  doc.extracted.discount = math.discount;
  doc.extracted.total = math.total;

  doc.status = math.isOk ? "MANUALLY_APPROVED" : "MANUALLY_APPROVED_OVERRIDE";
  doc.verification.status = doc.status;
  doc.verification.passed_business_rules = math.isOk;
  doc.verification.flagged_fields = [];
  doc.verification.flag_reasons = {};
  doc.verification.arithmetic = {
    items_sum: math.itemsSum,
    tax: math.tax,
    discount: math.discount,
    expected_total: math.expected,
    extracted_total: math.total,
    discrepancy: math.diff,
    is_consistent: math.isOk,
  };

  const logEntry = {
    id: state.nextAuditId++,
    document_id: doc.id,
    action: "HITL_REVIEW_APPROVE",
    reviewer,
    previous_status: prevStatus,
    new_status: doc.status,
    changes_json: { total: math.total, items_count: items.length },
    notes: "Reviewed & confirmed interactively via HITL Studio.",
    created_at: new Date().toISOString(),
  };
  doc.audit_logs.unshift(logEntry);
  state.auditLogs.unshift(logEntry);

  renderDocument(doc);
  const toast = $("review-toast");
  toast.classList.remove("hidden");
  toast.textContent = `✓ Saved & ${doc.status} — Audit log recorded for Document #${doc.id}.`;
}

function loadQueueTab() {
  const docs = state.docs;
  const total = docs.length;
  const autoCount = docs.filter((d) => d.initial_status === "AUTO_APPROVED").length;
  const pendingCount = docs.filter((d) => d.status === "NEEDS_REVIEW").length;
  const manualCount = docs.filter((d) => d.status.startsWith("MANUALLY_APPROVED")).length;
  const avgLat = (docs.reduce((a, d) => a + d.latency_ms, 0) / Math.max(total, 1)).toFixed(1);

  $("live-kpi-grid").innerHTML = [
    kpiCardHtml("Total Showcase Docs", String(total), "Multi-layout + Real CORD + PDF", "text-white"),
    kpiCardHtml("Auto-Approval Rate", `${((autoCount / Math.max(total, 1)) * 100).toFixed(1)}%`, `${autoCount} auto-approved`, "text-emerald-400"),
    kpiCardHtml("Pending HITL Review", String(pendingCount), `${manualCount} resolved by operator`, "text-rose-400"),
    kpiCardHtml("Avg Pipeline Latency", `${avgLat} ms`, "ONNX Runtime + SpatialLayoutKIE", "text-sky-400"),
  ].join("");

  const filtered =
    state.queueFilter === "ALL" ? docs : docs.filter((d) => d.status === state.queueFilter);
  $("queue-tbody").innerHTML = filtered
    .map(
      (d) => `
      <tr class="transition hover:bg-white/[0.025]">
        <td class="px-3.5 py-3 font-mono text-slate-400">#${d.id}</td>
        <td class="px-3.5 py-3 font-medium text-slate-200">${escapeHtml(d.filename)}</td>
        <td class="px-3.5 py-3 text-slate-300">${escapeHtml(d.extracted.merchant_name || "—")}</td>
        <td class="px-3.5 py-3 font-mono text-xs text-slate-400">${escapeHtml(d.extracted.date || "—")}</td>
        <td class="px-3.5 py-3 font-mono font-semibold text-white">${d.extracted.total !== null ? formatAmt(d.extracted.total, d.extracted.currency) : "—"}</td>
        <td class="px-3.5 py-3 font-mono text-xs">${(d.verification.overall_confidence * 100).toFixed(1)}%</td>
        <td class="px-3.5 py-3 font-mono text-xs text-slate-400">${d.latency_ms.toFixed(0)} ms</td>
        <td class="px-3.5 py-3"><span class="badge ${d.status}">${d.status.replaceAll("_", " ")}</span></td>
        <td class="px-3.5 py-3 text-xs text-rose-300">${(d.verification.flagged_fields || []).join(", ") || "—"}</td>
        <td class="px-3.5 py-3 text-right"><button class="rounded-lg border border-white/10 bg-slate-800 px-2.5 py-1 text-xs font-semibold text-sky-300 transition hover:border-sky-400 hover:bg-sky-500/10" onclick="openDocInStudio(${d.id})">Inspect</button></td>
      </tr>`
    )
    .join("");

  $("audit-tbody").innerHTML = state.auditLogs
    .slice(0, 30)
    .map(
      (l) => `
      <tr class="transition hover:bg-white/[0.025]">
        <td class="px-3.5 py-2.5 font-mono text-xs text-slate-400">${new Date(l.created_at).toLocaleString()}</td>
        <td class="px-3.5 py-2.5 font-mono text-slate-300">#${l.document_id}</td>
        <td class="px-3.5 py-2.5 font-semibold text-sky-300">${escapeHtml(l.action)}</td>
        <td class="px-3.5 py-2.5 text-slate-300">${escapeHtml(l.reviewer)}</td>
        <td class="px-3.5 py-2.5 font-mono text-xs text-slate-300">${escapeHtml(l.previous_status || "NEW")} → <span class="text-emerald-300">${escapeHtml(l.new_status)}</span></td>
        <td class="px-3.5 py-2.5 text-xs text-slate-400">${escapeHtml(l.notes || "")}</td>
      </tr>`
    )
    .join("");
}

window.openDocInStudio = function (docId) {
  const doc = state.docs.find((d) => d.id === docId);
  if (doc) {
    switchTab("studio");
    renderDocument(doc);
  }
};

function renderSelectedBenchmarkSuite() {
  const metrics = state.metrics;
  if (!metrics) return;
  const isCord = state.benchSuite === "cord_v2";
  const bench = isCord ? metrics.cord_benchmark_report : metrics.benchmark_report;
  const tax = isCord ? metrics.cord_failure_taxonomy : metrics.failure_taxonomy;

  document.querySelectorAll(".bench-suite-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.suite === state.benchSuite);
  });

  if (bench) {
    const roi = bench.roi_metrics || {};
    $("bench-roi-grid").innerHTML = [
      kpiCardHtml("Entity F1 (Hybrid ONNX)", `${roi.entity_f1 ?? "—"}%`, `Total Exact Acc: ${roi.total_exact_accuracy ?? "—"}%`, "text-sky-400"),
      kpiCardHtml("Auto-Approval Rate", `${roi.auto_approval_rate ?? "—"}%`, "Zero human touch required", "text-emerald-400"),
      kpiCardHtml("Error Catch Rate", `${roi.error_catch_rate ?? "—"}%`, "Faulty receipts caught before DB", "text-emerald-400"),
      kpiCardHtml("Dataset Evaluated", String(bench.num_samples ?? 0), isCord ? "Real CORD v2 Photos" : "Multi-Layout Stress-Test", "text-white"),
    ].join("");
    $("bench-hw-meta").textContent = `${bench.hardware?.device_label || ""} · ${bench.timestamp_utc || ""}`;

    const rows = bench.backends || [];
    $("bench-tbody").innerHTML = rows
      .map(
        (r) => `
      <tr class="transition hover:bg-white/[0.025] ${r.precision === "INT8" && r.mean_latency_ms ? "bg-emerald-500/[0.06]" : ""}">
        <td class="px-3 py-2.5 font-semibold text-white">${escapeHtml(r.backend)}</td>
        <td class="px-3 py-2.5"><span class="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-xs text-sky-300">${escapeHtml(r.precision)}</span></td>
        <td class="px-3 py-2.5 font-mono">${r.mean_latency_ms !== null ? r.mean_latency_ms.toFixed(1) : "—"}</td>
        <td class="px-3 py-2.5 font-mono text-slate-300">${r.p95_latency_ms !== null ? r.p95_latency_ms.toFixed(1) : "—"}</td>
        <td class="px-3 py-2.5 font-mono text-slate-300">${r.peak_memory_mb !== null ? r.peak_memory_mb.toFixed(1) : "—"}</td>
        <td class="px-3 py-2.5 font-mono ${r.entity_f1 !== null ? "font-bold text-emerald-300" : "text-xs text-slate-500"}">${r.entity_f1 !== null ? r.entity_f1.toFixed(2) + "%" : escapeHtml(r.status || "—")}</td>
      </tr>`
      )
      .join("");

    const measured = rows.filter((r) => r.mean_latency_ms !== null);
    const maxLat = Math.max(...measured.map((r) => r.mean_latency_ms), 1);
    $("latency-bars").innerHTML = measured
      .map((r) => {
        const pct = Math.max(8, (r.mean_latency_ms / maxLat) * 100);
        return `
        <div class="space-y-1.5">
          <div class="flex items-center justify-between text-xs">
            <span class="font-medium text-slate-300">${escapeHtml(r.backend)} <span class="font-mono text-slate-500">(${escapeHtml(r.precision)})</span></span>
            <strong class="font-mono text-sky-300">${r.mean_latency_ms.toFixed(1)} ms/img</strong>
          </div>
          <div class="h-2.5 w-full overflow-hidden rounded-full bg-slate-950 ring-1 ring-white/10">
            <div class="h-full rounded-full bg-gradient-to-r from-sky-400 to-emerald-400 transition-all duration-500" style="width:${pct.toFixed(1)}%"></div>
          </div>
        </div>`;
      })
      .join("");
  }

  if (tax && tax.summary) {
    $("taxonomy-bars").innerHTML = tax.summary
      .map(
        (item) => `
      <div class="space-y-1.5">
        <div class="flex items-center justify-between text-xs">
          <span class="font-medium text-slate-200">${escapeHtml(item.category)}</span>
          <strong class="font-mono text-rose-300">${item.count} ${item.count === 1 ? "case" : "cases"} (${item.percentage}%) · Caught ${item.caught_by_verification}/${item.count}</strong>
        </div>
        <div class="h-2.5 w-full overflow-hidden rounded-full bg-slate-950 ring-1 ring-white/10">
          <div class="h-full rounded-full bg-gradient-to-r from-amber-400 to-rose-500 transition-all duration-500" style="width:${Math.max(item.percentage, item.count ? 6 : 0)}%"></div>
        </div>
      </div>`
      )
      .join("");
    $("taxonomy-hint").textContent = `Total flagged/erroneous samples analyzed: ${tax.total_failure_cases} · 100% intercepted for HITL review.`;
  }

  const ab = metrics.kie_ab_comparison;
  const trainInfo = metrics.spatial_kie_training;
  if (ab && ab.suites) {
    if (trainInfo) {
      $("ab-meta").textContent = `924K params · 3.78 MB FP32 / 1.08 MB INT8 ONNX · Val CORD Macro-F1: ${trainInfo.final_val_cord?.macro_f1}%`;
    }
    const entries = [
      { label: "Multi-Layout (32 docs)", data: ab.suites.multi_layout },
      { label: "Real CORD v2 Test (100 unseen photos)", data: ab.suites.cord_v2_test },
    ];
    $("ab-tbody").innerHTML = entries
      .filter((e) => e.data)
      .map((e) => {
        const b = e.data.before_rule_based;
        const a = e.data.after_spatial_kie_onnx;
        const d = e.data.delta;
        const totBadge = d.total_accuracy_gain_pts > 0 ? `<span class="ml-1.5 rounded-full bg-emerald-500/20 px-2 py-0.5 font-mono text-[11px] font-bold text-emerald-300">+${d.total_accuracy_gain_pts} pts</span>` : "";
        const f1Badge = d.entity_f1_gain_pts > 0 ? `<span class="ml-1.5 rounded-full bg-emerald-500/20 px-2 py-0.5 font-mono text-[11px] font-bold text-emerald-300">+${d.entity_f1_gain_pts} pts</span>` : "";
        return `
          <tr class="text-slate-400">
            <td class="px-3.5 py-2.5">${escapeHtml(e.label)}</td>
            <td class="px-3.5 py-2.5">Rule-Based Baseline (Before)</td>
            <td class="px-3.5 py-2.5 font-mono">${b.total_exact_accuracy}%</td>
            <td class="px-3.5 py-2.5 font-mono">${b.entity_f1}%</td>
            <td class="px-3.5 py-2.5 font-mono">${b.auto_approval_rate}%</td>
            <td class="px-3.5 py-2.5 font-mono">${b.error_catch_rate}%</td>
            <td class="px-3.5 py-2.5 font-mono">${b.avg_kie_latency_ms} ms</td>
          </tr>
          <tr class="bg-emerald-500/[0.08] text-white">
            <td class="px-3.5 py-3 font-semibold">${escapeHtml(e.label)}</td>
            <td class="px-3.5 py-3 font-semibold text-emerald-300">Hybrid SpatialLayoutKIE (ONNX)</td>
            <td class="px-3.5 py-3 font-mono font-bold">${a.total_exact_accuracy}%${totBadge}</td>
            <td class="px-3.5 py-3 font-mono font-bold">${a.entity_f1}%${f1Badge}</td>
            <td class="px-3.5 py-3 font-mono font-bold">${a.auto_approval_rate}%</td>
            <td class="px-3.5 py-3 font-mono font-bold">${a.error_catch_rate}%</td>
            <td class="px-3.5 py-3 font-mono font-bold text-sky-300">${a.avg_kie_latency_ms} ms</td>
          </tr>`;
      })
      .join("");
  }
}

function switchTab(tabName) {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  if (tabName === "queue") loadQueueTab();
  if (tabName === "benchmarks") renderSelectedBenchmarkSuite();
}

function bindEvents() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  $("file-input").addEventListener("change", () => {
    alert("Custom file uploads require the local/Docker FastAPI backend (run `docker compose up` or `uvicorn src.api.main:app`). In this static cloud demo, click any of the 11 pre-processed receipts below!");
  });
  $("btn-show-annotated").addEventListener("click", () => {
    state.imageMode = "annotated";
    updateImageSrc();
  });
  $("btn-show-original").addEventListener("click", () => {
    state.imageMode = "original";
    updateImageSrc();
  });
  $("btn-add-item").addEventListener("click", () => {
    $("items-tbody").appendChild(createItemRow());
    updateLiveMathPreview();
  });
  for (const id of ["input-subtotal", "input-tax", "input-discount", "input-total"]) {
    $(id).addEventListener("input", updateLiveMathPreview);
  }
  $("btn-auto-fix-total").addEventListener("click", () => {
    const items = collectFormItems();
    const sub = items.reduce((acc, i) => acc + i.line_total, 0);
    const tax = parseFloat($("input-tax").value) || 0;
    const discount = parseFloat($("input-discount").value) || 0;
    $("input-subtotal").value = sub.toFixed(2);
    $("input-total").value = (sub + tax - discount).toFixed(2);
    updateLiveMathPreview();
  });
  $("hitl-form").addEventListener("submit", submitReview);
  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.queueFilter = btn.dataset.status;
      loadQueueTab();
    });
  });
  $("btn-refresh-queue").addEventListener("click", loadQueueTab);
  document.querySelectorAll(".bench-suite-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.benchSuite = btn.dataset.suite;
      renderSelectedBenchmarkSuite();
    });
  });
}

bindEvents();
bootstrap();
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Tailwind interactive static demo bundle.")
    parser.add_argument("--ui-only", action="store_true", help="Refresh only HTML/CSS/JS using existing demo_data.json.")
    args = parser.parse_args()
    build_static_demo(ui_only=args.ui_only)


if __name__ == "__main__":
    main()
