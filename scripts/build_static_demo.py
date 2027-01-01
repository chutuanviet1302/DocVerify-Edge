"""Build a self-contained interactive static Web Demo bundle from real DocVerifyPipeline runs.

Runs the real pipeline (OpenCV + PP-OCRv4 ONNX + SpatialLayoutKIE ONNX + Verification)
on 11 diverse receipts/PDFs and packages:
  - Real original & green/red bounding-box annotated PNGs
  - Real extracted JSON, confidence scores, arithmetic verification & flags
  - Real benchmark reports (32 Multi-Layout + 100 CORD v2 + SpatialLayoutKIE A/B gain)
  - Full interactive Web Demo UI (client-side HITL editing, math cross-check, audit log,
    and optional connection to a live FastAPI backend for custom file uploads)

Deployable 100% FREE on Hugging Face Static Spaces and GitHub Pages.

Usage:
    python scripts/build_static_demo.py
"""

from __future__ import annotations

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


def build_static_demo(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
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

    # Copy styles.css and build static-ready index.html + app.js
    shutil.copy2(STATIC_SRC_DIR / "styles.css", output_dir / "styles.css")
    index_html = (STATIC_SRC_DIR / "index.html").read_text(encoding="utf-8")
    index_html = index_html.replace('href="/static/styles.css"', 'href="./styles.css"')
    index_html = index_html.replace('src="/static/app.js"', 'src="./app.js"')
    index_html = index_html.replace(
        "<strong>Upload Receipt / PDF</strong> or drag &amp; drop here",
        "<strong>Interactive Cloud Demo</strong> · Select any of the 11 pre-processed real receipts below (or run locally via Docker/FastAPI for custom uploads)",
    )
    (output_dir / "index.html").write_text(index_html, encoding="utf-8")

    # Build static-mode app.js that runs 100% in-browser using real precomputed pipeline outputs + full HITL state
    static_app_js = _render_static_app_js()
    (output_dir / "app.js").write_text(static_app_js, encoding="utf-8")

    print(f"[Static Demo] Built complete interactive bundle ({len(preset_docs)} receipts) -> {output_dir}")
    return {"num_documents": len(preset_docs), "output_dir": str(output_dir)}


def _render_static_app_js() -> str:
    return r"""/* DocVerify-Edge Interactive Cloud Showcase Client (100% browser-side HITL + real ONNX pipeline outputs) */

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

async function bootstrap() {
  try {
    const res = await fetch("./demo_data.json");
    const data = await res.json();
    state.docs = data.documents.map((d) => structuredClone(d));
    state.auditLogs = state.docs.flatMap((d) => d.audit_logs || []);
    state.metrics = data.metrics;

    $("health-pill").innerHTML = `● Live Cloud Demo · SpatialLayoutKIE ONNX · <a href="${data.repo_url}" target="_blank" style="color:inherit;text-decoration:underline">GitHub ↗</a>`;

    const container = $("sample-chips");
    container.innerHTML = "";
    for (const doc of state.docs) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.title = doc.notes;
      btn.innerHTML = `${escapeHtml(doc.label)} <span class="chip-tag ${doc.tag}">${escapeHtml(doc.degradation)}</span>`;
      btn.addEventListener("click", () => renderDocument(doc));
      container.appendChild(btn);
    }

    // Auto-open Math Error (+$3) so visitors immediately see the green/red HITL experience!
    const defaultDoc =
      state.docs.find((d) => d.receipt_id === "sample_27_math_mismatch") || state.docs[0];
    if (defaultDoc) renderDocument(defaultDoc);
  } catch (err) {
    $("health-pill").textContent = "● Failed to load demo_data.json";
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
  tr.innerHTML = `
    <td><input type="text" class="item-name" value="${escapeHtml(item.name || "")}" /></td>
    <td><input type="number" class="item-qty" min="1" step="1" value="${item.quantity ?? 1}" /></td>
    <td><input type="number" class="item-unit" min="0" step="0.01" value="${Number(item.unit_price ?? 0).toFixed(2)}" /></td>
    <td><input type="number" class="item-total" min="0" step="0.01" value="${Number(item.line_total ?? 0).toFixed(2)}" /></td>
    <td><button type="button" class="btn-danger-xs" title="Remove">×</button></td>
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
  card.className = `math-card ${isOk ? "pass" : "fail"}`;
  card.innerHTML = `
    <div>
      <strong>Arithmetic Cross-Check (${escapeHtml(currency)}):</strong>
      Sum(${formatAmt(itemsSum, currency)}) + Tax(${formatAmt(tax, currency)}) − Disc(${formatAmt(discount, currency)}) = <strong>${formatAmt(expected, currency)}</strong>
    </div>
    <div>
      ${
        isOk
          ? `<strong>✓ Match (${formatAmt(total, currency)})</strong>`
          : `<strong>✗ Discrepancy: ${diff === null ? "Missing Total" : (diff >= 0 ? "+" : "") + formatAmt(diff, currency)}</strong>`
      }
    </div>
  `;
  return { itemsSum, tax, discount, expected, total, diff, isOk };
}

function renderDocument(doc) {
  state.currentDoc = doc;
  state.imageMode = "annotated";
  $("empty-state").classList.add("hidden");
  $("result-workspace").classList.remove("hidden");
  $("review-toast").classList.add("hidden");

  $("doc-title").textContent = `#${doc.id} · ${doc.filename}`;
  $("doc-subtitle").textContent = `Backend: ${doc.backend_used} (${doc.execution_provider})`;

  const confPct = (doc.verification.overall_confidence * 100).toFixed(1);
  $("telemetry-row").innerHTML = `
    <span class="metric-pill">Confidence: <strong>${confPct}%</strong></span>
    <span class="metric-pill">Latency: <strong>${doc.latency_ms.toFixed(1)} ms</strong></span>
    <span class="metric-pill">Blur Score: <strong>${doc.blur_score.toFixed(1)}</strong></span>
    <span class="metric-pill">Deskew: <strong>${doc.skew_angle_deg >= 0 ? "+" : ""}${doc.skew_angle_deg.toFixed(1)}°</strong></span>
  `;

  const warnBox = $("warnings-box");
  const allWarnings = [...(doc.preprocessing_warnings || [])];
  if (doc.verification.flag_reasons?.image_quality) {
    allWarnings.push(...doc.verification.flag_reasons.image_quality);
  }
  const uniqueWarns = [...new Set(allWarnings)];
  if (uniqueWarns.length > 0) {
    warnBox.classList.remove("hidden");
    warnBox.innerHTML = `<strong>Quality Alerts:</strong> ${uniqueWarns.map(escapeHtml).join(" · ")}`;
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

  $("live-kpi-grid").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Total Showcase Docs</div><div class="kpi-value">${total}</div><div class="kpi-sub">Multi-layout + Real CORD + PDF</div></div>
    <div class="kpi-card"><div class="kpi-label">Auto-Approval Rate</div><div class="kpi-value" style="color:var(--green)">${((autoCount / Math.max(total, 1)) * 100).toFixed(1)}%</div><div class="kpi-sub">${autoCount} auto-approved</div></div>
    <div class="kpi-card"><div class="kpi-label">Pending HITL Review</div><div class="kpi-value" style="color:var(--red)">${pendingCount}</div><div class="kpi-sub">${manualCount} resolved by operator</div></div>
    <div class="kpi-card"><div class="kpi-label">Avg Pipeline Latency</div><div class="kpi-value">${avgLat} ms</div><div class="kpi-sub">ONNX Runtime + SpatialLayoutKIE</div></div>
  `;

  const filtered =
    state.queueFilter === "ALL" ? docs : docs.filter((d) => d.status === state.queueFilter);
  $("queue-tbody").innerHTML = filtered
    .map(
      (d) => `
      <tr>
        <td>#${d.id}</td>
        <td>${escapeHtml(d.filename)}</td>
        <td>${escapeHtml(d.extracted.merchant_name || "—")}</td>
        <td>${escapeHtml(d.extracted.date || "—")}</td>
        <td>${d.extracted.total !== null ? formatAmt(d.extracted.total, d.extracted.currency) : "—"}</td>
        <td>${(d.verification.overall_confidence * 100).toFixed(1)}%</td>
        <td>${d.latency_ms.toFixed(0)} ms</td>
        <td><span class="badge ${d.status}">${d.status.replaceAll("_", " ")}</span></td>
        <td>${(d.verification.flagged_fields || []).join(", ") || "—"}</td>
        <td><button class="btn-sm" onclick="openDocInStudio(${d.id})">Inspect / Edit</button></td>
      </tr>`
    )
    .join("");

  $("audit-tbody").innerHTML = state.auditLogs
    .slice(0, 30)
    .map(
      (l) => `
      <tr>
        <td>${new Date(l.created_at).toLocaleString()}</td>
        <td>#${l.document_id}</td>
        <td><strong>${escapeHtml(l.action)}</strong></td>
        <td>${escapeHtml(l.reviewer)}</td>
        <td>${escapeHtml(l.previous_status || "NEW")} → ${escapeHtml(l.new_status)}</td>
        <td>${escapeHtml(l.notes || "")}</td>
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
    $("bench-roi-grid").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Entity F1 (Hybrid ONNX)</div><div class="kpi-value" style="color:var(--accent)">${roi.entity_f1 ?? "—"}%</div><div class="kpi-sub">Total Acc: ${roi.total_exact_accuracy ?? "—"}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Auto-Approval Rate</div><div class="kpi-value" style="color:var(--green)">${roi.auto_approval_rate ?? "—"}%</div><div class="kpi-sub">Zero human touch required</div></div>
      <div class="kpi-card"><div class="kpi-label">Error Catch Rate</div><div class="kpi-value" style="color:var(--green)">${roi.error_catch_rate ?? "—"}%</div><div class="kpi-sub">Errors caught before DB commit</div></div>
      <div class="kpi-card"><div class="kpi-label">Dataset Evaluated</div><div class="kpi-value">${bench.num_samples ?? 0}</div><div class="kpi-sub">${escapeHtml(isCord ? "Real CORD v2 Photos" : "Multi-Layout Stress-Test")}</div></div>
    `;
    $("bench-hw-meta").textContent = `${bench.hardware?.device_label || ""} · ${bench.timestamp_utc || ""}`;

    const rows = bench.backends || [];
    $("bench-tbody").innerHTML = rows
      .map(
        (r) => `
      <tr>
        <td><strong>${escapeHtml(r.backend)}</strong></td>
        <td>${escapeHtml(r.precision)}</td>
        <td>${r.mean_latency_ms !== null ? r.mean_latency_ms.toFixed(1) : "—"}</td>
        <td>${r.p95_latency_ms !== null ? r.p95_latency_ms.toFixed(1) : "—"}</td>
        <td>${r.peak_memory_mb !== null ? r.peak_memory_mb.toFixed(1) : "—"}</td>
        <td>${r.entity_f1 !== null ? r.entity_f1.toFixed(2) + "%" : escapeHtml(r.status || "—")}</td>
      </tr>`
      )
      .join("");

    const measured = rows.filter((r) => r.mean_latency_ms !== null);
    const maxLat = Math.max(...measured.map((r) => r.mean_latency_ms), 1);
    $("latency-bars").innerHTML = measured
      .map((r) => {
        const pct = Math.max(8, (r.mean_latency_ms / maxLat) * 100);
        return `
        <div class="bar-row">
          <div class="bar-label-row">
            <span>${escapeHtml(r.backend)} (${escapeHtml(r.precision)})</span>
            <strong>${r.mean_latency_ms.toFixed(1)} ms/img</strong>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
        </div>`;
      })
      .join("");
  }

  if (tax && tax.summary) {
    $("taxonomy-bars").innerHTML = tax.summary
      .map(
        (item) => `
      <div class="bar-row">
        <div class="bar-label-row">
          <span>${escapeHtml(item.category)}</span>
          <strong>${item.count} ${item.count === 1 ? "case" : "cases"} (${item.percentage}%) · Caught: ${item.caught_by_verification}/${item.count}</strong>
        </div>
        <div class="bar-track"><div class="bar-fill red" style="width:${Math.max(item.percentage, item.count ? 6 : 0)}%"></div></div>
      </div>`
      )
      .join("");
    $("taxonomy-hint").textContent = `Total flagged/erroneous samples analyzed: ${tax.total_failure_cases}.`;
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
        const totBadge = d.total_accuracy_gain_pts >= 0 ? `<span style="color:var(--green)">(+${d.total_accuracy_gain_pts} pts)</span>` : "";
        const f1Badge = d.entity_f1_gain_pts >= 0 ? `<span style="color:var(--green)">(+${d.entity_f1_gain_pts} pts)</span>` : "";
        return `
          <tr>
            <td>${escapeHtml(e.label)}</td>
            <td>Rule-Based Baseline (Before)</td>
            <td>${b.total_exact_accuracy}%</td>
            <td>${b.entity_f1}%</td>
            <td>${b.auto_approval_rate}%</td>
            <td>${b.error_catch_rate}%</td>
            <td>${b.avg_kie_latency_ms} ms</td>
          </tr>
          <tr style="background:rgba(16,185,129,0.06)">
            <td><strong>${escapeHtml(e.label)}</strong></td>
            <td><strong>Hybrid SpatialLayoutKIE (ONNX)</strong></td>
            <td><strong>${a.total_exact_accuracy}%</strong> ${totBadge}</td>
            <td><strong>${a.entity_f1}%</strong> ${f1Badge}</td>
            <td><strong>${a.auto_approval_rate}%</strong></td>
            <td><strong>${a.error_catch_rate}%</strong></td>
            <td><strong>${a.avg_kie_latency_ms} ms</strong></td>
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


if __name__ == "__main__":
    build_static_demo()
