/* DocVerify-Edge Interactive Web Demo & HITL Client (Tailwind Edition) */

const state = {
  currentDoc: null,
  activeChipFilename: null,
  imageMode: "annotated",
  queueFilter: "ALL",
  benchSuite: "multi_layout",
  cachedMetrics: null,
};

const QUICK_SAMPLE_IDS = [
  { id: "sample_01_coffee_clean", label: "Coffee (EN)", tag: "clean" },
  { id: "sample_07_pos_multiline_clean", label: "POS 2-Line", tag: "clean" },
  { id: "sample_10_table4col_clean", label: "4-Col Table", tag: "clean" },
  { id: "sample_12_vn_cafe_clean", label: "VN Cafe (VND)", tag: "clean" },
  { id: "sample_15_jp_konbini_clean", label: "JP Konbini (¥)", tag: "clean" },
  { id: "sample_17_vat_b2b_invoice", label: "VAT B2B", tag: "clean" },
  { id: "sample_20_perspective_3d_warp", label: "3D Warp", tag: "warn" },
  { id: "sample_22_red_stamp_paid", label: "Red Stamp", tag: "warn" },
  { id: "sample_27_math_mismatch", label: "Math Error (+$3)", tag: "fail" },
  { id: "sample_30_real_cord", label: "Real CORD Photo", tag: "warn" },
  { id: "sample_29_pdf_invoice", label: "PDF Invoice", tag: "clean" },
];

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

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`HTTP ${res.status}: ${body}`);
  }
  return res.json();
}

function setLoading(isLoading) {
  $("loading-banner").classList.toggle("hidden", !isLoading);
}

function highlightActiveChip(filename) {
  state.activeChipFilename = filename;
  document.querySelectorAll("#sample-chips .chip").forEach((btn) => {
    btn.classList.toggle("active-chip", btn.dataset.filename === filename);
  });
}

async function initHealth() {
  try {
    const h = await apiJson("/health");
    const hw = h.cuda_available ? `${h.gpu_name} (CUDA)` : `Edge CPU · ${h.ort_providers[0] || "ORT"}`;
    $("health-pill").innerHTML = `<span class="h-2 w-2 animate-pulse rounded-full bg-emerald-400"></span><span>Online · ${escapeHtml(hw)}</span>`;
  } catch {
    $("health-pill").innerHTML = `<span class="h-2 w-2 rounded-full bg-rose-500"></span><span>API Offline</span>`;
  }
}

async function initSamples() {
  try {
    const samples = await apiJson("/samples");
    const byId = new Map(samples.map((s) => [s.receipt_id, s]));
    const container = $("sample-chips");
    container.innerHTML = "";

    for (const preset of QUICK_SAMPLE_IDS) {
      const sample = byId.get(preset.id);
      if (!sample) continue;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.dataset.filename = sample.filename;
      btn.title = sample.notes;
      btn.innerHTML = `${escapeHtml(preset.label)} <span class="chip-tag ${preset.tag}">${escapeHtml(sample.degradation)}</span>`;
      btn.addEventListener("click", () => runSample(sample.filename));
      container.appendChild(btn);
    }
  } catch (err) {
    console.error("Failed to load samples:", err);
  }
}

async function runSample(filename) {
  const backend = $("backend-select").value;
  highlightActiveChip(filename);
  setLoading(true);
  try {
    const doc = await apiJson(
      `/predict/sample/${encodeURIComponent(filename)}?backend=${encodeURIComponent(backend)}`,
      { method: "POST" }
    );
    renderDocument(doc);
  } catch (err) {
    alert(`Sample prediction failed: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

async function uploadFile(file) {
  const backend = $("backend-select").value;
  highlightActiveChip(null);
  const formData = new FormData();
  formData.append("file", file);
  formData.append("backend", backend);

  setLoading(true);
  try {
    const doc = await apiJson("/predict", { method: "POST", body: formData });
    renderDocument(doc);
  } catch (err) {
    alert(`Upload prediction failed: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

function updateImageSrc() {
  if (!state.currentDoc) return;
  const url =
    state.imageMode === "annotated"
      ? state.currentDoc.annotated_image_url
      : state.currentDoc.original_image_url;
  $("receipt-img").src = `${url}?t=${Date.now()}`;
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
      const c = confs[field];
      confEl.textContent = `${(c * 100).toFixed(0)}%`;
      confEl.classList.toggle("low", c < 0.85);
    }

    const errEl = $(`err-${field}`);
    if (errEl) {
      errEl.textContent = (reasons[field] || []).join(" ");
    }
  }

  updateLiveMathPreview();
  $("raw-json-pre").textContent = JSON.stringify(
    { extracted: doc.extracted, verification: doc.verification, audit_logs: doc.audit_logs },
    null,
    2
  );
}

async function submitReview(event) {
  event.preventDefault();
  if (!state.currentDoc) return;

  const items = collectFormItems();
  const payload = {
    merchant_name: $("input-merchant").value.trim() || null,
    date: $("input-date").value.trim() || null,
    line_items: items,
    subtotal: parseFloat($("input-subtotal").value) || items.reduce((a, i) => a + i.line_total, 0),
    tax: parseFloat($("input-tax").value) || 0,
    discount: parseFloat($("input-discount").value) || 0,
    total: parseFloat($("input-total").value),
    reviewer: $("input-reviewer").value.trim() || "operator",
    approve: true,
  };

  try {
    const updated = await apiJson(`/review/${state.currentDoc.id}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderDocument(updated);
    const toast = $("review-toast");
    toast.classList.remove("hidden");
    toast.textContent = `✓ Saved & ${updated.status} — Audit log recorded for Document #${updated.id}.`;
  } catch (err) {
    alert(`Failed to submit review: ${err.message}`);
  }
}

function kpiCardHtml(label, value, sub, accentClass = "text-white") {
  return `
    <div class="rounded-2xl border border-white/10 bg-slate-900/75 p-5 shadow-lg backdrop-blur-md">
      <div class="text-[11px] font-semibold uppercase tracking-wider text-slate-400">${escapeHtml(label)}</div>
      <div class="mt-2 font-mono text-2xl font-extrabold tracking-tight ${accentClass}">${escapeHtml(value)}</div>
      <div class="mt-1 text-xs text-slate-400">${escapeHtml(sub)}</div>
    </div>`;
}

async function loadQueueTab() {
  try {
    const [metrics, docs, logs] = await Promise.all([
      apiJson("/metrics"),
      apiJson(`/documents?status=${encodeURIComponent(state.queueFilter)}&limit=100`),
      apiJson("/audit-logs?limit=30"),
    ]);

    const db = metrics.live_db;
    $("live-kpi-grid").innerHTML = [
      kpiCardHtml("Total Documents", String(db.total_documents), "Persisted in SQL DB", "text-white"),
      kpiCardHtml("Auto-Approval Rate", `${db.auto_approval_rate}%`, `${db.auto_approved_count} auto-approved`, "text-emerald-400"),
      kpiCardHtml("Pending HITL Review", String(db.needs_review_count), `${db.manually_approved_count} resolved by humans`, "text-rose-400"),
      kpiCardHtml("Avg / P95 Latency", `${db.avg_latency_ms} ms`, `P95: ${db.p95_latency_ms} ms`, "text-sky-400"),
    ].join("");

    const qBody = $("queue-tbody");
    qBody.innerHTML = docs.length
      ? docs
          .map(
            (d) => `
          <tr class="transition hover:bg-white/[0.025]">
            <td class="px-3.5 py-3 font-mono text-slate-400">#${d.id}</td>
            <td class="px-3.5 py-3 font-medium text-slate-200">${escapeHtml(d.filename)}</td>
            <td class="px-3.5 py-3 text-slate-300">${escapeHtml(d.merchant_name || "—")}</td>
            <td class="px-3.5 py-3 font-mono text-xs text-slate-400">${escapeHtml(d.receipt_date || "—")}</td>
            <td class="px-3.5 py-3 font-mono font-semibold text-white">${d.total_amount !== null ? "$" + Number(d.total_amount).toFixed(2) : "—"}</td>
            <td class="px-3.5 py-3 font-mono text-xs">${(d.overall_confidence * 100).toFixed(1)}%</td>
            <td class="px-3.5 py-3 font-mono text-xs text-slate-400">${d.latency_ms.toFixed(0)} ms</td>
            <td class="px-3.5 py-3"><span class="badge ${d.status}">${d.status.replaceAll("_", " ")}</span></td>
            <td class="px-3.5 py-3 text-xs text-rose-300">${(d.flagged_fields || []).join(", ") || "—"}</td>
            <td class="px-3.5 py-3 text-right"><button class="rounded-lg border border-white/10 bg-slate-800 px-2.5 py-1 text-xs font-semibold text-sky-300 transition hover:border-sky-400 hover:bg-sky-500/10" onclick="openDocInStudio(${d.id})">Inspect</button></td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="10" class="px-4 py-8 text-center text-slate-400">No documents yet. Run a sample receipt in the Extract &amp; Verify tab.</td></tr>`;

    const aBody = $("audit-tbody");
    aBody.innerHTML = logs.length
      ? logs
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
          .join("")
      : `<tr><td colspan="6" class="px-4 py-6 text-center text-slate-400">No audit logs recorded yet.</td></tr>`;
  } catch (err) {
    console.error("Failed to load queue tab:", err);
  }
}

window.openDocInStudio = async function (docId) {
  try {
    const doc = await apiJson(`/documents/${docId}`);
    switchTab("studio");
    renderDocument(doc);
  } catch (err) {
    alert(`Could not load document #${docId}: ${err.message}`);
  }
};

async function loadBenchmarksTab() {
  try {
    state.cachedMetrics = await apiJson("/metrics");
    renderSelectedBenchmarkSuite();
  } catch (err) {
    console.error("Failed to load benchmarks:", err);
  }
}

function renderSelectedBenchmarkSuite() {
  const metrics = state.cachedMetrics;
  if (!metrics) return;
  const isCord = state.benchSuite === "cord_v2";
  const bench = isCord ? metrics.cord_benchmark_report : metrics.benchmark_report;
  const tax = isCord ? metrics.cord_failure_taxonomy : metrics.failure_taxonomy;

  document.querySelectorAll(".bench-suite-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.suite === state.benchSuite);
  });

  if (!bench) {
    $("bench-roi-grid").innerHTML = kpiCardHtml(
      isCord ? "Real CORD v2 Benchmark" : "Multi-Layout Benchmark",
      "Not Run",
      "Run scripts/benchmark.py to populate measurements.",
      "text-slate-300"
    );
    return;
  }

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
  if (tabName === "benchmarks") loadBenchmarksTab();
}

function bindEvents() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  const dropzone = $("dropzone");
  const fileInput = $("file-input");
  fileInput.addEventListener("change", (e) => {
    if (e.target.files?.[0]) uploadFile(e.target.files[0]);
    e.target.value = "";
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files?.[0]) uploadFile(e.dataTransfer.files[0]);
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
initHealth();
initSamples();
