/* DocVerify-Edge Interactive Web Demo & HITL Client */

const state = {
  currentDoc: null,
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

async function initHealth() {
  try {
    const h = await apiJson("/health");
    const hw = h.cuda_available ? `${h.gpu_name} (CUDA)` : `Edge CPU · ${h.ort_providers[0] || "ORT"}`;
    $("health-pill").textContent = `● Online · ${hw}`;
  } catch {
    $("health-pill").textContent = "● API Offline";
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
      btn.title = sample.notes;
      btn.innerHTML = `${preset.label} <span class="chip-tag ${preset.tag}">${sample.degradation}</span>`;
      btn.addEventListener("click", () => runSample(sample.filename));
      container.appendChild(btn);
    }
  } catch (err) {
    console.error("Failed to load samples:", err);
  }
}

async function runSample(filename) {
  const backend = $("backend-select").value;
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

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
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

function formatAmt(val, currency) {
  const c = (currency || "USD").toUpperCase();
  const n = Number(val || 0);
  if (c === "VND" || c === "IDR") return `${Math.round(n).toLocaleString()} ${c}`;
  if (c === "JPY") return `¥${Math.round(n).toLocaleString()}`;
  return `$${n.toFixed(2)}`;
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

  // Populate form inputs
  const ext = doc.extracted;
  $("input-merchant").value = ext.merchant_name || "";
  $("input-date").value = ext.date || "";
  $("input-subtotal").value = ext.subtotal !== null && ext.subtotal !== undefined ? Number(ext.subtotal).toFixed(2) : "";
  $("input-tax").value = Number(ext.tax ?? 0).toFixed(2);
  $("input-discount").value = Number(ext.discount ?? 0).toFixed(2);
  $("input-total").value = ext.total !== null && ext.total !== undefined ? Number(ext.total).toFixed(2) : "";

  const tbody = $("items-tbody");
  tbody.innerHTML = "";
  for (const item of ext.line_items || []) {
    tbody.appendChild(createItemRow(item));
  }

  // Highlight flagged fields in red & populate per-field confidences
  const flaggedSet = new Set(doc.verification.flagged_fields || []);
  const reasons = doc.verification.flag_reasons || {};
  const confs = ext.field_confidences || {};

  for (const group of document.querySelectorAll(".field-group[data-field]")) {
    const field = group.dataset.field;
    const isFlagged = flaggedSet.has(field);
    group.classList.toggle("flagged", isFlagged);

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

async function loadQueueTab() {
  try {
    const [metrics, docs, logs] = await Promise.all([
      apiJson("/metrics"),
      apiJson(`/documents?status=${encodeURIComponent(state.queueFilter)}&limit=100`),
      apiJson("/audit-logs?limit=30"),
    ]);

    const db = metrics.live_db;
    $("live-kpi-grid").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Total Documents</div><div class="kpi-value">${db.total_documents}</div><div class="kpi-sub">Persisted in SQL DB</div></div>
      <div class="kpi-card"><div class="kpi-label">Auto-Approval Rate</div><div class="kpi-value" style="color:var(--green)">${db.auto_approval_rate}%</div><div class="kpi-sub">${db.auto_approved_count} auto-approved</div></div>
      <div class="kpi-card"><div class="kpi-label">Pending HITL Review</div><div class="kpi-value" style="color:var(--red)">${db.needs_review_count}</div><div class="kpi-sub">${db.manually_approved_count} resolved by humans</div></div>
      <div class="kpi-card"><div class="kpi-label">Avg / P95 Latency</div><div class="kpi-value">${db.avg_latency_ms} ms</div><div class="kpi-sub">P95: ${db.p95_latency_ms} ms</div></div>
    `;

    const qBody = $("queue-tbody");
    qBody.innerHTML = docs.length
      ? docs
          .map(
            (d) => `
          <tr>
            <td>#${d.id}</td>
            <td>${escapeHtml(d.filename)}</td>
            <td>${escapeHtml(d.merchant_name || "—")}</td>
            <td>${escapeHtml(d.receipt_date || "—")}</td>
            <td>${d.total_amount !== null ? "$" + Number(d.total_amount).toFixed(2) : "—"}</td>
            <td>${(d.overall_confidence * 100).toFixed(1)}%</td>
            <td>${d.latency_ms.toFixed(0)} ms</td>
            <td><span class="badge ${d.status}">${d.status.replaceAll("_", " ")}</span></td>
            <td>${(d.flagged_fields || []).join(", ") || "—"}</td>
            <td><button class="btn-sm" onclick="openDocInStudio(${d.id})">Inspect / Edit</button></td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="10" style="text-align:center;color:var(--muted);padding:24px;">No documents yet. Run a sample receipt in the Extract &amp; Verify tab.</td></tr>`;

    const aBody = $("audit-tbody");
    aBody.innerHTML = logs.length
      ? logs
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
          .join("")
      : `<tr><td colspan="6" style="text-align:center;color:var(--muted);padding:18px;">No audit logs recorded yet.</td></tr>`;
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
    $("bench-roi-grid").innerHTML = `<div class="kpi-card"><div class="kpi-label">${isCord ? "Real CORD v2 Benchmark" : "Multi-Layout Benchmark"}</div><div class="kpi-value">Not Run Yet</div><div class="kpi-sub">Run scripts/benchmark.py to populate measurements.</div></div>`;
    $("bench-tbody").innerHTML = "";
    $("latency-bars").innerHTML = "";
    $("taxonomy-bars").innerHTML = "";
    return;
  }

  const roi = bench.roi_metrics || {};
  $("bench-roi-grid").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Entity F1 (ONNX FP32)</div><div class="kpi-value" style="color:var(--accent)">${roi.entity_f1 ?? "—"}%</div><div class="kpi-sub">CER: ${((roi.cer ?? 0) * 100).toFixed(2)}%</div></div>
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
