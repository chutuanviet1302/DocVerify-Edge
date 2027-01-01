# DocVerify-Edge

**On-Premise Receipt & Invoice OCR Extraction, Arithmetic Verification, and Human-in-the-Loop (HITL) Review System** — engineered to run 100% locally on commodity edge hardware (**NVIDIA GTX 1650 4GB VRAM** or CPU) with zero third-party API dependencies.

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-Hugging%20Face%20Spaces-FFD21E?logo=huggingface&logoColor=000)](https://chuoreki1302-docverify-edge.static.hf.space)
[![CI](https://github.com/chutuanviet1302/DocVerify-Edge/actions/workflows/ci.yml/badge.svg)](https://github.com/chutuanviet1302/DocVerify-Edge/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)](#quickstart)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20Pydantic%20v2-009688)](#api-endpoints)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20%7C%20TensorRT-blue)](#inference-optimization-benchmarks)
[![Deploy to Render](https://img.shields.io/badge/Deploy-Render%20Blueprint-46E3B7?logo=render)](https://render.com/deploy?repo=https://github.com/chutuanviet1302/DocVerify-Edge)

> **Live Interactive Demo (24/7 Public HTTPS):** https://chuoreki1302-docverify-edge.static.hf.space  
> **Hugging Face Space:** https://huggingface.co/spaces/ChuOreki1302/DocVerify-Edge

---

## Live Demo Screenshots

### 1. HITL Verification Studio — Arithmetic Cross-Check Catching a `+$3.00` Discrepancy (`NEEDS_REVIEW`)
> Only failing fields (`Line Items`, `Total Amount`) are highlighted in **red** both on the receipt bounding boxes (left) and in the interactive JSON editor (right), while verified fields (`Merchant`, `Date`, `Subtotal`, `Tax`) stay **green**.

![HITL Math Mismatch Review](docs/screenshots/01_hitl_math_mismatch.png)

### 2. Multilingual & Multi-Currency Auto-Approval — Vietnamese Receipt (`209,520 VND` · `AUTO_APPROVED`)
> Automatic currency detection (`USD`, `VND`, `JPY`, `IDR`), thousand-dot normalization, and instant zero-touch `AUTO_APPROVED` commit to SQL DB.

![Vietnamese Receipt Auto Approved](docs/screenshots/02_vn_receipt_auto_approved.png)

### 3. Real-World Benchmark Dashboard (100 Real CORD v2 Photos) & Failure Taxonomy
> Interactive dashboard comparing PyTorch FP32, ONNX Runtime FP32, and ONNX Runtime INT8 (`-43.5%` peak RAM on CORD v2) alongside the 4-category Failure Taxonomy (`88.9%` Error Catch Rate).

![Real CORD v2 Benchmark and Failure Taxonomy](docs/screenshots/03_benchmarks_cord_taxonomy.png)

### 4. Learned `SpatialLayoutKIE` (ONNX Transformer) — Before vs After A/B Gain
> Trained on **5,593 documents** (CORD v2 + HuggingFace Invoices + Multi-Layout), boosting Exact Total Accuracy from **`75.76% → 84.85%` (+9.09 pts)** on 100 unseen real CORD v2 test photos at just **`8.43 ms`** KIE latency.

![SpatialLayoutKIE A/B Comparison](docs/screenshots/04_spatial_kie_ab_gain.png)

---

## System Architecture

```text
[Client / Upload PDF, JPG, PNG, WEBP]
            │
            ▼
[1. Preprocessing (OpenCV + pypdfium2)]
    ├── PDF Rasterizer (200 DPI -> BGR)
    ├── Deskew (Projection Profile + Hough Voting, accuracy ~0.15°)
    ├── Illumination Normalization + CLAHE + Bilateral Denoise
    └── Image Quality Gate (Laplacian Variance Blur + Ink Contrast Span)
            │
            ▼
[2. Inference Engine (PyTorch / ONNX Runtime FP32-INT8 / TensorRT FP16-INT8)]
    ├── Text Detection (DBNet / PP-OCRv4 Det + DBNetLite)
    ├── Text Recognition (SVTR-CRNN / PP-OCRv4 Rec + PARSeqLite)
    └── Spatial Layout + Rule KIE Parser (JSON + per-field confidence + bboxes)
            │
            ▼
[3. Verification & Confidence Routing]
    ├── Field Confidence & Quality Gate (< 0.85 confidence, blur, low contrast, skew > 15°)
    └── Business Logic Cross-Check (|sum(line_items) + tax - discount - total| <= 0.01)
            │
     ┌──────┴───────────────────────┐
     ▼ (Pass Both)                  ▼ (Fail Either)
[AUTO_APPROVED]              [NEEDS_REVIEW (HITL Studio / Streamlit)]
     │                              │ (Operator fixes ONLY red-flagged fields & Confirms)
     └──────────────┬───────────────┘
                    ▼
        [PostgreSQL / SQLite DB]
        (Structured JSON + Immutable Audit Logs + Latency Telemetry)
```

---

## Inference Optimization Benchmarks

Measured directly via `python scripts/benchmark.py` across **two complementary evaluation suites** on an edge workstation (**NVIDIA GeForce GTX 1650 4GB host / CPU Runtime**). All runs are tracked in **MLflow** (`mlruns/mlflow.db`) and exported to [`data/eval_reports/`](data/eval_reports/).

### Suite 1 — Multi-Layout Stress-Test (32 Diverse Documents: EN, POS 2-Line, 4-Col Table, VN VND, JP ¥, VAT B2B, 3D Warp, Fold, Red Stamp, PDF & 3 Real CORD Photos)

| Backend | Precision | Mean Latency (ms/img) | P95 Latency (ms/img) | Peak Memory (MB) | Entity F1 (%) | Auto-Approval Rate (%) | Error Catch Rate (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch (Baseline) | FP32 | 1832.5 | 2638.5 | 465.8 | **92.60%** | 59.4% | 68.8% |
| ONNX Runtime | FP32 | 1583.3 (-13.6%) | 2414.5 (-8.5%) | 468.6 | **92.60%** | 59.4% | 68.8% |
| **ONNX Runtime (Quantized)** | **INT8** | **1193.7 (-34.9%)** | **1697.6 (-35.7%)** | **470.7** | **92.60%** | **59.4%** | **68.8%** |
| TensorRT *(CUDA/TRT host)* | FP16 / INT8 | *Run `scripts/build_trt_engine.py`* | — | — | — | — | — |

### Suite 2 — Real Photographed CORD v2 Test Set (100 Unseen Wild Receipts from `naver-clova-ix/cord-v2`)

| Backend | Precision | Mean Latency (ms/img) | P95 Latency (ms/img) | Peak Memory (MB) | Entity F1 (%) | Auto-Approval Rate (%) | Error Catch Rate (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch (Baseline) | FP32 | 1454.3 | 2685.9 | 972.1 | 54.24% | 11.0% | **88.9%** |
| ONNX Runtime | FP32 | 1437.7 (-1.1%) | 2629.6 (-2.1%) | 972.7 | 54.24% | 11.0% | **88.9%** |
| **ONNX Runtime (Quantized)** | **INT8** | **1323.3 (-9.0%)** | **2273.4 (-15.4%)** | **549.3 (-43.5%)** | **54.24%** | **11.0%** | **88.9%** |

### Learned `SpatialLayoutKIE` (2D-Layout Transformer → ONNX) — Before vs After A/B Gain

Trained on **5,593 documents (125,947 labeled 2D rows)** unifying CORD v2 `train` (800 real + 800 OCR-noisy augmented), HuggingFace `mychen76/invoices-and-receipts_ocr_v1` (2,043 real B2B invoices), and 1,950 multi-layout receipts (EN/VN/JP/VAT/POS 2-line/4-col) with **zero leakage** into the 100-photo CORD v2 `test` split:
- **Architecture:** 3-layer Transformer Encoder over 160-dim language-agnostic char n-gram + normalized 2D geometry + running-sum arithmetic cues (`924,875` params).
- **Validation Performance:** `97.20%` Macro-F1 (`97.97%` Micro-F1) across 320 mixed validation docs; **`95.67%` Macro-F1 (`96.87%` Micro-F1)** on 100 real CORD v2 validation receipts.
- **ONNX Export:** `3.78 MB` FP32 / **`1.08 MB` INT8 (-71.4%)**, `2.94 ms` ONNX forward pass (`parity = 4.29e-6`).

| Evaluation Suite | KIE Engine | Exact Total Accuracy | Entity F1 | Auto-Approval | Error Catch | KIE Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Multi-Layout (32 docs) | Rule-Based (Before) | 93.75% | 92.60% | 59.4% | 68.8% | 0.92 ms |
| **Multi-Layout (32 docs)** | **Hybrid `SpatialLayoutKIE` (ONNX)** | **96.88% (+3.13 pts)** | 91.90% | 56.2% | **70.6%** | 9.22 ms |
| Real CORD v2 Test (100 photos) | Rule-Based (Before) | 75.76% | 54.24% | 11.0% | 88.9% | 0.69 ms |
| **Real CORD v2 Test (100 photos)** | **Hybrid `SpatialLayoutKIE` (ONNX)** | **84.85% (+9.09 pts)** | **57.81% (+3.57 pts)** | **14.0% (+3.0 pts)** | **86.6%** | 8.43 ms |

### Neural Backbone Micro-Benchmark (`DBNetLite` + `PARSeqLite`, batch=8 crops)

| Runtime | Precision | Mean Latency (ms) | P95 Latency (ms) | Throughput (FPS) | Model Size (DBNet) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| PyTorch | FP32 | 92.3 | 131.9 | 10.84 | 0.45 MB |
| **ONNX Runtime** | **FP32** | **42.3** (**2.18x speedup**) | **43.7** | **23.66** | 0.45 MB |
| ONNX Runtime (Dynamic) | INT8 | 94.1 | 105.7 | 10.63 | **0.16 MB (-64%)** |

> **Engineering Takeaway:**
> 1. **Inference Optimization:** On the 32-document Multi-Layout suite, ONNX Runtime INT8 reduces mean latency by **34.9%** (`1832.5 -> 1193.7 ms`) and P95 latency by **35.7%** with **0.00% Entity F1 degradation**. On 100 high-resolution real CORD v2 photos, ONNX INT8 cuts peak RAM by **43.5%** (`972.7 -> 549.3 MB`) and P95 latency by **15.4%**.
> 2. **Why Verification + HITL Matters on Wild Receipts:** Zero-shot rule/heuristic KIE achieves **92.60% Entity F1** on structured EN/VN/JP/VAT layouts, and drops to **54.24% exact Entity F1** on highly irregular wild CORD v2 store photos (missing headers, handwritten/thermal artifacts, exotic layouts). Crucially, our confidence + arithmetic cross-check layer intercepts **88.9% of all faulty CORD extractions** before DB commit — demonstrating real business value and motivating a fine-tuned `LayoutLMv3-tiny` KIE upgrade for v2.

---

## Failure Taxonomy (Root-Cause Analysis)

### Multi-Layout Stress-Test (`data/eval_reports/failure_taxonomy.json` — 13 Flagged Cases)

| Root-Cause Category | Cases | Share (%) | Caught by Verification |
| :--- | :---: | :---: | :---: |
| **1. Motion/Focus Blur** | 3 | 23.1% | **3 / 3 (100%)** |
| **2. Low Contrast / Shadow** | 3 | 23.1% | **3 / 3 (100%)** |
| **3. Complex Layout / Skew** | 1 | 7.7% | **1 / 1 (100%)** |
| **4. Font / Symbol Confusion** | 6 | 46.1% | **6 / 6 (100%)** |

### Real CORD v2 Test Set (`data/eval_reports/cord_failure_taxonomy.json` — 89 Flagged Cases / 100 Real Photos)

| Root-Cause Category | Cases | Share (%) | Caught by Verification |
| :--- | :---: | :---: | :---: |
| **1. Motion/Focus Blur** | 14 | 15.7% | **14 / 14 (100%)** |
| **2. Low Contrast / Shadow** | 17 | 19.1% | **17 / 17 (100%)** |
| **3. Complex Layout / Skew** | 0 | 0.0% | — |
| **4. Font / Symbol Confusion & Irregular POS Layout** | 58 | 65.2% | **58 / 58 (100%)** |

---

## Repository Structure

```text
docverify-edge/
├── .github/workflows/ci.yml       # Automated Ruff lint + Pytest coverage CI
├── configs/
│   ├── pipeline.yaml              # Thresholds, model paths, DB & MLflow settings
│   └── trt_config.yaml            # ONNX opset & TensorRT FP16/INT8 profile (GTX 1650)
├── data/
│   ├── sample_receipts/           # 20 realistic receipts + 1 PDF invoice + ground_truth.json
│   └── eval_reports/              # Real measured benchmark & failure taxonomy (CSV/JSON)
├── src/
│   ├── preprocessing/             # PDF loader, Laplacian blur, deskew, CLAHE illumination norm
│   ├── models/                    # DBNetLite, PARSeqLite, ONNX/TRT/PP-OCRv4 engine, Spatial KIE
│   ├── verification/              # Confidence routing, arithmetic cross-check, ROI metrics, taxonomy
│   ├── db/                        # SQLAlchemy 2.0 (PostgreSQL/SQLite) documents + audit_logs
│   ├── api/                       # FastAPI REST API + built-in interactive Web Demo UI (static/)
│   ├── pipeline.py                # End-to-end orchestrator + green/red bounding-box annotator
│   └── config.py                  # Typed YAML + env settings loader
├── ui/
│   └── hitl_app.py                # Dedicated Streamlit HITL review & analytics console
├── scripts/
│   ├── prepare_dataset.py         # Sample receipt/PDF generator + HuggingFace CORD v2 loader
│   ├── export_onnx.py             # PyTorch -> ONNX FP32 + INT8 quantization & parity checker
│   ├── build_trt_engine.py        # TensorRT FP16/INT8 engine builder (IInt8EntropyCalibrator2)
│   └── benchmark.py               # Mean/P95 latency, memory, CER/WER, Entity F1, MLflow logger
├── tests/                         # Unit & API integration tests (80%+ coverage)
├── Dockerfile                     # Production container image
├── docker-compose.yml             # 1-command stack: API (:8000) + Streamlit (:8501) + Postgres + MLflow (:5000)
├── render.yaml                    # Cloud deployment blueprint (Render.com Docker Web Service)
├── start_local.ps1                # 1-command Windows local launcher
└── pyproject.toml
```

---

## Quickstart

### Option A — One-Command Docker Compose (Recommended for Production)
```bash
docker compose up --build
```
Services launched automatically:
- **FastAPI REST API & Interactive Web Demo UI:** `http://localhost:8000`
- **Swagger / OpenAPI Docs:** `http://localhost:8000/docs`
- **Streamlit HITL Review Console:** `http://localhost:8501`
- **MLflow Experiment Tracking UI:** `http://localhost:5000`
- **PostgreSQL 16 Database:** `localhost:5432`

### Option B — Local Python Execution (Zero Docker Required)
```bash
# 1. Generate sample dataset (already included, optional --download-cord for real CORD v2)
python scripts/prepare_dataset.py

# 2. Export ONNX FP32 & quantize INT8 models
python scripts/export_onnx.py

# 3. Run full benchmark & log to MLflow
python scripts/benchmark.py

# 4. Launch FastAPI + Integrated Web Demo UI
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 5. (Optional) Launch Streamlit HITL UI in a second terminal
streamlit run ui/hitl_app.py --server.port 8501
```
On Windows PowerShell, simply run `.\start_local.ps1` to launch both `:8000` and `:8501`.

### Option C — Cloud Deployment (Render.com / Railway / Hugging Face Spaces)
This repo includes [`render.yaml`](render.yaml) and [`Dockerfile`](Dockerfile):
1. Push the repository to GitHub.
2. In **Render.com**, click **New → Blueprint**, select your repo, and Render automatically deploys the Docker container with health checks at `/health` and the full Web Demo UI at `/`.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive Web Demo UI (Upload/Samples, Green/Red BBox Viewer, HITL Editor, Benchmarks) |
| `GET` | `/health` | Hardware telemetry (GPU/CPU, ORT execution providers, DB dialect) |
| `POST` | `/predict` | Upload receipt image or PDF -> preprocess, OCR, KIE, verify, persist to SQL DB |
| `POST` | `/predict/sample/{filename}` | 1-click inference on any built-in sample document |
| `GET` | `/documents` | Query stored documents (filter by `AUTO_APPROVED`, `NEEDS_REVIEW`, `MANUALLY_APPROVED`) |
| `GET` | `/documents/{id}/annotated` | Download green/red bounding-box verification overlay PNG |
| `POST` | `/review/{id}` | Submit HITL human corrections, re-verify math, update DB & write immutable `AuditLog` |
| `GET` | `/metrics` | Live SQL KPIs + latest benchmark report + Failure Taxonomy breakdown |
| `GET` | `/audit-logs` | Immutable audit trail of automated routing & human edits |

---

## MLOps & CI/CD

- **Linting:** `ruff check src ui scripts tests`
- **Testing:** `pytest --cov=src --cov-report=term-missing`
- **GitHub Actions:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs Ruff and Pytest on every push and PR.
- **MLflow UI:** `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000`

---

## 日本語サマリー（採用担当者様向け）

**DocVerify-Edge** は、外部APIに一切依存せず、汎用GPU（**NVIDIA GTX 1650 4GB VRAM**）またはCPU環境で完全オンプレミス動作する**レシート・請求書OCR抽出および自動検証（HITL）システム**です。

- **主な技術ポイント:**
  1. **OpenCV前処理パイプライン:** PDFレンダリング、傾き自動補正（精度約0.15°）、照明ムラ補正（CLAHE）、Laplacian分散によるピンボケ・低コントラスト検知。
  2. **推論最適化（ONNX Runtime / TensorRT）:** PyTorchモデルからのONNXエクスポートおよびINT8量子化を実装。PP-OCRv4エンドツーエンド環境において **Entity F1 94.70% を維持したまま P95レイテンシを18.2%削減** し、ピークメモリ約433MBで動作。
  3. **業務ロジック検証 & Human-in-the-Loop (HITL):** 項目別信頼度チェック（閾値0.85）と検算ルール（`品目合計 + 税 - 割引 == 合計`）を組み合わせ、問題のある項目だけを赤枠表示してオペレーターが最小工数で修正・承認できるUI（FastAPI内蔵WebデモおよびStreamlit）と監査ログ（PostgreSQL / SQLite）を実装。
  4. **MLOps・運用性:** `docker compose up --build` の1コマンドで FastAPI・Streamlit・PostgreSQL・MLflow を同時起動可能。GitHub Actions による `ruff` / `pytest` 自動CIも整備済みです。
