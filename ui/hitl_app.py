"""DocVerify-Edge Streamlit Human-in-the-Loop (HITL) Review & Analytics Dashboard.

Launch locally:
    streamlit run ui/hitl_app.py --server.port 8501
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

API_BASE_URL = os.getenv("DOCVERIFY_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="DocVerify-Edge · HITL Review Console",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)


def api_get(path: str, params: dict[str, Any] | None = None) -> Any:
    with httpx.Client(base_url=API_BASE_URL, timeout=60.0) as client:
        resp = client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()


def api_get_bytes(path: str) -> bytes:
    with httpx.Client(base_url=API_BASE_URL, timeout=30.0) as client:
        resp = client.get(path)
        resp.raise_for_status()
        return resp.content


def api_post_json(path: str, payload: dict[str, Any]) -> Any:
    with httpx.Client(base_url=API_BASE_URL, timeout=60.0) as client:
        resp = client.post(path, json=payload)
        resp.raise_for_status()
        return resp.json()


def api_post_file(file_bytes: bytes, filename: str, backend: str) -> Any:
    with httpx.Client(base_url=API_BASE_URL, timeout=120.0) as client:
        files = {"file": (filename, file_bytes)}
        data = {"backend": backend}
        resp = client.post("/predict", files=files, data=data)
        resp.raise_for_status()
        return resp.json()


def render_document_inspector(doc: dict[str, Any]) -> None:
    """Display annotated receipt image on left and red-flagged HITL JSON edit form on right."""
    col_img, col_form = st.columns([1.05, 1.15], gap="large")

    verification = doc["verification"]
    extracted = doc["extracted"]
    flagged_fields = set(verification.get("flagged_fields") or [])
    flag_reasons = verification.get("flag_reasons") or {}

    with col_img:
        st.subheader(f"Document #{doc['id']} · {doc['filename']}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Confidence", f"{verification['overall_confidence'] * 100:.1f}%")
        m2.metric("Latency", f"{doc['latency_ms']:.0f} ms")
        m3.metric("Blur Score", f"{doc['blur_score']:.1f}")
        m4.metric("Deskew", f"{doc['skew_angle_deg']:+.1f}°")

        view_mode = st.radio(
            "Image View",
            ["Annotated (Green=OK / Red=Review)", "Original"],
            horizontal=True,
            key=f"view_mode_{doc['id']}",
        )
        img_path = (
            doc["annotated_image_url"]
            if view_mode.startswith("Annotated")
            else doc["original_image_url"]
        )
        if img_path:
            st.image(api_get_bytes(img_path), use_container_width=True)

        if doc.get("preprocessing_warnings"):
            for warn in doc["preprocessing_warnings"]:
                st.warning(warn)

    with col_form:
        status = doc["status"]
        if status == "NEEDS_REVIEW":
            st.error(f"Status: **NEEDS_REVIEW** — Flagged fields: `{', '.join(sorted(flagged_fields))}`")
        else:
            st.success(f"Status: **{status}**")

        arith = verification["arithmetic"]
        math_msg = (
            f"sum(items)={arith['items_sum']:.2f} + tax={arith['tax']:.2f}"
            f" - discount={arith['discount']:.2f} = **{arith['expected_total']:.2f}**"
            f" vs Total **{arith['extracted_total']}**"
        )
        if arith["is_consistent"]:
            st.info(f"Arithmetic Cross-Check PASSED: {math_msg}")
        else:
            st.error(f"Arithmetic Cross-Check FAILED: {math_msg} (diff={arith['discrepancy']})")

        with st.form(key=f"hitl_edit_form_{doc['id']}"):
            def field_label(base: str, key: str) -> str:
                prefix = "🔴 [FIX] " if key in flagged_fields else "🟢 "
                conf = extracted.get("field_confidences", {}).get(key)
                suffix = f" ({conf * 100:.0f}%)" if conf is not None else ""
                return f"{prefix}{base}{suffix}"

            merchant = st.text_input(
                field_label("Merchant Name", "merchant_name"),
                value=extracted.get("merchant_name") or "",
            )
            if "merchant_name" in flag_reasons:
                st.caption(" / ".join(flag_reasons["merchant_name"]))

            c_date, c_rev = st.columns(2)
            date_val = c_date.text_input(
                field_label("Date (YYYY-MM-DD)", "date"),
                value=extracted.get("date") or "",
            )
            reviewer = c_rev.text_input("Reviewer", value="operator_hitl")

            st.markdown(f"**{field_label('Line Items', 'line_items')}**")
            if "line_items" in flag_reasons:
                st.caption(" / ".join(flag_reasons["line_items"]))

            items_df = pd.DataFrame(
                extracted.get("line_items")
                or [{"name": "ITEM", "quantity": 1, "unit_price": 0.0, "line_total": 0.0}]
            )
            editable_cols = [c for c in ["name", "quantity", "unit_price", "line_total"] if c in items_df.columns]
            edited_df = st.data_editor(
                items_df[editable_cols],
                num_rows="dynamic",
                use_container_width=True,
                key=f"items_editor_{doc['id']}",
            )

            c_sub, c_tax, c_disc, c_tot = st.columns(4)
            subtotal_val = c_sub.number_input(
                field_label("Subtotal", "subtotal"),
                value=float(extracted.get("subtotal") or 0.0),
                step=0.01,
            )
            tax_val = c_tax.number_input(
                field_label("Tax", "tax"),
                value=float(extracted.get("tax") or 0.0),
                step=0.01,
            )
            discount_val = c_disc.number_input(
                "Discount",
                value=float(extracted.get("discount") or 0.0),
                step=0.01,
            )
            total_val = c_tot.number_input(
                field_label("Total", "total"),
                value=float(extracted.get("total") or 0.0),
                step=0.01,
            )
            if "total" in flag_reasons:
                st.caption(" / ".join(flag_reasons["total"]))

            notes = st.text_input("Review Notes", value="Verified flagged fields against receipt image.")
            submitted = st.form_submit_button("✅ Confirm & Save to SQL Database", type="primary")

            if submitted:
                cleaned_items = []
                for _, row in edited_df.iterrows():
                    if not str(row.get("name", "")).strip():
                        continue
                    cleaned_items.append(
                        {
                            "name": str(row["name"]).strip(),
                            "quantity": max(1, int(row.get("quantity", 1))),
                            "unit_price": float(row.get("unit_price", 0.0)),
                            "line_total": float(row.get("line_total", 0.0)),
                            "confidence": 1.0,
                        }
                    )
                review_payload = {
                    "merchant_name": merchant.strip() or None,
                    "date": date_val.strip() or None,
                    "line_items": cleaned_items,
                    "subtotal": subtotal_val,
                    "tax": tax_val,
                    "discount": discount_val,
                    "total": total_val,
                    "reviewer": reviewer.strip() or "operator_hitl",
                    "notes": notes,
                    "approve": True,
                }
                updated = api_post_json(f"/review/{doc['id']}", review_payload)
                st.session_state["active_doc"] = updated
                st.success(f"Document #{updated['id']} updated to **{updated['status']}** & Audit Log written!")
                st.rerun()


def main() -> None:
    st.title("🧾 DocVerify-Edge · HITL Verification Console")
    st.caption(f"Connected API: `{API_BASE_URL}` · On-Premise Receipt/Invoice OCR & Verification")

    try:
        health = api_get("/health")
        st.sidebar.success(
            f"API Online · {health['gpu_name'] or 'Edge CPU'} ({health['database_dialect']})"
        )
    except Exception as exc:
        st.error(
            f"Cannot connect to DocVerify-Edge API at `{API_BASE_URL}` ({exc}). "
            "Start the API with `uvicorn src.api.main:app --port 8000`."
        )
        return

    page = st.sidebar.radio(
        "Workspace",
        ["1. Upload & Extract", "2. HITL Review Queue", "3. Benchmarks & Failure Taxonomy"],
    )
    backend = st.sidebar.selectbox(
        "Inference Backend",
        ["onnx_fp32", "onnx_int8", "pytorch_fp32", "trt_fp16"],
        index=0,
    )

    if page.startswith("1."):
        up_col, sample_col = st.columns([1.2, 1.0])
        with up_col:
            uploaded = st.file_uploader(
                "Upload receipt image or PDF",
                type=["png", "jpg", "jpeg", "webp", "pdf"],
            )
            if uploaded is not None and st.button("Run Extraction Pipeline", type="primary"):
                with st.spinner("Running OpenCV preprocessing → OCR → KIE → Verification..."):
                    st.session_state["active_doc"] = api_post_file(
                        uploaded.getvalue(), uploaded.name, backend
                    )

        with sample_col:
            samples = api_get("/samples")
            if samples:
                labels = {
                    f"{s['filename']} [{s['degradation']}]": s["filename"] for s in samples
                }
                chosen = st.selectbox("Or test a built-in sample receipt", list(labels.keys()))
                if st.button("Run Selected Sample"):
                    with st.spinner("Running sample through DocVerify-Edge..."):
                        with httpx.Client(base_url=API_BASE_URL, timeout=120.0) as client:
                            r = client.post(
                                f"/predict/sample/{labels[chosen]}",
                                params={"backend": backend},
                            )
                            r.raise_for_status()
                            st.session_state["active_doc"] = r.json()

        if "active_doc" in st.session_state:
            st.divider()
            render_document_inspector(st.session_state["active_doc"])

    elif page.startswith("2."):
        status_filter = st.selectbox(
            "Filter Queue by Status",
            ["NEEDS_REVIEW", "ALL", "AUTO_APPROVED", "MANUALLY_APPROVED"],
            index=0,
        )
        docs = api_get("/documents", params={"status": status_filter, "limit": 100})
        if not docs:
            st.info(f"No documents in queue with status `{status_filter}`.")
            return

        df = pd.DataFrame(docs)
        st.dataframe(
            df[["id", "filename", "merchant_name", "total_amount", "overall_confidence", "latency_ms", "status", "flagged_fields"]],
            use_container_width=True,
        )
        doc_ids = [d["id"] for d in docs]
        selected_id = st.selectbox("Select Document ID to Review", doc_ids)
        detail = api_get(f"/documents/{selected_id}")
        st.divider()
        render_document_inspector(detail)

    else:
        metrics = api_get("/metrics")
        live = metrics["live_db"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("DB Documents", live["total_documents"])
        k2.metric("Live Auto-Approval Rate", f"{live['auto_approval_rate']}%")
        k3.metric("Pending Review", live["needs_review_count"])
        k4.metric("Avg Latency", f"{live['avg_latency_ms']} ms")

        suite_choice = st.radio(
            "Benchmark Suite",
            ["Multi-Layout Stress-Test", "Real CORD v2 (100 Photos)"],
            horizontal=True,
        )
        is_cord = suite_choice.startswith("Real CORD")
        bench = metrics.get("cord_benchmark_report" if is_cord else "benchmark_report")
        tax = metrics.get("cord_failure_taxonomy" if is_cord else "failure_taxonomy")
        if bench:
            st.subheader(f"Inference Optimization Benchmark — {suite_choice} ({bench['num_samples']} docs)")
            bench_df = pd.DataFrame(bench["backends"])
            st.dataframe(bench_df, use_container_width=True)
            measured = bench_df.dropna(subset=["mean_latency_ms"])
            if not measured.empty:
                fig = px.bar(
                    measured,
                    x="backend",
                    y="mean_latency_ms",
                    color="precision",
                    title="Mean Inference Latency per Receipt (ms)",
                    text_auto=".1f",
                )
                st.plotly_chart(fig, use_container_width=True)

        if tax and tax.get("summary"):
            st.subheader("Failure Taxonomy Breakdown")
            tax_df = pd.DataFrame(tax["summary"])
            fig_tax = px.bar(
                tax_df,
                x="category",
                y="count",
                text="percentage",
                title="Root-Cause Failure Distribution (%)",
            )
            st.plotly_chart(fig_tax, use_container_width=True)


if __name__ == "__main__":
    main()
