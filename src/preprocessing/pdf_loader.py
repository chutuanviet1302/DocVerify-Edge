"""Load receipt/invoice images from PNG/JPG/WEBP or PDF files and raw bytes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_PDF_EXTENSIONS = {".pdf"}


def _resize_to_max_dim(image_bgr: np.ndarray, max_dim: int) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    largest_side = max(height, width)
    if largest_side <= max_dim:
        return image_bgr
    scale = max_dim / float(largest_side)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _render_pdf_bytes_to_bgr(pdf_bytes: bytes, dpi: int = 200, page_index: int = 0) -> np.ndarray:
    pdf_doc = pdfium.PdfDocument(pdf_bytes)
    try:
        if len(pdf_doc) == 0:
            raise ValueError("PDF document contains zero pages.")
        if page_index >= len(pdf_doc):
            raise IndexError(f"Page index {page_index} out of range for {len(pdf_doc)}-page PDF.")
        page = pdf_doc[page_index]
        scale = dpi / 72.0
        pil_image = page.render(scale=scale).to_pil().convert("RGB")
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    finally:
        pdf_doc.close()


def load_document_image_from_bytes(
    raw_bytes: bytes,
    filename: str,
    max_image_dim: int = 1600,
    pdf_render_dpi: int = 200,
) -> np.ndarray:
    """Decode uploaded image or PDF bytes into a BGR uint8 OpenCV image."""
    if not raw_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    ext = Path(filename).suffix.lower()
    is_pdf = ext in SUPPORTED_PDF_EXTENSIONS or raw_bytes[:4] == b"%PDF"

    if is_pdf:
        image_bgr = _render_pdf_bytes_to_bgr(raw_bytes, dpi=pdf_render_dpi)
    else:
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Unable to decode image bytes for '{filename}'.")

    return _resize_to_max_dim(image_bgr, max_dim=max_image_dim)


def load_document_image(
    path: Path | str,
    max_image_dim: int = 1600,
    pdf_render_dpi: int = 200,
) -> np.ndarray:
    """Load an image or PDF file from disk into a BGR uint8 OpenCV array."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input document not found: {file_path}")
    return load_document_image_from_bytes(
        raw_bytes=file_path.read_bytes(),
        filename=file_path.name,
        max_image_dim=max_image_dim,
        pdf_render_dpi=pdf_render_dpi,
    )
