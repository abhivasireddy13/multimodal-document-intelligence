"""
PDF → PIL Image(s) pipeline.

Strategy:
  1. Try pdfplumber to extract text (fast, no vision cost).
  2. If average text per page < TEXT_THRESHOLD chars, fall back to pdf2image
     (renders each page as a high-res PNG for GPT-4o).
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import NamedTuple

import pdfplumber
from pdf2image import convert_from_bytes, convert_from_path
from PIL import Image

logger = logging.getLogger(__name__)

TEXT_THRESHOLD = 50          # chars/page below which we switch to vision
DEFAULT_DPI = 200            # balances quality vs token cost for GPT-4o
MAX_IMAGE_SIDE = 2048        # GPT-4o high-detail cap


class PDFExtractionResult(NamedTuple):
    images: list[Image.Image]
    text_per_page: list[str]   # populated only on text path
    used_vision: bool
    page_count: int


def _resize_if_needed(img: Image.Image) -> Image.Image:
    """Downscale so the longest side ≤ MAX_IMAGE_SIDE (preserves aspect ratio)."""
    w, h = img.size
    longest = max(w, h)
    if longest <= MAX_IMAGE_SIDE:
        return img
    scale = MAX_IMAGE_SIDE / longest
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def _extract_text_with_pdfplumber(source: bytes | Path) -> list[str]:
    """Return per-page text strings (empty string if no text on that page)."""
    pages: list[str] = []
    try:
        ctx = (
            pdfplumber.open(source)
            if isinstance(source, Path)
            else pdfplumber.open(source)  # pdfplumber accepts file-like via io.BytesIO
        )
        with ctx as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                pages.append(text)
    except Exception as exc:
        logger.warning("pdfplumber failed: %s", exc)
    return pages


def _render_pdf_to_images(source: bytes | Path, dpi: int = DEFAULT_DPI) -> list[Image.Image]:
    """Render all pages to PIL Images via pdf2image (poppler required)."""
    try:
        if isinstance(source, bytes):
            pil_images = convert_from_bytes(source, dpi=dpi, fmt="png")
        else:
            pil_images = convert_from_path(str(source), dpi=dpi, fmt="png")
        return [_resize_if_needed(img) for img in pil_images]
    except Exception as exc:
        raise RuntimeError(f"pdf2image rendering failed: {exc}") from exc


def _is_text_sufficient(pages: list[str]) -> bool:
    if not pages:
        return False
    avg_chars = sum(len(p) for p in pages) / len(pages)
    return avg_chars >= TEXT_THRESHOLD


def _text_pages_to_images(pages: list[str]) -> list[Image.Image]:
    """
    Convert extracted text pages to minimal PIL Images so the downstream
    pipeline stays uniform (one Image per page). The image carries the
    text as metadata; callers that detect used_vision=False should use the
    raw text instead of vision.
    """
    from PIL import ImageDraw, ImageFont

    images: list[Image.Image] = []
    for text in pages:
        img = Image.new("RGB", (800, 1100), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
        draw.text((20, 20), text[:3000], fill=(0, 0, 0), font=font)
        images.append(img)
    return images


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def process_pdf_bytes(data: bytes, dpi: int = DEFAULT_DPI) -> PDFExtractionResult:
    """
    Process a PDF from raw bytes.

    Returns PDFExtractionResult with images ready for the vision extractor
    (or raw text pages if text extraction was sufficient).
    """
    import io

    text_pages = _extract_text_with_pdfplumber(io.BytesIO(data))

    if _is_text_sufficient(text_pages):
        logger.info(
            "Text extraction sufficient (%d pages, avg %.0f chars/page) — skipping vision",
            len(text_pages),
            sum(len(p) for p in text_pages) / max(len(text_pages), 1),
        )
        images = _text_pages_to_images(text_pages)
        return PDFExtractionResult(
            images=images,
            text_per_page=text_pages,
            used_vision=False,
            page_count=len(text_pages),
        )

    logger.info("Text insufficient — rendering PDF to images at %d DPI", dpi)
    images = _render_pdf_to_images(data, dpi=dpi)
    return PDFExtractionResult(
        images=images,
        text_per_page=[],
        used_vision=True,
        page_count=len(images),
    )


def process_pdf_path(path: str | Path, dpi: int = DEFAULT_DPI) -> PDFExtractionResult:
    """Process a PDF from a file path."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    data = path.read_bytes()
    return process_pdf_bytes(data, dpi=dpi)


def process_image_file(path: str | Path) -> list[Image.Image]:
    """Load a PNG/JPG/WEBP image file as a single-element list."""
    img = Image.open(path)
    img.load()   # force decode before file handle closes
    return [_resize_if_needed(img)]
