"""
Vision-based document field extraction using GPT-4o.

Flow:
  PIL Image → base64 encode → GPT-4o vision call with JSON schema prompt
           → parse JSON → hydrate Pydantic model → ExtractionResult
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
from typing import Any

from openai import AsyncOpenAI
from PIL import Image

from extractor.schemas import (
    DocumentType,
    ExtractionResult,
    GenericDocumentExtraction,
    InvoiceExtraction,
    LineItem,
    POItem,
    PurchaseOrderExtraction,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Extraction prompts
# ---------------------------------------------------------------------------

_INVOICE_SCHEMA = """{
  "vendor_name": "string|null",
  "vendor_name_confidence": 0.0,
  "invoice_number": "string|null",
  "invoice_number_confidence": 0.0,
  "invoice_date": "YYYY-MM-DD|null",
  "invoice_date_confidence": 0.0,
  "due_date": "YYYY-MM-DD|null",
  "due_date_confidence": 0.0,
  "line_items": [
    {
      "description": "string",
      "quantity": 0.0,
      "unit_price": 0.0,
      "total": 0.0,
      "confidence_score": 0.0
    }
  ],
  "line_items_confidence": 0.0,
  "subtotal": 0.0,
  "subtotal_confidence": 0.0,
  "tax": 0.0,
  "tax_confidence": 0.0,
  "total": 0.0,
  "total_confidence": 0.0,
  "currency": "USD",
  "currency_confidence": 0.0,
  "payment_terms": "string|null",
  "payment_terms_confidence": 0.0
}"""

_PO_SCHEMA = """{
  "po_number": "string|null",
  "po_number_confidence": 0.0,
  "buyer": "string|null",
  "buyer_confidence": 0.0,
  "vendor": "string|null",
  "vendor_confidence": 0.0,
  "items": [
    {
      "description": "string",
      "part_number": "string|null",
      "quantity": 0.0,
      "unit_price": 0.0,
      "total": 0.0,
      "confidence_score": 0.0
    }
  ],
  "items_confidence": 0.0,
  "delivery_date": "YYYY-MM-DD|null",
  "delivery_date_confidence": 0.0,
  "total_value": 0.0,
  "total_value_confidence": 0.0,
  "approver": "string|null",
  "approver_confidence": 0.0
}"""

_GENERIC_SCHEMA = """{
  "title": "string|null",
  "title_confidence": 0.0,
  "summary": "string|null",
  "summary_confidence": 0.0,
  "key_fields": {},
  "key_fields_confidence": 0.0,
  "document_type": "string",
  "document_type_confidence": 0.0
}"""

_SYSTEM_PROMPT = (
    "You are a document intelligence system specialised in extracting structured data "
    "from financial and procurement documents (invoices, purchase orders, receipts, tables). "
    "For every field you extract, rate your confidence from 0.0 (cannot read / not present) "
    "to 1.0 (completely certain). Use null for absent fields. "
    "Return ONLY valid JSON — no markdown fences, no extra keys, no commentary."
)


def _build_user_prompt(doc_type: DocumentType) -> str:
    schemas = {
        DocumentType.INVOICE: (_INVOICE_SCHEMA, "invoice"),
        DocumentType.PURCHASE_ORDER: (_PO_SCHEMA, "purchase order"),
        DocumentType.RECEIPT: (_INVOICE_SCHEMA, "receipt"),   # reuse invoice schema
        DocumentType.TABLE: (_GENERIC_SCHEMA, "table or report"),
        DocumentType.GENERAL: (_GENERIC_SCHEMA, "general document"),
    }
    schema, label = schemas.get(doc_type, (_GENERIC_SCHEMA, "document"))
    return (
        f"Extract all fields from this {label} image. "
        f"Return a JSON object matching exactly this structure:\n{schema}"
    )


def _image_to_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    fmt = image.format or "PNG"
    if fmt not in ("PNG", "JPEG", "WEBP", "GIF"):
        fmt = "PNG"
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _parse_json_response(raw: str) -> dict[str, Any]:
    """Strip markdown fences if model ignores instructions, then parse."""
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return json.loads(raw)


def _compute_overall_confidence(data: dict[str, Any]) -> float:
    scores = [v for k, v in data.items() if k.endswith("_confidence") and isinstance(v, (int, float))]
    if not scores:
        return 0.5
    return round(sum(scores) / len(scores), 4)


def _hydrate(doc_type: DocumentType, data: dict[str, Any]) -> (
    InvoiceExtraction | PurchaseOrderExtraction | GenericDocumentExtraction
):
    if doc_type in (DocumentType.INVOICE, DocumentType.RECEIPT):
        raw_items = data.pop("line_items", []) or []
        model = InvoiceExtraction(**data)
        model.line_items = [LineItem(**i) for i in raw_items if isinstance(i, dict)]
        return model

    if doc_type == DocumentType.PURCHASE_ORDER:
        raw_items = data.pop("items", []) or []
        model = PurchaseOrderExtraction(**data)
        model.items = [POItem(**i) for i in raw_items if isinstance(i, dict)]
        return model

    return GenericDocumentExtraction(**data)


# ---------------------------------------------------------------------------
# Classifier — ask GPT-4o to classify doc type before full extraction
# ---------------------------------------------------------------------------

_CLASSIFY_PROMPT = (
    "Look at this document image and classify it. "
    "Reply with exactly one word from: invoice, purchase_order, receipt, table, general."
)


async def _classify_document(client: AsyncOpenAI, b64: str, mime: str) -> DocumentType:
    resp = await client.chat.completions.create(
        model="gpt-4o",
        max_tokens=10,
        messages=[
            {"role": "system", "content": "You classify financial documents."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "low"}},
                    {"type": "text", "text": _CLASSIFY_PROMPT},
                ],
            },
        ],
    )
    label = resp.choices[0].message.content.strip().lower().replace("-", "_")
    try:
        return DocumentType(label)
    except ValueError:
        return DocumentType.GENERAL


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class VisionExtractor:
    """
    Extract structured data from a PIL Image using GPT-4o.

    Usage::

        extractor = VisionExtractor(api_key="sk-...")
        result = await extractor.extract(image, filename="invoice.png")
    """

    def __init__(self, api_key: str, model: str = "gpt-4o") -> None:
        self._client = AsyncOpenAI(api_key=api_key)
        self._model = model

    async def extract(
        self,
        image: Image.Image,
        filename: str = "document",
        doc_type: DocumentType | None = None,
        extraction_id: str | None = None,
    ) -> ExtractionResult:
        t0 = time.perf_counter()

        mime = "image/png" if (image.format or "PNG").upper() == "PNG" else "image/jpeg"
        b64 = _image_to_b64(image)

        # Auto-classify if caller didn't specify
        if doc_type is None:
            doc_type = await _classify_document(self._client, b64, mime)
            logger.debug("Classified %s as %s", filename, doc_type)

        user_prompt = _build_user_prompt(doc_type)

        resp = await self._client.chat.completions.create(
            model=self._model,
            max_tokens=2048,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime};base64,{b64}",
                                "detail": "high",
                            },
                        },
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ],
        )

        raw_content = resp.choices[0].message.content or "{}"
        try:
            data = _parse_json_response(raw_content)
        except json.JSONDecodeError as exc:
            logger.error("Failed to parse model response: %s\nRaw: %s", exc, raw_content[:500])
            data = {}

        overall = _compute_overall_confidence(data)

        try:
            hydrated = _hydrate(doc_type, data)
        except Exception as exc:
            logger.error("Failed to hydrate model for %s: %s", doc_type, exc)
            hydrated = GenericDocumentExtraction(
                title=filename,
                summary="Extraction failed — see logs",
                document_type=doc_type.value,
                document_type_confidence=1.0,
            )
            overall = 0.0

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return ExtractionResult(
            extraction_id=extraction_id,
            filename=filename,
            document_type=doc_type,
            data=hydrated,
            overall_confidence=overall,
            processing_time_ms=round(elapsed_ms, 2),
        )

    async def extract_pages(
        self,
        images: list[Image.Image],
        filename: str = "document",
        doc_type: DocumentType | None = None,
        extraction_id: str | None = None,
    ) -> ExtractionResult:
        """
        Extract from a multi-page document.

        Strategy: classify on page 1, extract each page, merge results
        (first non-null value wins; line_items/items are concatenated).
        """
        if not images:
            raise ValueError("images list is empty")

        t0 = time.perf_counter()
        mime = "image/png"
        b64_p1 = _image_to_b64(images[0])

        if doc_type is None:
            doc_type = await _classify_document(self._client, b64_p1, mime)

        # Extract all pages concurrently
        import asyncio
        tasks = [
            self.extract(img, filename=f"{filename}[p{i+1}]", doc_type=doc_type)
            for i, img in enumerate(images)
        ]
        page_results: list[ExtractionResult] = await asyncio.gather(*tasks)

        merged = _merge_results(doc_type, page_results)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return ExtractionResult(
            extraction_id=extraction_id,
            filename=filename,
            document_type=doc_type,
            data=merged,
            overall_confidence=round(
                sum(r.overall_confidence for r in page_results) / len(page_results), 4
            ),
            processing_time_ms=round(elapsed_ms, 2),
            page_count=len(images),
        )


def _merge_results(
    doc_type: DocumentType,
    results: list[ExtractionResult],
) -> InvoiceExtraction | PurchaseOrderExtraction | GenericDocumentExtraction:
    """Merge per-page extractions: first non-null scalar wins; lists concatenate."""
    if not results:
        return GenericDocumentExtraction()

    if doc_type in (DocumentType.INVOICE, DocumentType.RECEIPT):
        merged = InvoiceExtraction()
        for r in results:
            d = r.data
            if not isinstance(d, InvoiceExtraction):
                continue
            for field in d.model_fields:
                if field == "line_items":
                    merged.line_items.extend(d.line_items)
                elif not field.endswith("_confidence"):
                    if getattr(merged, field) is None and getattr(d, field) is not None:
                        setattr(merged, field, getattr(d, field))
                        conf_field = f"{field}_confidence"
                        if hasattr(merged, conf_field):
                            setattr(merged, conf_field, getattr(d, conf_field))
        return merged

    if doc_type == DocumentType.PURCHASE_ORDER:
        merged = PurchaseOrderExtraction()
        for r in results:
            d = r.data
            if not isinstance(d, PurchaseOrderExtraction):
                continue
            for field in d.model_fields:
                if field == "items":
                    merged.items.extend(d.items)
                elif not field.endswith("_confidence"):
                    if getattr(merged, field) is None and getattr(d, field) is not None:
                        setattr(merged, field, getattr(d, field))
                        conf_field = f"{field}_confidence"
                        if hasattr(merged, conf_field):
                            setattr(merged, conf_field, getattr(d, conf_field))
        return merged

    # Generic — merge key_fields dict, first non-null title/summary wins
    merged = GenericDocumentExtraction()
    for r in results:
        d = r.data
        if not isinstance(d, GenericDocumentExtraction):
            continue
        if merged.title is None:
            merged.title = d.title
            merged.title_confidence = d.title_confidence
        if merged.summary is None:
            merged.summary = d.summary
            merged.summary_confidence = d.summary_confidence
        merged.key_fields.update(d.key_fields)
    return merged
