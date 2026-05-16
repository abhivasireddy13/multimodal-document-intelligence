"""
Tests for extraction logic, confidence scoring, and human-review triggering.

GPT-4o calls are mocked via pytest-mock so tests run without an API key or
network access. Each fixture provides a realistic model response payload.
"""

from __future__ import annotations

import asyncio
import io
import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from extractor.schemas import (
    DocumentType,
    ExtractionResult,
    GenericDocumentExtraction,
    InvoiceExtraction,
    PurchaseOrderExtraction,
)
from extractor.vision_extractor import VisionExtractor, _compute_overall_confidence, _hydrate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_image(width: int = 800, height: int = 1100, color: str = "white") -> Image.Image:
    return Image.new("RGB", (width, height), color=color)


def mock_openai_response(content: str) -> MagicMock:
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


INVOICE_PAYLOAD = {
    "vendor_name": "Acme Corp",
    "vendor_name_confidence": 0.97,
    "invoice_number": "INV-2024-001",
    "invoice_number_confidence": 0.99,
    "invoice_date": "2024-01-15",
    "invoice_date_confidence": 0.95,
    "due_date": "2024-02-15",
    "due_date_confidence": 0.90,
    "line_items": [
        {
            "description": "Cloud Services - Jan",
            "quantity": 1,
            "unit_price": 2500.00,
            "total": 2500.00,
            "confidence_score": 0.92,
        },
        {
            "description": "Support Package",
            "quantity": 1,
            "unit_price": 500.00,
            "total": 500.00,
            "confidence_score": 0.88,
        },
    ],
    "line_items_confidence": 0.90,
    "subtotal": 3000.00,
    "subtotal_confidence": 0.96,
    "tax": 270.00,
    "tax_confidence": 0.94,
    "total": 3270.00,
    "total_confidence": 0.98,
    "currency": "USD",
    "currency_confidence": 0.99,
    "payment_terms": "Net 30",
    "payment_terms_confidence": 0.85,
}

LOW_CONFIDENCE_PAYLOAD = {
    "vendor_name": "Unknown",
    "vendor_name_confidence": 0.45,
    "invoice_number": None,
    "invoice_number_confidence": 0.30,
    "invoice_date": None,
    "invoice_date_confidence": 0.20,
    "due_date": None,
    "due_date_confidence": 0.15,
    "line_items": [],
    "line_items_confidence": 0.10,
    "subtotal": None,
    "subtotal_confidence": 0.10,
    "tax": None,
    "tax_confidence": 0.10,
    "total": None,
    "total_confidence": 0.20,
    "currency": "USD",
    "currency_confidence": 0.60,
    "payment_terms": None,
    "payment_terms_confidence": 0.10,
}

PO_PAYLOAD = {
    "po_number": "PO-2024-0099",
    "po_number_confidence": 0.98,
    "buyer": "MegaCorp Inc",
    "buyer_confidence": 0.96,
    "vendor": "Acme Supplies",
    "vendor_confidence": 0.95,
    "items": [
        {
            "description": "Steel Rods 10mm",
            "part_number": "SR-10-500",
            "quantity": 500,
            "unit_price": 2.50,
            "total": 1250.00,
            "confidence_score": 0.91,
        }
    ],
    "items_confidence": 0.91,
    "delivery_date": "2024-03-01",
    "delivery_date_confidence": 0.88,
    "total_value": 1250.00,
    "total_value_confidence": 0.97,
    "approver": "Jane Smith",
    "approver_confidence": 0.80,
}

GENERIC_PAYLOAD = {
    "title": "Q4 2023 Financial Summary",
    "title_confidence": 0.92,
    "summary": "Quarterly financial report covering revenue, expenses and EBITDA.",
    "summary_confidence": 0.88,
    "key_fields": {"revenue": "4.2M", "ebitda_margin": "23%"},
    "key_fields_confidence": 0.75,
    "document_type": "financial_report",
    "document_type_confidence": 0.90,
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def extractor() -> VisionExtractor:
    return VisionExtractor(api_key="sk-test-fake-key")


# ---------------------------------------------------------------------------
# Unit tests — schema models
# ---------------------------------------------------------------------------

class TestSchemas:
    def test_invoice_human_review_flag_when_low_confidence(self):
        invoice = InvoiceExtraction(**LOW_CONFIDENCE_PAYLOAD)
        result = ExtractionResult(
            document_type=DocumentType.INVOICE,
            data=invoice,
            overall_confidence=0.25,
        )
        assert result.needs_human_review is True

    def test_invoice_no_review_flag_when_high_confidence(self):
        invoice = InvoiceExtraction(**INVOICE_PAYLOAD)
        result = ExtractionResult(
            document_type=DocumentType.INVOICE,
            data=invoice,
            overall_confidence=0.95,
        )
        assert result.needs_human_review is False

    def test_invoice_review_triggered_by_single_low_field(self):
        payload = dict(INVOICE_PAYLOAD)
        payload["invoice_number_confidence"] = 0.50   # drop one field
        invoice = InvoiceExtraction(**payload)
        result = ExtractionResult(
            document_type=DocumentType.INVOICE,
            data=invoice,
            overall_confidence=0.92,
        )
        assert result.needs_human_review is True

    def test_purchase_order_schema_roundtrip(self):
        po = PurchaseOrderExtraction(**PO_PAYLOAD)
        assert po.po_number == "PO-2024-0099"
        assert len(po.items) == 1
        assert po.items[0].part_number == "SR-10-500"

    def test_confidence_score_clamped_to_range(self):
        with pytest.raises(Exception):
            InvoiceExtraction(vendor_name_confidence=1.5)

    def test_line_items_default_empty(self):
        inv = InvoiceExtraction()
        assert inv.line_items == []

    def test_extraction_result_processing_time_default(self):
        result = ExtractionResult(
            document_type=DocumentType.GENERAL,
            data=GenericDocumentExtraction(**GENERIC_PAYLOAD),
            overall_confidence=0.88,
        )
        assert result.processing_time_ms == 0.0
        assert result.page_count == 1


# ---------------------------------------------------------------------------
# Unit tests — helper functions
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_compute_overall_confidence_averages_scores(self):
        data = {"vendor_name_confidence": 0.8, "total_confidence": 0.6, "vendor_name": "ACME"}
        score = _compute_overall_confidence(data)
        assert abs(score - 0.7) < 0.001

    def test_compute_overall_confidence_empty_data(self):
        assert _compute_overall_confidence({}) == 0.5

    def test_hydrate_invoice(self):
        data = dict(INVOICE_PAYLOAD)
        model = _hydrate(DocumentType.INVOICE, data)
        assert isinstance(model, InvoiceExtraction)
        assert model.vendor_name == "Acme Corp"
        assert len(model.line_items) == 2

    def test_hydrate_purchase_order(self):
        data = dict(PO_PAYLOAD)
        model = _hydrate(DocumentType.PURCHASE_ORDER, data)
        assert isinstance(model, PurchaseOrderExtraction)
        assert model.approver == "Jane Smith"

    def test_hydrate_generic(self):
        data = dict(GENERIC_PAYLOAD)
        model = _hydrate(DocumentType.GENERAL, data)
        assert isinstance(model, GenericDocumentExtraction)
        assert "revenue" in model.key_fields


# ---------------------------------------------------------------------------
# Integration tests — VisionExtractor (mocked OpenAI)
# ---------------------------------------------------------------------------

class TestVisionExtractor:
    @pytest.mark.asyncio
    async def test_extract_invoice(self, extractor: VisionExtractor):
        with patch.object(extractor._client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_openai_response(json.dumps(INVOICE_PAYLOAD))

            result = await extractor.extract(make_image(), filename="invoice.png", doc_type=DocumentType.INVOICE)

        assert result.document_type == DocumentType.INVOICE
        assert isinstance(result.data, InvoiceExtraction)
        assert result.data.vendor_name == "Acme Corp"
        assert result.overall_confidence > 0.8
        assert result.needs_human_review is False

    @pytest.mark.asyncio
    async def test_extract_purchase_order(self, extractor: VisionExtractor):
        with patch.object(extractor._client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_openai_response(json.dumps(PO_PAYLOAD))

            result = await extractor.extract(make_image(), filename="po.png", doc_type=DocumentType.PURCHASE_ORDER)

        assert isinstance(result.data, PurchaseOrderExtraction)
        assert result.data.po_number == "PO-2024-0099"

    @pytest.mark.asyncio
    async def test_extract_triggers_human_review_on_low_confidence(self, extractor: VisionExtractor):
        with patch.object(extractor._client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_openai_response(json.dumps(LOW_CONFIDENCE_PAYLOAD))

            result = await extractor.extract(make_image(), filename="blurry.png", doc_type=DocumentType.INVOICE)

        assert result.needs_human_review is True

    @pytest.mark.asyncio
    async def test_extract_auto_classify_calls_api_twice(self, extractor: VisionExtractor):
        """When doc_type is None, classifier call + extraction call = 2 API calls."""
        with patch.object(extractor._client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
            # First call → classifier ("invoice"), second call → extraction
            mock_create.side_effect = [
                mock_openai_response("invoice"),
                mock_openai_response(json.dumps(INVOICE_PAYLOAD)),
            ]
            result = await extractor.extract(make_image(), filename="unknown.png")

        assert mock_create.call_count == 2
        assert result.document_type == DocumentType.INVOICE

    @pytest.mark.asyncio
    async def test_extract_handles_malformed_json(self, extractor: VisionExtractor):
        """Malformed model response should not raise — falls back to empty GenericDocument."""
        with patch.object(extractor._client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_openai_response("not json at all @@@@")

            result = await extractor.extract(make_image(), filename="bad.png", doc_type=DocumentType.INVOICE)

        assert result.needs_human_review is True
        assert result.overall_confidence == 0.0

    @pytest.mark.asyncio
    async def test_extract_handles_markdown_fenced_json(self, extractor: VisionExtractor):
        """Model sometimes wraps JSON in ```json ... ``` — should still parse."""
        fenced = f"```json\n{json.dumps(GENERIC_PAYLOAD)}\n```"
        with patch.object(extractor._client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_openai_response(fenced)

            result = await extractor.extract(make_image(), filename="generic.png", doc_type=DocumentType.GENERAL)

        assert isinstance(result.data, GenericDocumentExtraction)
        assert result.data.title == "Q4 2023 Financial Summary"

    @pytest.mark.asyncio
    async def test_extract_pages_merges_line_items(self, extractor: VisionExtractor):
        """Multi-page invoice: line_items from all pages are concatenated."""
        page1_payload = dict(INVOICE_PAYLOAD)
        page2_payload = dict(INVOICE_PAYLOAD)
        page2_payload["line_items"] = [
            {"description": "Consulting Fee", "quantity": 10, "unit_price": 150, "total": 1500, "confidence_score": 0.9}
        ]
        page2_payload["vendor_name"] = None  # page 2 doesn't repeat header

        with patch.object(extractor._client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
            mock_create.side_effect = [
                # classify page 1
                mock_openai_response("invoice"),
                # extract page 1
                mock_openai_response(json.dumps(page1_payload)),
                # extract page 2
                mock_openai_response(json.dumps(page2_payload)),
            ]
            result = await extractor.extract_pages(
                [make_image(), make_image()],
                filename="multi.pdf",
            )

        assert result.page_count == 2
        assert isinstance(result.data, InvoiceExtraction)
        assert len(result.data.line_items) == 3   # 2 from page1 + 1 from page2

    @pytest.mark.asyncio
    async def test_extract_records_processing_time(self, extractor: VisionExtractor):
        with patch.object(extractor._client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_openai_response(json.dumps(INVOICE_PAYLOAD))
            result = await extractor.extract(make_image(), doc_type=DocumentType.INVOICE)

        assert result.processing_time_ms > 0

    @pytest.mark.asyncio
    async def test_extract_generic_document(self, extractor: VisionExtractor):
        with patch.object(extractor._client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_openai_response(json.dumps(GENERIC_PAYLOAD))
            result = await extractor.extract(make_image(), doc_type=DocumentType.GENERAL)

        assert isinstance(result.data, GenericDocumentExtraction)
        assert result.data.key_fields.get("revenue") == "4.2M"
