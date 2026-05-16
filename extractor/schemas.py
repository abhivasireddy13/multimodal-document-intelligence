from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class DocumentType(str, Enum):
    INVOICE = "invoice"
    PURCHASE_ORDER = "purchase_order"
    RECEIPT = "receipt"
    TABLE = "table"
    GENERAL = "general"


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------

class ConfidenceFloat(float):
    """Float clamped to [0.0, 1.0]."""

    @classmethod
    def __get_validators__(cls):
        yield cls._validate

    @classmethod
    def _validate(cls, v: Any) -> float:
        v = float(v)
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {v}")
        return v


# ---------------------------------------------------------------------------
# Line item sub-models
# ---------------------------------------------------------------------------

class LineItem(BaseModel):
    description: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    total: float | None = None
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)


class POItem(BaseModel):
    description: str | None = None
    part_number: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    total: float | None = None
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Document-specific extraction models
# ---------------------------------------------------------------------------

class InvoiceExtraction(BaseModel):
    vendor_name: str | None = None
    vendor_name_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    invoice_number: str | None = None
    invoice_number_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    invoice_date: str | None = None          # ISO-8601 string; parsed downstream
    invoice_date_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    due_date: str | None = None
    due_date_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    line_items: list[LineItem] = Field(default_factory=list)
    line_items_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    subtotal: float | None = None
    subtotal_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    tax: float | None = None
    tax_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    total: float | None = None
    total_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    currency: str | None = None
    currency_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    payment_terms: str | None = None
    payment_terms_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    def confidence_scores(self) -> list[float]:
        return [
            self.vendor_name_confidence,
            self.invoice_number_confidence,
            self.invoice_date_confidence,
            self.due_date_confidence,
            self.line_items_confidence,
            self.subtotal_confidence,
            self.tax_confidence,
            self.total_confidence,
            self.currency_confidence,
            self.payment_terms_confidence,
        ]


class PurchaseOrderExtraction(BaseModel):
    po_number: str | None = None
    po_number_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    buyer: str | None = None
    buyer_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    vendor: str | None = None
    vendor_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    items: list[POItem] = Field(default_factory=list)
    items_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    delivery_date: str | None = None
    delivery_date_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    total_value: float | None = None
    total_value_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    approver: str | None = None
    approver_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    def confidence_scores(self) -> list[float]:
        return [
            self.po_number_confidence,
            self.buyer_confidence,
            self.vendor_confidence,
            self.items_confidence,
            self.delivery_date_confidence,
            self.total_value_confidence,
            self.approver_confidence,
        ]


class GenericDocumentExtraction(BaseModel):
    title: str | None = None
    title_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    summary: str | None = None
    summary_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    key_fields: dict[str, Any] = Field(default_factory=dict)
    key_fields_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    document_type: str | None = None
    document_type_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    def confidence_scores(self) -> list[float]:
        return [
            self.title_confidence,
            self.summary_confidence,
            self.key_fields_confidence,
            self.document_type_confidence,
        ]


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------

class ExtractionResult(BaseModel):
    extraction_id: str | None = None
    filename: str | None = None
    document_type: DocumentType
    data: InvoiceExtraction | PurchaseOrderExtraction | GenericDocumentExtraction
    overall_confidence: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool = False
    processing_time_ms: float = 0.0
    page_count: int = 1
    text_extraction_used: bool = False  # True if pdfplumber path was taken

    @model_validator(mode="after")
    def compute_review_flag(self) -> "ExtractionResult":
        scores = self.data.confidence_scores()
        if scores:
            low = [s for s in scores if s < 0.7]
            if low or self.overall_confidence < 0.7:
                self.needs_human_review = True
        return self
