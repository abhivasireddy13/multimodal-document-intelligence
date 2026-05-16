# Multimodal Document Intelligence System

An end-to-end document extraction pipeline powered by GPT-4o vision. Accepts PDFs, scanned images, and invoices; returns structured JSON with per-field confidence scores. Designed for finance and procurement workflows where uncertain extractions route to a human review queue.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          Client / Browser                           │
└────────────────────────────┬────────────────────────────────────────┘
                             │ HTTP (REST)
┌────────────────────────────▼────────────────────────────────────────┐
│                        FastAPI (api/main.py)                        │
│                                                                     │
│  POST /extract            ──► PDFProcessor ──► VisionExtractor      │
│  POST /extract/batch      ──► Celery task queue (Redis broker)      │
│  GET  /jobs/{id}          ──► BatchJob status from PostgreSQL       │
│  GET  /review-queue       ──► Flagged extractions (confidence<0.7)  │
│  PATCH /review/{id}       ──► Human correction → marks reviewed     │
└──────┬─────────────────────────────────────────────────────────────┘
       │ SQLAlchemy async                        │ Celery tasks
┌──────▼──────────┐                    ┌─────────▼──────────────────┐
│   PostgreSQL    │                    │   Celery Worker             │
│   (extractions  │◄───────────────────│   (tasks/celery_worker.py) │
│    batch_jobs)  │   write results    │   Concurrency: 4 processes  │
└─────────────────┘                    └─────────────────────────────┘
                                                │
                                       ┌────────▼────────┐
                                       │  GPT-4o Vision  │
                                       │  (OpenAI API)   │
                                       └─────────────────┘

PDF/Image input path:
  .pdf ──► pdfplumber (text extraction, fast)
        └─► if < 50 chars/page: pdf2image (poppler) ──► PIL Image
  .png/.jpg ──────────────────────────────────────────► PIL Image
                                                             │
                                                    VisionExtractor
                                                    (base64 → GPT-4o)
                                                             │
                                                    Pydantic model
                                                    + confidence scores
```

---

## Confidence Scoring

Every extracted field has a paired `*_confidence` float (0.0–1.0), rated by GPT-4o alongside extraction. The model is prompted to self-assess certainty based on text clarity, field presence, and internal consistency.

| Score range | Meaning                              |
|-------------|--------------------------------------|
| 0.9 – 1.0   | High confidence — clear and readable |
| 0.7 – 0.9   | Acceptable — minor ambiguity         |
| 0.5 – 0.7   | Low — noisy scan or partial data     |
| 0.0 – 0.5   | Very low — likely incorrect or absent|

**`overall_confidence`** is the arithmetic mean of all field-level confidence scores.

**`needs_human_review`** is set to `true` automatically when:
- Any field confidence is below **0.7**, or
- `overall_confidence` is below **0.7**

Flagged extractions appear in `GET /review-queue` and can be corrected via `PATCH /review/{id}`.

---

## Human Review Workflow

```
Document uploaded
      │
      ▼
Extraction runs (GPT-4o)
      │
      ├─── All fields ≥ 0.7 ──► needs_human_review = false
      │                          Stored; no action needed.
      │
      └─── Any field < 0.7  ──► needs_human_review = true
                                 Appears in GET /review-queue
                                 │
                                 ▼
                          Human reviewer opens UI
                          Corrects wrong/missing fields
                          Submits PATCH /review/{id}
                                 │
                                 ▼
                          corrected_data stored
                          reviewed = true
                          removed from queue
```

---

## Setup

### Prerequisites

- Docker Desktop (recommended) **or** Python 3.11+, PostgreSQL 16, Redis 7, Poppler
- OpenAI API key with GPT-4o access

### Quick Start (Docker)

```bash
# 1. Clone and configure
git clone <repo>
cd doc-intelligence
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...

# 2. Start all services
docker compose up --build -d

# 3. Verify everything is healthy
docker compose ps
curl http://localhost:8000/health
```

Services:
| Service      | URL                        |
|--------------|----------------------------|
| API          | http://localhost:8000      |
| API Docs     | http://localhost:8000/docs |
| pgAdmin      | http://localhost:5050      |
| Flower       | http://localhost:5555      |

### Local Development (no Docker)

```bash
# Install system dependencies (macOS)
brew install poppler postgresql redis

# Install Python dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Start PostgreSQL and Redis, then:
uvicorn api.main:app --reload

# In a second terminal:
celery -A tasks.celery_worker.celery_app worker --loglevel=info
```

---

## API Reference

### `POST /extract`

Extract structured data from a single document synchronously.

**Request** — `multipart/form-data`

| Field      | Type   | Required | Description                                          |
|------------|--------|----------|------------------------------------------------------|
| `file`     | File   | Yes      | PDF, PNG, or JPEG (max 10 MB)                       |
| `doc_type` | string | No       | Hint: `invoice` / `purchase_order` / `receipt` / `table` / `general` |

**Example**

```bash
curl -X POST http://localhost:8000/extract \
  -F "file=@sample_documents/sample_invoice.txt" \
  -F "doc_type=invoice"
```

**Response** `200 OK`

```json
{
  "extraction_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "filename": "sample_invoice.txt",
  "document_type": "invoice",
  "overall_confidence": 0.942,
  "needs_human_review": false,
  "processing_time_ms": 4217.83,
  "page_count": 1,
  "text_extraction_used": false,
  "data": {
    "vendor_name": "Acme Technology Solutions LLC",
    "vendor_name_confidence": 0.97,
    "invoice_number": "INV-2024-0317",
    "invoice_number_confidence": 0.99,
    "invoice_date": "2024-03-15",
    "invoice_date_confidence": 0.96,
    "due_date": "2024-04-14",
    "due_date_confidence": 0.94,
    "line_items": [...],
    "line_items_confidence": 0.932,
    "subtotal": 15370.00,
    "subtotal_confidence": 0.97,
    "tax": 1383.30,
    "tax_confidence": 0.95,
    "total": 16253.30,
    "total_confidence": 0.98,
    "currency": "USD",
    "currency_confidence": 0.99,
    "payment_terms": "Net 30",
    "payment_terms_confidence": 0.92
  }
}
```

---

### `POST /extract/batch`

Queue multiple files for asynchronous processing via Celery. Returns immediately with a `job_id`.

```bash
curl -X POST http://localhost:8000/extract/batch \
  -F "files=@invoice1.pdf" \
  -F "files=@invoice2.jpg" \
  -F "files=@po_march.pdf"
```

**Response** `202 Accepted`

```json
{
  "job_id": "b2c3d4e5-f6a7-8901-bcde-f12345678901",
  "total_files": 3,
  "status": "queued"
}
```

---

### `GET /jobs/{job_id}`

Poll batch job status and fetch results when complete.

```bash
curl http://localhost:8000/jobs/b2c3d4e5-f6a7-8901-bcde-f12345678901
```

**Response** — `status` is `pending` → `processing` → `completed`

```json
{
  "job_id": "b2c3d4e5-...",
  "status": "completed",
  "total_files": 3,
  "completed_files": 3,
  "failed_files": 0,
  "created_at": "2024-03-15T10:00:00Z",
  "completed_at": "2024-03-15T10:00:47Z",
  "extractions": [
    {
      "extraction_id": "...",
      "filename": "invoice1.pdf",
      "document_type": "invoice",
      "confidence_score": 0.94,
      "needs_human_review": false,
      "extracted_data": { ... }
    }
  ]
}
```

---

### `GET /review-queue`

List all extractions flagged for human review (paginated).

```bash
curl "http://localhost:8000/review-queue?page=1&page_size=20"
```

**Response**

```json
{
  "page": 1,
  "page_size": 20,
  "total": 5,
  "pages": 1,
  "items": [
    {
      "extraction_id": "c3d4e5f6-...",
      "filename": "scanned_receipt_blurry.jpg",
      "document_type": "invoice",
      "confidence_score": 0.485,
      "created_at": "2024-03-15T09:45:00Z",
      "extracted_data": { ... }
    }
  ]
}
```

---

### `PATCH /review/{extraction_id}`

Submit human-corrected values for a flagged extraction.

```bash
curl -X PATCH http://localhost:8000/review/c3d4e5f6-a7b8-9012-cdef-123456789012 \
  -H "Content-Type: application/json" \
  -d '{
    "corrected_data": {
      "vendor_name": "Best Buy Store #1042",
      "invoice_date": "2024-03-08",
      "total": 59.47,
      "line_items": [
        {"description": "USB-C Hub 7-Port", "quantity": 1, "unit_price": 49.99, "total": 49.99},
        {"description": "HDMI Cable 6ft", "quantity": 1, "unit_price": 9.48, "total": 9.48}
      ]
    },
    "reviewed_by": "jane.doe@company.com"
  }'
```

**Response** `200 OK`

```json
{
  "extraction_id": "c3d4e5f6-...",
  "reviewed": true,
  "reviewed_by": "jane.doe@company.com",
  "reviewed_at": "2024-03-15T11:30:00Z",
  "corrected_data": { ... }
}
```

---

## Running Tests

```bash
pytest tests/ -v

# With coverage
pip install pytest-cov
pytest tests/ -v --cov=extractor --cov=api --cov-report=term-missing
```

Tests mock all OpenAI calls — no API key needed for the test suite.

---

## Project Structure

```
.
├── extractor/
│   ├── schemas.py          # Pydantic models (InvoiceExtraction, PO, Generic, ExtractionResult)
│   ├── vision_extractor.py # GPT-4o vision calls + response parsing
│   └── pdf_processor.py    # PDF → PIL Images (pdfplumber → pdf2image fallback)
├── api/
│   ├── main.py             # FastAPI routes
│   └── database.py         # SQLAlchemy async ORM + CRUD
├── tasks/
│   └── celery_worker.py    # Celery task: process_document_task
├── tests/
│   └── test_extraction.py  # 13 test cases (mocked GPT-4o)
├── sample_documents/
│   ├── sample_invoice.txt
│   ├── sample_po.txt
│   └── extraction_examples.json
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Design Decisions

**Why GPT-4o for confidence scoring?**  
Asking the model to rate its own certainty alongside extraction — in a single prompt — is cheaper than a second verification pass and produces well-calibrated scores for financial documents where OCR noise, rotated scans, and inconsistent layouts are common.

**Why pdfplumber first?**  
Digital PDFs have embedded text. pdfplumber extracts it in milliseconds with no vision API cost. The 50-char/page threshold catches scanned PDFs (where "text" is just metadata) and falls through to pdf2image + GPT-4o vision.

**Why Celery + Redis for batch?**  
Batch jobs can be tens or hundreds of files. Running them in the API request would time out. Celery lets each file be processed independently, retried on failure, and tracked at file granularity — the `batch_jobs` table shows `completed_files` and `failed_files` in real time.

**Why `needs_human_review` at the schema level?**  
Embedding the review flag in `ExtractionResult` (via `@model_validator`) ensures it's always computed from the actual confidence scores, not a caller-supplied value. The threshold (0.7) is a single constant easy to tune.
