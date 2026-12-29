# Invoice extraction and reconciliation

Extract invoice fields from digital PDFs or scanned pages. PyMuPDF reads embedded text first. Tesseract handles pages without a text layer. Pydantic validates the result. Decimal arithmetic checks whether the total equals line items plus tax.

## Run locally

Use Python 3.12 in this directory. Install the Tesseract executable with English language data first. On Ubuntu run `sudo apt install tesseract-ocr tesseract-ocr-eng`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn app:app
```

Open http://127.0.0.1:8000/docs for the interactive API.

In another terminal in this directory generate a scanned sample and submit it.

```sh
python test_app.py
curl -F file=@sample.pdf localhost:8000/extract
```

## Supported example

```text
Invoice: 24587
Date: 2026-09-15
Item: Hosting 100.00
Item: Support 20.00
Tax: 12.00
Total: 132.00
```

The response includes the ID, issue date, item array, tax, total, discrepancy and review_required. A total of 129.00 produces a discrepancy of -3.00 and triggers review. Missing required fields and unreadable documents return HTTP 422.

Tests exercise matching and mismatched totals on both text and raster PDFs plus invalid uploads. This parser targets the shown English layout, ISO dates and amounts with two decimal places. It accepts up to three pages and 5 MB. Reconciliation cannot detect every OCR error. Review the original before approving a payment.
