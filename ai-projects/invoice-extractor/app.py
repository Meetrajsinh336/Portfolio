import re
from datetime import date
from decimal import Decimal

import fitz
import pytesseract
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, ValidationError, computed_field

app = FastAPI(title="Invoice reconciliation")


class Item(BaseModel):
    description: str
    amount: Decimal


class Invoice(BaseModel):
    invoice_id: str
    issued: date
    items: list[Item]
    tax: Decimal
    total: Decimal

    @computed_field
    @property
    def discrepancy(self) -> Decimal:
        return self.total - self.tax - sum(i.amount for i in self.items)

    @computed_field
    @property
    def review_required(self) -> bool:
        return self.discrepancy != 0


def parse(text):
    def field(label, value):
        matches = re.findall(r"(?im)^\s*" + label + r"[: ]+(" + value + r")\s*$", text)
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous " + label)
        return matches[0]

    money = r"\d+\.\d{2}"
    rows = [s.strip() for s in text.splitlines() if s.strip()]
    items = []
    for row in rows:
        if re.match(r"(?i)^item\b", row):
            match = re.fullmatch(r"(?i)item[: ]+(.+?)\s+(" + money + ")", row)
            if not match:
                raise ValueError("Invalid item")
            items.append(Item(description=match[1], amount=match[2]))
    if not items:
        raise ValueError("Missing items")
    return Invoice(
        invoice_id=field("Invoice", r"[A-Z0-9-]+"),
        issued=field("Date", r"\d{4}-\d\d-\d\d"),
        items=items,
        tax=field("Tax", money),
        total=field("Total", money),
    )


def extract(data):
    with fitz.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass or not 1 <= len(doc) <= 3:
            raise ValueError("Unsupported PDF")
        pages = []
        for page in doc:
            if page.rect.width * page.rect.height > 1500000:
                raise ValueError("Oversized page")
            text = page.get_text()
            if not text.strip():
                pix = page.get_pixmap(
                    matrix=fitz.Matrix(2, 2), colorspace=fitz.csGRAY, alpha=False
                )
                image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
                text = pytesseract.image_to_string(image, config="--psm 6", timeout=15)
            pages.append(text)
    return parse("\n".join(pages))


@app.post("/extract", response_model=Invoice)
def upload(file: UploadFile):
    data = file.file.read(5000001)
    if len(data) > 5000000:
        raise HTTPException(413, "Maximum 5 MB")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(415, "Expected PDF")
    try:
        return extract(data)
    except (ValueError, RuntimeError, ValidationError, fitz.FileDataError):
        raise HTTPException(
            422, "Unreadable PDF or unsupported invoice layout. Review manually."
        )
