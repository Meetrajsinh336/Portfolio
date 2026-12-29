import fitz
import pytest
from app import app
from fastapi.testclient import TestClient

client = TestClient(app)


def fixture(scan=False, total="132.00"):
    text = f"""Invoice: 24587
Date: 2026-09-15
Item: Hosting 100.00
Item: Support 20.00
Tax: 12.00
Total: {total}"""
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((60, 90), text, fontsize=20)
        if scan:
            image = page.get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes()
            doc.delete_page(0)
            page = doc.new_page()
            page.insert_image(page.rect, stream=image)
        return doc.tobytes(deflate=True, garbage=4)


@pytest.mark.parametrize("scan", [True, False])
@pytest.mark.parametrize("total", ["132.00", "129.00"])
def test_total(scan, total):
    response = client.post(
        "/extract", files={"file": ("invoice.pdf", fixture(scan, total))}
    )
    data = response.json()
    assert response.status_code == 200, data
    assert data["invoice_id"] == "24587" and data["issued"] == "2026-09-15"
    assert len(data["items"]) == 2 and data["total"] == total
    assert data["review_required"] == (total != "132.00")


def test_reject():
    for raw, code in [
        (b"plain", 415),
        (b"%PDF-bad", 422),
        (fixture(False, "not available"), 422),
    ]:
        assert (
            client.post("/extract", files={"file": ("bad.pdf", raw)}).status_code
            == code
        )


if __name__ == "__main__":
    open("sample.pdf", "wb").write(fixture(True))
