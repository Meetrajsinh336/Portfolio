from app import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_routing():
    for text, queue in [
        ("duplicate charge", "billing"),
        ("password reset", "access"),
        ("lost package", "shipping"),
        ("app crash", "technical"),
        ("purple elephant", "manual_review"),
    ]:
        data = client.post("/route", json={"text": text}).json()
        assert data["queue"] == queue
        assert abs(sum(data["scores"].values()) - 1) < 1e-6


def test_empty():
    assert client.post("/route", json={"text": ""}).status_code == 422
