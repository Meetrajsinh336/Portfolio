from app import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_retrieval():
    for question, expected in [
        ("When should I submit travel receipts?", "14 days"),
        ("Where can I get my access badge?", "reception"),
        ("Who approves equipment purchases?", "department manager"),
        ("How do I reset my password?", "account portal"),
        ("When is IT maintenance?", "Sunday"),
        ("What should I do with a lost laptop?", "help desk"),
    ]:
        result = client.post("/ask", json={"question": question}).json()
        print(question, result)
        assert expected in result["passage"]
        assert result["answer"].lower() in result["passage"].lower()


def test_unknown():
    for q in ["Who won the football match?", "How do I make lemon cake?"]:
        assert client.post("/ask", json={"question": q}).json()["answer"] is None
