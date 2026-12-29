from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from tickets import INTENTS, PREFIXES

app = FastAPI(title="Support ticket router")
THRESHOLD = 0.55


class Ticket(BaseModel):
    text: str = Field(min_length=3, max_length=2000)


@lru_cache(maxsize=1)
def baseline():
    rows = [(f"{p} {t}", k) for k in INTENTS for t in INTENTS[k] for p in PREFIXES]
    x, y = zip(*rows)
    return make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(x, y)


@app.post("/route")
def route(ticket: Ticket):
    model = baseline()
    probabilities = model.predict_proba([ticket.text])[0]
    scores = dict(zip(model.classes_.tolist(), probabilities.tolist()))
    queue = max(scores, key=scores.get)
    return {
        "queue": queue if scores[queue] >= THRESHOLD else "manual_review",
        "scores": scores,
    }
