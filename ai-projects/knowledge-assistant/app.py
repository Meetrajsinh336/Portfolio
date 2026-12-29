import os
from functools import lru_cache
from pathlib import Path

import faiss
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

app = FastAPI(title="Policy QA")
torch.set_num_threads(2)


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=300)


class Assistant:
    def __init__(self, folder):
        self.passages = []
        for path in sorted(folder.glob("*.md")):
            for n, paragraph in enumerate(
                path.read_text(encoding="utf8").split("\n\n"), 1
            ):
                words = paragraph.split()
                for i in range(0, len(words), 80):
                    self.passages.append(
                        (f"{path.name} paragraph {n}", " ".join(words[i : i + 100]))
                    )
                    if i + 100 >= len(words):
                        break
        if not self.passages:
            raise ValueError("Add markdown documents to docs/")
        encoder = os.getenv("ENCODER", "sentence-transformers/all-MiniLM-L6-v2")
        generator = os.getenv("GENERATOR", "google/flan-t5-small")
        self.tokenizer = AutoTokenizer.from_pretrained(encoder)
        self.encoder = AutoModel.from_pretrained(encoder).eval()
        self.tok = AutoTokenizer.from_pretrained(generator)
        self.generator = AutoModelForSeq2SeqLM.from_pretrained(generator).eval()
        vectors = self.embed([s for _, s in self.passages])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    @torch.inference_mode()
    def embed(self, texts):
        chunks = []
        for i in range(0, len(texts), 32):
            batch = self.tokenizer(
                texts[i : i + 32],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (self.encoder(**batch).last_hidden_state * mask).sum(1) / mask.sum(
                1
            )
            chunks.append(torch.nn.functional.normalize(pooled))
        return torch.cat(chunks).numpy()

    @torch.inference_mode()
    def answer(self, question):
        scores, ids = self.index.search(self.embed([question]), 1)
        score = float(scores[0, 0])
        if score < 0.45:
            return dict(answer=None, source=None, similarity=score)
        source, context = self.passages[ids[0, 0]]
        prompt = f"Answer the question using the context. Context: {context} Question: {question}"
        tokens = self.tok(prompt, return_tensors="pt", truncation=True, max_length=512)
        raw = self.generator.generate(**tokens, max_new_tokens=55)
        answer = self.tok.decode(raw[0], skip_special_tokens=True).strip()
        # Only show a generated span if it occurs in the retrieved evidence.
        grounded = bool(answer) and answer.casefold() in context.casefold()
        return dict(
            answer=answer if grounded else context,
            source=source,
            passage=context,
            similarity=score,
            mode="generated span" if grounded else "passage",
        )


@lru_cache(maxsize=1)
def assistant():
    return Assistant(Path(__file__).parent / "docs")


@app.post("/ask")
def ask(query: Query):
    return assistant().answer(query.question)
