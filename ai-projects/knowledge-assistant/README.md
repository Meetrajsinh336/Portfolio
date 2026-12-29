# Knowledge assistant with cited answers

Ask questions about the fictional handbook in [docs](docs/). Each result contains a source file, paragraph number, supporting text and cosine similarity.

The service splits Markdown paragraphs into chunks of up to 100 words with a 20-word overlap. It mean-pools MiniLM token embeddings with padding masked out, normalizes them and searches a FAISS inner-product index. FLAN-T5 generates an answer from the closest passage. If the generated text is absent from the passage, the API returns the passage itself. Similarity below 0.45 yields a null answer.

## Run locally

Use Python 3.12 from this directory. The first request or test downloads [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [FLAN-T5 Small](https://huggingface.co/google/flan-t5-small). For offline use set ENCODER and GENERATOR to local model directories.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn app:app
```

Open http://127.0.0.1:8000/docs for the interactive API.

In another terminal run

```sh
curl localhost:8000/ask -H 'Content-Type: application/json' -d '{"question":"When should I submit travel receipts?"}'
```

The sample answer is “within 14 days” from operations.md, paragraph 1. Replace the Markdown files and restart to rebuild the in-memory index.

## Evaluation

Six sample questions retrieved the expected passages and two unrelated questions returned null. These tests cover a tiny English corpus. The threshold needs calibration for different documents. A matching text span can still be irrelevant. Check the cited passage before relying on an answer.
