# Support ticket routing

This FastAPI service assigns billing, access, shipping and technical tickets to queues. A score below 0.55 sends the ticket to manual_review. The API returns all four scores so the decision can be inspected.

## Model selection

The [dataset](tickets.py) combines 48 short issue descriptions with eight prefixes. A separate set contains six hand-written examples per class. The [evaluation report](metrics.json) records per-class precision, recall and F1.

| Model | Training examples | Test examples | Macro F1 |
| --- | ---: | ---: | ---: |
| TF-IDF + logistic regression | 384 | 24 | 0.836 |
| Fine-tuned BERT Tiny | 384 | 24 | 0.795 |

The linear model scored higher and runs without downloading weights. The API fits it once on the first request. Scores above are for four-way classification before review routing. These synthetic examples support a reproducible demonstration only. Model selection used the small test set. A deployment would require separate validation and test data from actual tickets and calibration of the review threshold.

## Run locally

Use Python 3.12 from this directory.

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
curl localhost:8000/route -H 'Content-Type: application/json' -d '{"text":"duplicate charge"}'
```

Expected queue is billing. Try an unrelated phrase to see manual review.

## Reproduce the comparison

```sh
python -m pip install -r training.txt
python train.py
```

Training downloads [BERT Tiny](https://huggingface.co/prajjwal1/bert-tiny) unless BERT_PATH points to local weights. It runs eight epochs on CPU with seed 42 and writes model/ and metrics.json. Numerical results can vary across PyTorch versions.

## Container option

```sh
docker build -t ticket-router .
docker run --rm -p 127.0.0.1:8000:8000 ticket-router
```
