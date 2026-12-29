import json
import os

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from tickets import INTENTS, PREFIXES, TEST
from transformers import BertForSequenceClassification, BertTokenizerFast


def train():
    torch.manual_seed(42)
    torch.set_num_threads(3)
    labels = list(INTENTS)
    model_id = os.getenv("BERT_PATH", "prajjwal1/bert-tiny")
    tok = BertTokenizerFast.from_pretrained(model_id)
    net = BertForSequenceClassification.from_pretrained(
        model_id,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={s: i for i, s in enumerate(labels)},
    )
    x, y = zip(
        *[
            (f"{p} {t}", i)
            for i, k in enumerate(labels)
            for t in INTENTS[k]
            for p in PREFIXES
        ]
    )
    test, truth = zip(*[(t, i) for i, k in enumerate(labels) for t in TEST[k]])
    baseline = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(x, y)
    data = tok(list(x), padding=True, return_tensors="pt")
    targets = torch.tensor(y)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
    net.train()
    for epoch in range(8):
        for idx in torch.randperm(len(x)).split(32):
            opt.zero_grad()
            loss = net(**{k: v[idx] for k, v in data.items()}, labels=targets[idx]).loss
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pred = (
            net(**tok(list(test), padding=True, return_tensors="pt"))
            .logits.argmax(1)
            .tolist()
        )
    metrics = {"train_size": len(x), "test_size": len(test)}
    for name, out in [("tfidf", baseline.predict(test)), ("bert", pred)]:
        metrics[name] = classification_report(
            truth, out, target_names=labels, output_dict=True, zero_division=0
        )
        print(name, metrics[name]["macro avg"])
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    net.save_pretrained("model")
    tok.save_pretrained("model")


if __name__ == "__main__":
    train()
