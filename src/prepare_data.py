"""Tokenize IMDB once per tokenizer and cache it, so tokenization never enters a measurement.

Sequences are cached untruncated; truncation to a given L happens when batches are built.
"""
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZERS = {
    "bert": "bert-base-uncased",  # DistilBERT uses the same vocabulary
    "albert": "albert-base-v2",
    "roberta": "roberta-base",
}


def read_split(split):
    texts, labels = [], []
    for label, name in ((0, "neg"), (1, "pos")):
        for path in sorted((ROOT / "data/aclImdb" / split / name).glob("*.txt")):
            texts.append(path.read_text(encoding="utf-8").replace("<br />", " "))
            labels.append(label)
    return texts, np.array(labels, dtype=np.int64)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for split in ("train", "test"):
        texts, labels = read_split(split)
        assert len(texts) == 25000 and labels.sum() == 12500
        for key, hub_name in TOKENIZERS.items():
            tok = AutoTokenizer.from_pretrained(hub_name)
            ids = tok(texts, add_special_tokens=False, verbose=False)["input_ids"]
            lengths = np.array([len(x) for x in ids])
            np.savez(
                ROOT / f"data/{key}_{split}.npz",
                flat=np.concatenate([np.array(x, dtype=np.int32) for x in ids]),
                lengths=lengths,
                labels=labels,
                special=np.array([tok.cls_token_id, tok.sep_token_id, tok.pad_token_id]),
            )
            total = lengths + 2
            over = " ".join(f">{L}:{(total > L).mean():.1%}" for L in (64, 128, 256, 384, 512))
            print(key, split, "mean", round(total.mean(), 1), "median", np.median(total), over, flush=True)


if __name__ == "__main__":
    main()
