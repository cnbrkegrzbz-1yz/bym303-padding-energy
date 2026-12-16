"""Draw the fixed, class-balanced Yelp Polarity subset (25k train, 25k test) and cache its BERT tokens.

Same file format as prepare_data.py. Only the BERT vocabulary is needed (BERT and DistilBERT).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PER_CLASS = 12500
SUBSET_SEED = 2026


def main():
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    for split in ("train", "test"):
        path = hf_hub_download("fancyzhx/yelp_polarity", f"plain_text/{split}-00000-of-00001.parquet",
                               repo_type="dataset")
        df = pd.read_parquet(path)
        rng = np.random.default_rng(SUBSET_SEED)
        labels = df.label.to_numpy()
        rows = np.concatenate([np.sort(rng.permutation(np.flatnonzero(labels == c))[:PER_CLASS]) for c in (0, 1)])
        texts = [t.replace("\\n", " ").replace("\n", " ").replace('\\""', '"') for t in df.text.iloc[rows]]
        ids = tok(texts, add_special_tokens=False, verbose=False)["input_ids"]
        lengths = np.array([len(x) for x in ids])
        y = labels[rows].astype(np.int64)
        assert len(y) == 2 * PER_CLASS and y.sum() == PER_CLASS and lengths.min() > 0
        np.savez(ROOT / f"data/yelp_bert_{split}.npz",
                 flat=np.concatenate([np.array(x, dtype=np.int32) for x in ids]),
                 lengths=lengths, labels=y, rows=rows,
                 special=np.array([tok.cls_token_id, tok.sep_token_id, tok.pad_token_id]))
        total = lengths + 2
        print(split, len(df), "rows; mean", round(total.mean(), 1), "median", np.median(total),
              f">512:{(total > 512).mean():.1%}", "dup", len(texts) - len(set(texts)), flush=True)
        print(repr(texts[0][:200]), flush=True)


if __name__ == "__main__":
    main()
