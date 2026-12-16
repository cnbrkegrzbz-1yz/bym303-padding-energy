"""Predict training GPU energy from batch widths, calibrated only on the synthetic blocks A and P.

    E_step = s + B * (a + b*W + c*W^2)

Usage: predict.py check   compare with the IMDB runs of block C (development data)
       predict.py lock    write the Yelp predictions and their sha256, before any Yelp run
       predict.py score   compare the locked predictions with the Yelp runs of block D
Two baselines get the same calibration data: energy proportional to padded tokens, and predicted
time multiplied by one mean power.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from analyze import load
from experiment import TokenData, make_batches, nested_subset

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "results/yelp_tahmin.json"
MODELS, POLICIES, SEEDS = ("bert", "distilbert"), ("fixed", "dynamic", "bucket"), range(5)
BATCH, MAX_LEN, N = 16, 512, 25000


def design(batch, width):
    batch, width = np.asarray(batch, float), np.asarray(width, float)
    return np.stack([np.ones_like(width), batch, batch * width, batch * width**2], axis=1)


def relative_fit(X, y):
    """Least squares on relative error, so short and long sequences count equally."""
    return np.linalg.lstsq(X / y[:, None], np.ones(len(y)), rcond=None)[0]


def calibrate(df, model):
    d = df[df.block.isin(["A", "P"]) & (df.model == model) & (df.attn == "sdpa")]
    if d.batch.nunique() < 2:
        sys.exit("Block P is missing: s and a cannot be separated with a single batch size.")
    steps = d["train.examples"] / d.batch
    X = design(d.batch, d.max_len)
    joules, seconds = (d["train.gpu_j"] / steps).to_numpy(), (d["train.seconds"] / steps).to_numpy()
    tokens = (d.batch * d.max_len).to_numpy(float)
    return {"energy": relative_fit(X, joules), "time": relative_fit(X, seconds),
            "j_per_token": relative_fit(tokens[:, None], joules)[0],
            "mean_w": (d["train.gpu_j"] / d["train.seconds"]).mean()}


def batch_shapes(data, policy, seed):
    """The exact batches of the run: same seeds and calls as experiment.run_real."""
    idx = nested_subset(data.labels, N, seed)
    batches = make_batches(data, idx, MAX_LEN, BATCH, policy, np.random.default_rng(1000 + seed))
    widths = [MAX_LEN if policy == "fixed" else int(data.size(b, MAX_LEN).max()) for b in batches]
    return np.array([len(b) for b in batches]), np.array(widths)


def predict(df, dataset):
    data, rows = TokenData(dataset, "train"), []
    for model in MODELS:
        k = calibrate(df, model)
        for policy in POLICIES:
            for seed in SEEDS:
                b, w = batch_shapes(data, policy, seed)
                X = design(b, w)
                rows.append({"model": model, "policy": policy, "seed": seed, "padded_tokens": int((b * w).sum()),
                             "full_j": float((X @ k["energy"]).sum()),
                             "tokens_only_j": float((b * w).sum() * k["j_per_token"]),
                             "constant_power_j": float((X @ k["time"]).sum() * k["mean_w"])})
    return rows


def compare(rows, runs):
    measured = {(r.model, r.policy, r.seed): (r["train.gpu_j"], r["train.padded_tokens"]) for _, r in runs.iterrows()}
    rows = [r | {"j": measured[key][0]} for r in rows if (key := (r["model"], r["policy"], r["seed"])) in measured]
    for r in rows:
        assert r["padded_tokens"] == measured[r["model"], r["policy"], r["seed"]][1], "batches differ from the run"
    for method in ("full_j", "tokens_only_j", "constant_power_j"):
        print(f"\n{method}")
        for model in MODELS:
            mean = {}
            for policy in POLICIES:
                cell = [r for r in rows if (r["model"], r["policy"]) == (model, policy)]
                if cell:
                    mean[policy] = [np.mean([r[key] for r in cell]) for key in (method, "j")]
                    p, m = mean[policy]
                    print(f"  {model:10} {policy:8} predicted {p / 1e3:6.2f} kJ, measured {m / 1e3:6.2f} kJ, "
                          f"error {100 * (p / m - 1):+5.1f}% ({len(cell)} runs)")
            if {"fixed", "bucket"} <= set(mean):
                p, m = (100 * (1 - mean["bucket"][i] / mean["fixed"][i]) for i in (0, 1))
                print(f"  {model:10} bucket saving: predicted {p:.1f}%, measured {m:.1f}%, gap {p - m:+.1f} points")


def main():
    mode, df = sys.argv[1], load()
    if mode == "check":
        compare(predict(df, "bert"), df[(df.block == "C") & (df.max_len == MAX_LEN)])
    elif mode == "lock":
        if LOCK.exists() or (df.block == "D").any():
            sys.exit("Already locked, or Yelp runs exist.")
        LOCK.write_text(json.dumps({"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "rows": predict(df, "yelp_bert")}, indent=1))
        digest = hashlib.sha256(LOCK.read_bytes()).hexdigest()
        LOCK.with_suffix(".sha256").write_text(digest + "\n")
        print("locked", digest)
    elif mode == "score":
        assert hashlib.sha256(LOCK.read_bytes()).hexdigest() == LOCK.with_suffix(".sha256").read_text().strip()
        compare(json.loads(LOCK.read_text())["rows"], df[df.block == "D"])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
