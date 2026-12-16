"""Turn results/runs.jsonl into the tables and statistics used in the report."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cpu_energy import cpu_joules

ROOT = Path(__file__).resolve().parents[1]
MARGIN = 0.5  # pre-registered equivalence margin, percentage points


def load():
    df = pd.json_normalize(pd.read_json(ROOT / "results/runs.jsonl", lines=True).to_dict("records"))
    for phase in ("train", "infer"):
        for col in ("gpu_j", "gpu_j_net", "seconds"):
            df[f"{phase}.{col}_per_ex"] = df[f"{phase}.{col}"] / df[f"{phase}.examples"]
        if f"{phase}.start_unix" in df:
            df[f"{phase}.cpu_j"] = [cpu_joules(a, b) for a, b in zip(df[f"{phase}.start_unix"], df[f"{phase}.end_unix"])]
            df[f"{phase}.total_kj"] = (df[f"{phase}.cpu_j"] + df[f"{phase}.gpu_j"]) / 1e3
        df[f"{phase}.meter_gap_pct"] = 100 * (df[f"{phase}.gpu_j_sampled"] / df[f"{phase}.gpu_j"] - 1)
    # In real runs the scheduler kept AdamW state (two float32 moments) alive during inference.
    real = ~df.block.isin(["A", "P"])
    df.loc[real, "infer.vram_peak_mb"] -= 8 * df.params[real] / 2**20
    low = df[["train.limit_min_w", "infer.limit_min_w"]].min(axis=1) < 130
    if low.any():
        print(f"WARNING: {low.sum()} runs with a reduced GPU power limit")
    return df


def mean_std(df, keys, cols):
    g = df.groupby(keys)
    out = pd.DataFrame({c: g[c].mean().map("{:.4g}".format) + " ± " + g[c].std().map("{:.2g}".format) for c in cols})
    out["runs"] = g.size()
    return out


def paired(a, b):
    """Mean of a-b over shared seeds with a 95% t interval."""
    d = (a - b).dropna()
    if len(d) < 2:
        return None
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half


def fit_length(g, col):
    """Fit col = a + bL + cL^2 separately per seed; intervals are over seeds, the independent unit."""
    rows = []
    for _, d in g.groupby("seed"):
        if d.max_len.nunique() < 5:
            continue
        L, y = d.max_len.to_numpy(float), d[col].to_numpy(float)
        c, b, a = np.polyfit(L, y, 2)
        fitted = a + b * L + c * L**2
        rows.append({"a": a, "b": b, "c": c, "quad_share_512": c * 512**2 / (a + b * 512 + c * 512**2),
                     "loglog_slope": np.polyfit(np.log(L), np.log(y), 1)[0],
                     "max_resid_pct": 100 * np.abs(fitted / y - 1).max()})
    if len(rows) < 2:
        return None
    r = pd.DataFrame(rows)
    half = stats.t.ppf(0.975, len(r) - 1) * r.std(ddof=1) / np.sqrt(len(r))
    out = r.mean().to_dict()
    for k in ("c", "quad_share_512", "loglog_slope"):
        out[f"{k}_ci"] = f"[{r[k].mean() - half[k]:.3g}, {r[k].mean() + half[k]:.3g}]"
    return out | {"seeds": len(r)}


def energy_vs_tokens(c):
    """H1: joules per padded token; proportionality means this is constant across policies."""
    c = c.assign(mj_per_token=1e3 * c["train.gpu_j"] / c["train.padded_tokens"],
                 watts=c["train.gpu_j"] / c["train.seconds"])
    return mean_std(c, ["model", "max_len", "policy"], ["mj_per_token", "watts"])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    df = load()
    print("runs per block:", df.block.value_counts().to_dict())
    print("counter vs sampled power, max |gap| %:",
          df[["train.meter_gap_pct", "infer.meter_gap_pct"]].abs().max().round(2).to_dict())

    c = df[df.block == "C"]
    if len(c):
        c = c.assign(acc=100 * c["metrics.accuracy"], f1=100 * c["metrics.f1"],
                     train_kj=c["train.gpu_j"] / 1e3, infer_kj=c["infer.gpu_j"] / 1e3)
        print("\n## C: padding policy")
        print(mean_std(c, ["model", "max_len", "policy"],
                       ["acc", "f1", "train.seconds", "train_kj", "infer.seconds", "infer_kj", "train.vram_peak_mb", "train.ram_peak_mb"]))
        for model, g in c[c.max_len == 512].groupby("model"):
            p = {k: v.set_index("seed").sort_index() for k, v in g.groupby("policy")}
            for policy, base in (("dynamic", "fixed"), ("bucket", "fixed"), ("bucket", "dynamic")):
                if base not in p or policy not in p:
                    continue
                for col in ("train_kj", "train.cpu_j", "train.total_kj", "infer_kj", "train.seconds", "train.padded_tokens"):
                    r = paired(100 * p[policy][col] / p[base][col], 100 * p[base][col] / p[base][col])
                    if r:
                        print(f"{model} {policy} vs {base}, {col}: {r[0]:+.1f}% [{r[1]:+.1f}, {r[2]:+.1f}]")
                r = paired(p[policy].acc, p[base].acc)
                if r:
                    verdict = "equivalent" if -MARGIN < r[1] and r[2] < MARGIN else "NOT shown equivalent"
                    print(f"{model} {policy} vs {base}, accuracy: {r[0]:+.2f} pp [{r[1]:+.2f}, {r[2]:+.2f}] -> {verdict}")

        print(energy_vs_tokens(c))

    a = df[df.block == "A"]
    if len(a):
        print("\n## A: length scaling, y = a + bL + cL^2")
        rows = []
        for (model, attn), g in a.groupby(["model", "attn"]):
            for col in ("train.gpu_j_per_ex", "infer.gpu_j_per_ex", "train.seconds_per_ex", "train.vram_peak_mb"):
                fit = fit_length(g, col)
                if fit:
                    rows.append({"model": model, "attn": attn, "y": col} | fit)
        print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3g}".format))

    b = df[df.block == "B"]
    if len(b):
        b = b.assign(acc=100 * b["metrics.accuracy"], train_kj=b["train.gpu_j"] / 1e3)
        print("\n## B: data size")
        print(mean_std(b, ["model", "n"], ["acc", "train.seconds", "train_kj", "train.vram_peak_mb", "train.ram_peak_mb"]))
        for model, g in b.groupby("model"):
            if g.n.nunique() > 2:
                f = stats.linregress(np.log(g.n), np.log(g["train.gpu_j"]))
                print(f"{model}: energy ~ n^{f.slope:.3f} (R2 {f.rvalue**2:.4f})")


if __name__ == "__main__":
    main()
