"""Numbers for paper sections V-B (A, P), V-D (D, Yelp) and V-E (W, M) that analyze.py does not print.
Reads results/runs.jsonl and results/runs_ext.jsonl, writes nothing. Usage: python src/stats_extra.py"""
import sys

import numpy as np, pandas as pd
from scipy import stats
from analyze import load, paired, ROOT

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250, "display.max_columns", 30)
df = load()
print("meter gap > 6%:", df.loc[df[["train.meter_gap_pct", "infer.meter_gap_pct"]].abs().max(axis=1) > 6,
      ["block", "model", "max_len", "policy", "seed", "train.meter_gap_pct", "infer.meter_gap_pct", "infer.seconds"]].to_string())

for blk in ("A", "P"):
    a = df[df.block == blk]
    g = a.groupby(["model", "attn", "max_len"])
    t = pd.DataFrame({"tr_mJ_ex": 1e3 * g["train.gpu_j_per_ex"].mean(), "tr_cv": 100 * g["train.gpu_j_per_ex"].std() / g["train.gpu_j_per_ex"].mean(),
                      "inf_mJ_ex": 1e3 * g["infer.gpu_j_per_ex"].mean(), "tr_ms_ex": 1e3 * g["train.seconds_per_ex"].mean(),
                      "W": (g["train.gpu_j"].sum() / g["train.seconds"].sum()), "vram": g["train.vram_peak_mb"].mean(), "n": g.size()})
    print(f"\n## {blk}\n", t.round(2).to_string())
    if blk == "A":
        A = t
    else:
        P = t
# per-step constant from batch 8 vs 16: per-example e8 = s/8 + e, e16 = s/16 + e
j = A.join(P.add_suffix("_16"), how="inner").rename(columns=lambda c: c if c.endswith("_16") else c + "_8")
j["s_mJ_step"] = 16 * (j.tr_mJ_ex_8 - j.tr_mJ_ex_16)
j["s_share_16"] = 100 * (j.s_mJ_step / 16) / j.tr_mJ_ex_16
print("\n## A vs P per-step constant\n", j[["tr_mJ_ex_8", "tr_mJ_ex_16", "s_mJ_step", "s_share_16"]].round(2).to_string())

# ratios 512/64
for blk, t in (("A", A),):
    for k in t.index.droplevel(2).unique():
        r = t.loc[k]
        print(blk, k, "train 512/64", round(r.tr_mJ_ex[512] / r.tr_mJ_ex[64], 2), "infer", round(r.inf_mJ_ex[512] / r.inf_mJ_ex[64], 2),
              "eager/sdpa" if False else "")
be = A.loc[("bert", "eager")]; bs = A.loc[("bert", "sdpa")]
print("eager/sdpa train:", (be.tr_mJ_ex / bs.tr_mJ_ex).round(3).to_dict(), "vram:", (be.vram / bs.vram).round(2).to_dict())

# D block
d = df[df.block == "D"].assign(acc=lambda x: 100 * x["metrics.accuracy"], f1=lambda x: 100 * x["metrics.f1"],
                               tr=lambda x: x["train.gpu_j"] / 1e3, inf=lambda x: x["infer.gpu_j"] / 1e3)
g = d.groupby(["model", "policy"])
print("\n## D\n", pd.DataFrame({c + s: getattr(g[c], s)() for c in ("acc", "tr", "inf", "train.seconds", "infer.seconds", "train.vram_peak_mb") for s in ("mean", "std")}).round(3).to_string())
print("real/padded train tokens:", (g["train.real_tokens"].mean() / g["train.padded_tokens"].mean()).round(4).to_dict())
for model, gg in d.groupby("model"):
    p = {k: v.set_index("seed").sort_index() for k, v in gg.groupby("policy")}
    for pol in ("dynamic", "bucket"):
        for col in ("tr", "inf", "train.seconds", "train.padded_tokens", "infer.padded_tokens", "train.cpu_j"):
            r = paired(100 * p[pol][col] / p["fixed"][col], 100 * p["fixed"][col] / p["fixed"][col])
            print(f"D {model} {pol} vs fixed {col}: {r[0]:+.1f}% [{r[1]:+.1f}, {r[2]:+.1f}]")
        r = paired(p[pol].acc, p["fixed"].acc)
        print(f"D {model} {pol} acc: {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]", "EQ" if -0.5 < r[1] and r[2] < 0.5 else "not shown")
    for pol in ("fixed", "dynamic", "bucket"):
        x = p[pol]
        print(f"D {model} {pol} mJ/padded token {1e3 * (x['train.gpu_j'] / x['train.padded_tokens']).mean():.3f}")

# W and M
e = pd.json_normalize(pd.read_json(ROOT / "results/runs_ext.jsonl", lines=True).to_dict("records"))
print("ext blocks", e.block.value_counts().to_dict(), "min limit", e.filter(like="limit_min_w").min().to_dict())
w = e[e.block == "W"]
for model, gg in w.groupby("model"):
    p = {k: v.set_index("seed").sort_index() for k, v in gg.groupby("policy")}
    full = None
    for pol in ("w32", "w256", "w1024", "w4096", "w25000"):
        r = paired(100 * p[pol]["infer.gpu_j"] / p["fixed"]["infer.gpu_j"], 100 * p["fixed"]["infer.gpu_j"] / p["fixed"]["infer.gpu_j"])
        tok = 100 * (p[pol]["infer.padded_tokens"] / p["fixed"]["infer.padded_tokens"] - 1).mean()
        sec = 100 * (p[pol]["infer.seconds"] / p["fixed"]["infer.seconds"] - 1).mean()
        print(f"W {model} {pol}: energy {r[0]:+.1f}% [{r[1]:+.1f}, {r[2]:+.1f}] tokens {tok:+.1f}% time {sec:+.1f}%  fixed kJ {p['fixed']['infer.gpu_j'].mean()/1e3:.2f}")
    sav = {pol: 1 - (p[pol]["infer.gpu_j"] / p["fixed"]["infer.gpu_j"]) for pol in ("w256", "w25000")}
    ratio = 100 * sav["w256"] / sav["w25000"]
    print(f"W {model} w256/w25000 saving ratio: {ratio.mean():.1f}% per seed {ratio.round(1).tolist()}")
m = e[e.block == "M"].assign(acc=lambda x: 100 * x["metrics.accuracy"], tr=lambda x: x["train.gpu_j"] / 1e3)
p = {k: v.set_index("seed").sort_index() for k, v in m.groupby("policy")}
for pol in p:
    print(f"M {pol}: acc {p[pol].acc.mean():.2f}±{p[pol].acc.std():.2f} f1 {100*p[pol]['metrics.f1'].mean():.2f} train kJ {p[pol].tr.mean():.2f}±{p[pol].tr.std():.2f} s {p[pol]['train.seconds'].mean():.0f} infer kJ {p[pol]['infer.gpu_j'].mean()/1e3:.2f}")
r = paired(p["bucket"].acc, p["fixed"].acc); print(f"M acc diff {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]")
r = paired(100 * p["bucket"].tr / p["fixed"].tr, 100 * p["fixed"].tr / p["fixed"].tr); print(f"M train energy {r[0]:+.1f}% [{r[1]:+.1f}, {r[2]:+.1f}]")
print("M per-seed acc", {k: v.acc.round(2).tolist() for k, v in p.items()})
print("M final loss", {k: v.final_loss.round(4).tolist() for k, v in p.items() if "final_loss" in v})
