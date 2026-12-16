"""Draw the report figures from results/runs.jsonl into figures/ (PDF and PNG).

Works on partial data; error bars are the standard deviation over seeds.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

from analyze import load

OUT = Path(__file__).resolve().parents[1] / "figures"
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e4e4e4", "#b5b5b5"
# Colour and marker follow the model in every figure; BERT eager shares BERT's hue, dashed and hollow.
STYLE = {
    "distilbert": ("DistilBERT", "#257de0", "o"),
    "albert": ("ALBERT", "#f47230", "s"),
    "bert": ("BERT", "#00b894", "^"),
    "roberta": ("RoBERTa", "#f2a600", "D"),
}
EN = os.environ.get("FIG_LANG") == "en"  # FIG_LANG=en: English labels, decimal point, *_en file names
T = (lambda tr, en: en) if EN else (lambda tr, en: tr)
POLICIES = [("fixed", T("Sabit", "Fixed")), ("dynamic", T("Dinamik", "Dynamic")), ("bucket", T("Gruplama", "Bucketing"))]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.titlelocation": "left",
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name):
    comma = FuncFormatter(lambda v, _: f"{v:g}" if EN else f"{v:g}".replace(".", ","))
    for ax in fig.axes:
        ax.xaxis.set_major_formatter(comma)
        if name != "sekil1_doldurma":  # its y axis carries names
            ax.yaxis.set_major_formatter(comma)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}{'_en' if EN else ''}.{ext}")
    plt.close(fig)


def curve(ax, g, x, y, model, eager=False, **kw):
    label, color, marker = STYLE[model]
    s = g.groupby(x)[y].agg(["mean", "std"]).fillna(0)
    ax.errorbar(s.index, s["mean"], yerr=s["std"], color=color, marker=marker, capsize=2,
                linestyle="--" if eager else "-", markerfacecolor="white" if eager else color,
                label=f"{label} {T('(açık matris)', '(explicit matrix)')}" if eager else label, **kw)


def legend_below(fig, ax):
    h, labels = ax.get_legend_handles_labels()
    fig.legend(h, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=len(h))


def padding(df):
    """Single column: for each model and policy, training (dark) and inference (light) energy."""
    c = df[(df.block == "C") & (df.max_len == 512)]
    fig, ax = plt.subplots(figsize=(3.45, 2.5), layout="constrained")
    ticks = []
    for row, (model, policy, name) in enumerate((m, p, n) for m in ("bert", "distilbert") for p, n in POLICIES):
        y = row + 0.5 * (model == "distilbert")
        ticks.append((y, f"{STYLE[model][0]} · {name}"))
        color = STYLE["distilbert"][1] if policy == "bucket" else NEUTRAL
        for phase, dy, alpha in (("train", -0.19, 1.0), ("infer", 0.19, 0.45)):
            v = c[(c.model == model) & (c.policy == policy)][f"{phase}.gpu_j"] / 1e3
            base = c[(c.model == model) & (c.policy == "fixed")][f"{phase}.gpu_j"].mean() / 1e3
            ax.barh(y + dy, v.mean(), xerr=v.std(), height=0.36, color=color, alpha=alpha,
                    error_kw={"ecolor": INK, "capsize": 1.5, "lw": 0.7})
            pct = round(100 * (v.mean() / base - 1))
            change = "" if policy == "fixed" else (f" ({pct}%)" if EN else f" (%{pct})").replace("-", "−")
            ax.text(v.mean() + v.std(), y + dy, (f"  {v.mean():.1f}" if EN else f"  {v.mean():.1f}".replace(".", ",")) + change, va="center", fontsize=6.5)
    ax.set_yticks(*zip(*ticks))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(T("GPU enerjisi (kJ)", "GPU energy (kJ)"))
    ax.set_xlim(0, 1.3 * c["train.gpu_j"].max() / 1e3)
    ax.invert_yaxis()
    save(fig, "sekil1_doldurma")


def length(df):
    a = df[df.block == "A"]
    panels = (("train.gpu_j_per_ex", T("Eğitim enerjisi (J/örnek)", "Training energy (J/example)")),
              ("infer.gpu_j_per_ex", T("Çıkarım enerjisi (J/örnek)", "Inference energy (J/example)")),
              ("train.vram_peak_mb", T("Eğitimde tepe GPU belleği (GiB)", "Peak GPU memory in training (GiB)")))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), layout="constrained")
    for ax, (col, title) in zip(axes, panels):
        d = a.assign(y=a[col] / (1024 if "vram" in col else 1))
        for model in STYLE:
            g = d[d.model == model]
            curve(ax, g[g.attn == "sdpa"], "max_len", "y", model)
            if (g.attn == "eager").any():
                curve(ax, g[g.attn == "eager"], "max_len", "y", model, eager=True)
        ax.set_title(title)
        ax.set_xlabel(T("Dizi uzunluğu L (token)", "Sequence length L (tokens)"))
        ax.set_xticks([64, 128, 256, 384, 512])
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_ylim(0)
    legend_below(fig, axes[0])
    save(fig, "sekil2_uzunluk")


def data_size(df):
    b = df[df.block == "B"]
    b = b.assign(n_k=b.n / 1000, kj=b["train.gpu_j"] / 1e3, acc=100 * b["metrics.accuracy"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), layout="constrained")
    n_lab = T("Eğitim örneği (bin)", "Training examples (thousands)")
    panels = (("n_k", "kj", T("Enerji (kJ)", "Energy (kJ)"), n_lab), ("n_k", "acc", T("Doğruluk (%)", "Accuracy (%)"), n_lab),
              ("kj", "acc", T("Doğruluk (%) ve enerji", "Accuracy (%) vs. energy"), T("Eğitimde GPU enerjisi (kJ, log)", "Training GPU energy (kJ, log)")))
    for ax, (x, y, title, xlabel) in zip(axes, panels):
        for model in STYLE:
            g = b[b.model == model]
            if x == "kj":  # one point per data size, averaged over seeds
                g = g.assign(kj=g.groupby("n").kj.transform("mean"))
            curve(ax, g, x, y, model)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
    axes[0].set_ylim(0)
    for ax in axes[:2]:
        ax.set_xticks([2.5, 5, 10, 25])
    axes[2].set_xscale("log")
    axes[2].set_xticks([1, 2, 5, 10, 20, 40])
    axes[2].xaxis.set_minor_formatter(NullFormatter())
    legend_below(fig, axes[0])
    save(fig, "sekil3_veri_boyutu")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    df = load()
    for block, draw in (("C", padding), ("A", length), ("B", data_size)):
        if (df.block == block).any():
            draw(df)
    print(df.groupby("block").seed.agg(["size", "nunique"]))


if __name__ == "__main__":
    main()
