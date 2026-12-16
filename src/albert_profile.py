"""Why is ALBERT slower than BERT per token? Kernel-level profile of training steps (not part of the measured runs).

ALBERT vs BERT, batch 8, L in {64, 512}, same forward/optimizer as experiment.py, bf16 autocast,
SDPA memory-efficient attention. Also ALBERT with hidden_act="gelu" (exact erf GELU, as in BERT) to test the
gelu_new hypothesis. Writes results/albert_profile.txt.
Usage: python src/albert_profile.py
"""
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile
from transformers import AutoConfig, AutoModelForSequenceClassification

import experiment as ex

ROOT = Path(__file__).resolve().parents[1]
B, WARM, STEPS = 8, 5, 10
CATS = [("attention", r"fmha|efficient_attention|attention|flash"), ("gemm", r"gemm|cutlass|sm\d+_xmma|ampere|ada|cublas|gemv|matmul"),
        ("optimizer", r"adam|multi_tensor|foreach"), ("softmax", r"softmax"), ("layernorm", r"layer_norm|layernorm"),
        ("dropout", r"dropout|fused_dropout|bernoulli|philox"), ("tanh/gelu", r"tanh|gelu|erf|pow"),
        ("copy/cast", r"copy|cast|convert|to_copy"), ("reduce", r"reduce|sum|mean|norm")]


def category(name):
    n = name.lower()
    return next((c for c, pat in CATS if re.search(pat, n)), "elementwise/other")


def run(label, hub, L, act=None):
    config = AutoConfig.from_pretrained(hub, num_labels=2, **({"hidden_act": act} if act else {}))
    model = AutoModelForSequenceClassification.from_pretrained(hub, config=config, attn_implementation="sdpa", dtype=torch.float32).cuda()
    opt = ex.optimizer_for(model)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 20000, (B, L), generator=g).cuda()
    mask = torch.ones_like(ids)
    labels = torch.randint(0, 2, (B,), generator=g).cuda()

    def step():
        loss = ex.forward(model, ids, mask, labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        model.train()
        for _ in range(WARM):
            step()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(STEPS):
            step()
        torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - t) / STEPS
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                step()
            torch.cuda.synchronize()
    per_cat, per_kernel, launches = defaultdict(float), defaultdict(float), 0
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            us = e.device_time / 3
            per_cat[category(e.name)] += us
            per_kernel[e.name] += us
            launches += 1
    gpu_ms = sum(per_cat.values()) / 1e3
    lines = [f"\n### {label} L={L}: wall {ms:.1f} ms/step, GPU busy {gpu_ms:.1f} ms/step, kernel launches/step {launches / 3:.0f}, "
             f"hidden_act={config.hidden_act}, hidden_dropout={config.hidden_dropout_prob}, attn_dropout={config.attention_probs_dropout_prob}, "
             f"emb={getattr(config, 'embedding_size', config.hidden_size)}, intermediate={config.intermediate_size}"]
    for c, us in sorted(per_cat.items(), key=lambda x: -x[1]):
        lines.append(f"  {c:18} {us / 1e3:7.2f} ms  {100 * us / 1e3 / gpu_ms:5.1f}%")
    lines.append("  top kernels:")
    for k, us in sorted(per_kernel.items(), key=lambda x: -x[1])[:8]:
        lines.append(f"    {us / 1e3:7.2f} ms  {k[:110]}")
    del model, opt
    torch.cuda.empty_cache()
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(0)
    out = [f"torch {torch.__version__}, {torch.cuda.get_device_name()}, batch {B}, train step = fwd+bwd+clip+AdamW"]
    for L in (64, 512):
        for label, hub, act in (("bert", "bert-base-uncased", None), ("albert", "albert-base-v2", None),
                                ("albert+gelu", "albert-base-v2", "gelu")):
            out.append(run(label, hub, L, act))
            print(out[-1], flush=True)
    (ROOT / "results/albert_profile.txt").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
