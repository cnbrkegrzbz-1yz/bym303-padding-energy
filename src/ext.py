"""Protocol addendum 8: two extension blocks, measured with the unmodified helpers of experiment.py.

W: inference only, IMDB test set, L=512, batch 32. The order is a random permutation; policy
   "fixed" pads to 512, "wK" sorts by length inside consecutive windows of K requests (w32 equals
   dynamic padding, w25000 the full sort of block C). Weights do not change the work, so the
   pretrained model is used without fine-tuning and no accuracy is reported.
M: block C's BERT run (L=512, batch 16, n=25000) for three epochs instead of one; fixed vs bucket.
   Batches are drawn again in every epoch; the learning-rate schedule spans all epochs.
Runs pinned to the performance cores like A, P and D. Prints one "RECORD {json}" line.
Usage: ext.py --block W|M --model M --policy P --seed S [--limit N]   (limit: smoke test only)
"""
import argparse
import json
import platform
import time

import numpy as np
import psutil
import pynvml
import torch
import transformers
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig, AutoModelForSequenceClassification

import experiment as ex
import pinned

MAX_LEN, EPOCHS = 512, 3


def window_order(test, seed, policy):
    order = np.random.default_rng(7 + seed).permutation(len(test.labels))
    if policy.startswith("w"):
        k = int(policy[1:])
        order = np.concatenate([c[np.argsort(-test.size(c, MAX_LEN), kind="stable")]
                                for c in np.array_split(order, range(k, len(order), k))])
    return order


def infer(model, test, order, pad_to_max, idle_w):
    model.eval()
    ex.warm_up(model, MAX_LEN, ex.EVAL_BATCH, train=False)
    real = padded = 0
    logits = []
    with ex.Meter(idle_w) as meter, torch.inference_mode():
        for i in range(0, len(order), ex.EVAL_BATCH):
            ids, mask, _, tokens = test.batch(order[i:i + ex.EVAL_BATCH], MAX_LEN, pad_to_max)
            logits.append(forward_logits(model, ids, mask))
            real += tokens
            padded += ids.numel()
    return meter.result | {"examples": len(order), "real_tokens": real, "padded_tokens": padded}, torch.cat(logits)


def forward_logits(model, ids, mask):
    return ex.forward(model, ids, mask).logits.float()


def run_w(args, model, idle_w):
    test = ex.TokenData("bert", "test")
    order = window_order(test, args.seed, args.policy)[:args.limit or None]
    result, _ = infer(model, test, order, args.policy == "fixed", idle_w)
    return {"infer": result}


def run_m(args, model, idle_w):
    train, test = ex.TokenData("bert", "train"), ex.TokenData("bert", "test")
    rng = np.random.default_rng(1000 + args.seed)
    idx = ex.nested_subset(train.labels, 25000, args.seed)[:args.limit or None]
    epochs = [ex.make_batches(train, idx, MAX_LEN, 16, args.policy, rng) for _ in range(EPOCHS)]
    pad_to_max = args.policy == "fixed"
    opt = ex.optimizer_for(model)
    steps = sum(len(e) for e in epochs)
    warm = max(1, round(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    torch.manual_seed(args.seed)
    model.train()
    ex.warm_up(model, MAX_LEN, 16, train=True)
    real = padded = 0
    with ex.Meter(idle_w) as meter:
        for batches in epochs:
            for b in batches:
                ids, mask, labels, tokens = train.batch(b, MAX_LEN, pad_to_max)
                loss = ex.forward(model, ids, mask, labels).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                real += tokens
                padded += ids.numel()
    out = {"steps": steps, "epochs": EPOCHS, "final_loss": loss.item(),
           "train": meter.result | {"examples": len(idx) * EPOCHS, "real_tokens": real, "padded_tokens": padded}}
    del opt
    # Same evaluation as experiment.run_real.
    order = np.random.default_rng(7).permutation(len(test.labels))[:args.limit or None]
    if args.policy == "bucket":
        order = order[np.argsort(-test.size(order, MAX_LEN), kind="stable")]
    out["infer"], logits = infer(model, test, order, pad_to_max, idle_w)
    score = torch.softmax(logits, -1)[:, 1].cpu().numpy()
    y, pred = test.labels[order], (score > 0.5).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    out["metrics"] = {"accuracy": accuracy_score(y, pred), "precision": p, "recall": r, "f1": f1,
                      "auc": roc_auc_score(y, score) if len(set(y)) > 1 else float("nan")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", choices=["W", "M"], required=True)
    ap.add_argument("--model", choices=["bert", "distilbert"], required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pinned.high_qos()
    psutil.Process().cpu_affinity(pinned.P_CORES)
    torch.cuda.set_per_process_memory_fraction(0.9)
    torch.manual_seed(args.seed)
    hub_name, _ = ex.MODELS[args.model]
    config = AutoConfig.from_pretrained(hub_name, num_labels=2)
    model = AutoModelForSequenceClassification.from_pretrained(
        hub_name, config=config, attn_implementation="sdpa", dtype=torch.float32).cuda()
    idle_w, start_temp = ex.settle()
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        out = run_w(args, model, idle_w) if args.block == "W" else run_m(args, model, idle_w)
    record = {"block": args.block, "model": args.model, "max_len": MAX_LEN,
              "batch": ex.EVAL_BATCH if args.block == "W" else 16, "seed": args.seed,
              "n": 0 if args.block == "W" else 25000, "policy": args.policy, "attn": "sdpa",
              "limit": args.limit} | out | {
        "params": sum(p.numel() for p in model.parameters()),
        "idle_w": idle_w, "start_temp_c": start_temp, "on_ac": psutil.sensors_battery().power_plugged,
        "cpu_affinity": psutil.Process().cpu_affinity(),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "env": {"torch": torch.__version__, "transformers": transformers.__version__,
                "python": platform.python_version(), "driver": pynvml.nvmlSystemGetDriverVersion()},
    }
    print("RECORD " + json.dumps(record, default=float), flush=True)


if __name__ == "__main__":
    main()
