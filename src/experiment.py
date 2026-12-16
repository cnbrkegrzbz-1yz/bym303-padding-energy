"""Run one measured configuration in its own process and print one JSON record."""
import argparse
import contextlib
import json
import math
import platform
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import pynvml
import torch
import transformers
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig, AutoModelForSequenceClassification

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "distilbert": ("distilbert-base-uncased", "bert"),
    "albert": ("albert-base-v2", "albert"),
    "bert": ("bert-base-uncased", "bert"),
    "roberta": ("roberta-base", "roberta"),
}
EVAL_BATCH = 32
POOL_BATCHES = 50  # bucketing sorts by length inside pools of this many batches
MIN_PHASE_SECONDS = 30.0

pynvml.nvmlInit()
GPU = pynvml.nvmlDeviceGetHandleByIndex(0)


def gpu_power_w():
    return pynvml.nvmlDeviceGetPowerUsage(GPU) / 1000.0


def gpu_limit_w():
    return pynvml.nvmlDeviceGetEnforcedPowerLimit(GPU) / 1000.0


def gpu_temp_c():
    return pynvml.nvmlDeviceGetTemperature(GPU, pynvml.NVML_TEMPERATURE_GPU)


def gpu_energy_j():
    return pynvml.nvmlDeviceGetTotalEnergyConsumption(GPU) / 1000.0


class Meter:
    """Measures time, GPU energy, peak RAM and peak VRAM of the enclosed block."""

    def __init__(self, idle_w):
        self.idle_w = idle_w
        self.samples = []
        self.stop = threading.Event()

    def _sample(self):
        proc = psutil.Process()
        while not self.stop.is_set():
            self.samples.append((
                time.perf_counter(), gpu_power_w(), proc.memory_info().rss, gpu_temp_c(),
                pynvml.nvmlDeviceGetClockInfo(GPU, pynvml.NVML_CLOCK_SM), gpu_limit_w(),
            ))
            self.stop.wait(0.1)

    def __enter__(self):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        psutil.cpu_percent()
        self.cpu0 = time.process_time()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        self.wall0 = time.time()  # aligns the phase with the external CPU power log
        self.e0, self.t0 = gpu_energy_j(), time.perf_counter()
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        seconds = time.perf_counter() - self.t0
        joules = gpu_energy_j() - self.e0
        self.stop.set()
        self.thread.join()
        s = np.array(self.samples)
        self.result = {
            "seconds": seconds,
            "start_unix": self.wall0,
            "end_unix": self.wall0 + seconds,
            "gpu_j": joules,
            "gpu_j_net": joules - self.idle_w * seconds,
            "gpu_j_sampled": float(np.trapezoid(s[:, 1], s[:, 0]) / (s[-1, 0] - s[0, 0]) * seconds),
            "ram_peak_mb": s[:, 2].max() / 2**20,
            "vram_peak_mb": torch.cuda.max_memory_allocated() / 2**20,
            "vram_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
            "cpu_process_s": time.process_time() - self.cpu0,
            "cpu_system_pct": psutil.cpu_percent(),
            "temp_max_c": s[:, 3].max(),
            "clock_mean_mhz": s[:, 4].mean(),
            "limit_min_w": s[:, 5].min(),
            "limit_max_w": s[:, 5].max(),
        }


class TokenData:
    def __init__(self, tokenizer, split):
        z = np.load(ROOT / f"data/{tokenizer}_{split}.npz")
        self.flat, self.lengths, self.labels = z["flat"], z["lengths"], z["labels"]
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)])
        self.cls, self.sep, self.pad = z["special"]

    def size(self, idx, max_len):
        return np.minimum(self.lengths[idx] + 2, max_len)

    def batch(self, idx, max_len, pad_to_max):
        sizes = self.size(idx, max_len)
        width = max_len if pad_to_max else sizes.max()
        ids = np.full((len(idx), width), self.pad, dtype=np.int64)
        for row, (i, size) in enumerate(zip(idx, sizes)):
            start = self.offsets[i]
            ids[row, 0] = self.cls
            ids[row, 1:size - 1] = self.flat[start:start + size - 2]
            ids[row, size - 1] = self.sep
        mask = (np.arange(width) < sizes[:, None]).astype(np.int64)
        to_gpu = lambda a: torch.from_numpy(a).pin_memory().cuda(non_blocking=True)
        return to_gpu(ids), to_gpu(mask), to_gpu(self.labels[idx]), int(sizes.sum())


def nested_subset(labels, n, seed):
    """Class-balanced; the subset for a smaller n is contained in the one for a larger n."""
    rng = np.random.default_rng(seed)
    per_class = [rng.permutation(np.flatnonzero(labels == c))[:n // 2] for c in (0, 1)]
    return np.concatenate(per_class)


def make_batches(data, idx, max_len, batch, policy, rng):
    order = rng.permutation(idx)
    if policy != "bucket":
        return [order[i:i + batch] for i in range(0, len(order), batch)]
    batches = []
    pool = batch * POOL_BATCHES
    for start in range(0, len(order), pool):
        chunk = order[start:start + pool]
        chunk = chunk[np.argsort(data.size(chunk, max_len), kind="stable")]
        batches += [chunk[i:i + batch] for i in range(0, len(chunk), batch)]
    return [batches[i] for i in rng.permutation(len(batches))]


def forward(model, ids, mask, labels=None):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(input_ids=ids, attention_mask=mask, labels=labels)


def optimizer_for(model):
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    groups = [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=2e-5, fused=True)


def settle():
    """Wait for the GPU to cool, then record idle power."""
    deadline = time.time() + 180
    while gpu_temp_c() > 60 and time.time() < deadline:
        time.sleep(2)
    start_temp = gpu_temp_c()
    return float(np.mean([(time.sleep(0.1), gpu_power_w())[1] for _ in range(50)])), start_temp


def warm_up(model, max_len, batch, train):
    """Unmeasured steps that leave the weights unchanged."""
    ids = torch.randint(1000, 20000, (batch, max_len), device="cuda")
    mask = torch.ones_like(ids)
    labels = torch.zeros(batch, dtype=torch.long, device="cuda")
    for _ in range(5):
        if train:
            forward(model, ids, mask, labels).loss.backward()
            model.zero_grad(set_to_none=True)
        else:
            with torch.inference_mode():
                forward(model, ids, mask)


def run_real(args, model, tokenizer, idle_w):
    train, test = TokenData(tokenizer, "train"), TokenData(tokenizer, "test")
    rng = np.random.default_rng(1000 + args.seed)
    idx = nested_subset(train.labels, args.n, args.seed)
    batches = make_batches(train, idx, args.max_len, args.batch, args.policy, rng)
    pad_to_max = args.policy == "fixed"
    opt = optimizer_for(model)
    steps = len(batches)
    warm = max(1, round(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    torch.manual_seed(args.seed)
    model.train()
    warm_up(model, args.max_len, args.batch, train=True)
    real = padded = 0
    with Meter(idle_w) as meter:
        for b in batches:
            ids, mask, labels, tokens = train.batch(b, args.max_len, pad_to_max)
            loss = forward(model, ids, mask, labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            real += tokens
            padded += ids.numel()
    out = {"steps": steps, "final_loss": loss.item(),
           "train": meter.result | {"examples": len(idx), "real_tokens": real, "padded_tokens": padded}}
    del opt

    model.eval()
    order = np.random.default_rng(7).permutation(len(test.labels))
    if args.policy == "bucket":
        order = order[np.argsort(-test.size(order, args.max_len), kind="stable")]
    warm_up(model, args.max_len, EVAL_BATCH, train=False)
    real = padded = 0
    logits = []
    with Meter(idle_w) as meter, torch.inference_mode():
        for i in range(0, len(order), EVAL_BATCH):
            ids, mask, _, tokens = test.batch(order[i:i + EVAL_BATCH], args.max_len, pad_to_max)
            logits.append(forward(model, ids, mask).logits.float())
            real += tokens
            padded += ids.numel()
    score = torch.softmax(torch.cat(logits), -1)[:, 1].cpu().numpy()
    y, pred = test.labels[order], (score > 0.5).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    out["infer"] = meter.result | {"examples": len(order), "real_tokens": real, "padded_tokens": padded}
    out["metrics"] = {"accuracy": accuracy_score(y, pred), "precision": p, "recall": r,
                      "f1": f1, "auc": roc_auc_score(y, score)}
    return out


def run_length(args, model, idle_w):
    ids = torch.randint(1000, 20000, (args.batch, args.max_len), device="cuda")
    mask = torch.ones_like(ids)
    labels = torch.arange(args.batch, device="cuda") % 2
    out = {}
    for phase in ("train", "infer"):
        is_train = phase == "train"
        model.train(is_train)
        opt = optimizer_for(model) if is_train else None

        def step():
            if is_train:
                forward(model, ids, mask, labels).loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            else:
                with torch.inference_mode():
                    forward(model, ids, mask)

        for _ in range(5):
            step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            step()
        torch.cuda.synchronize()
        steps = math.ceil(MIN_PHASE_SECONDS / ((time.perf_counter() - t0) / 10))
        with Meter(idle_w) as meter:
            for _ in range(steps):
                step()
        n = steps * args.batch
        out[phase] = meter.result | {"examples": n, "real_tokens": n * args.max_len,
                                     "padded_tokens": n * args.max_len}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", choices=["A", "B", "C"], required=True)
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--max-len", type=int, required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--policy", choices=["fixed", "dynamic", "bucket"], default="fixed")
    ap.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa")
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.9)
    torch.manual_seed(args.seed)
    hub_name, tokenizer = MODELS[args.model]
    config = AutoConfig.from_pretrained(hub_name, num_labels=2)
    model = AutoModelForSequenceClassification.from_pretrained(
        hub_name, config=config, attn_implementation=args.attn, dtype=torch.float32).cuda()
    idle_w, start_temp = settle()
    pin = sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if args.attn == "sdpa" else contextlib.nullcontext()
    with pin:
        out = run_length(args, model, idle_w) if args.block == "A" else run_real(args, model, tokenizer, idle_w)
    record = vars(args) | out | {
        "params": sum(p.numel() for p in model.parameters()),
        "idle_w": idle_w, "start_temp_c": start_temp, "on_ac": psutil.sensors_battery().power_plugged,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "env": {"torch": torch.__version__, "transformers": transformers.__version__,
                "python": platform.python_version(), "driver": pynvml.nvmlSystemGetDriverVersion()},
    }
    print("RECORD " + json.dumps(record, default=float), flush=True)


if __name__ == "__main__":
    main()
