"""Feasibility pilot: throughput, VRAM and GPU energy of one training step per model and length.

Synthetic token ids are enough here: cost depends on shape, not on content.
Pilot numbers are for planning only and must not be reported as results.
"""
import gc
import time

import pynvml
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification

MODELS = [
    "distilbert-base-uncased",
    "albert-base-v2",
    "bert-base-uncased",
    "roberta-base",
]
LENGTHS = [64, 128, 256, 512]
BATCH = 16
WARMUP_STEPS = 5
MIN_SECONDS = 6.0

pynvml.nvmlInit()
GPU = pynvml.nvmlDeviceGetHandleByIndex(0)


def energy_j():
    return pynvml.nvmlDeviceGetTotalEnergyConsumption(GPU) / 1000.0


def measure(step):
    for _ in range(WARMUP_STEPS):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    e0, t0, n = energy_j(), time.perf_counter(), 0
    while time.perf_counter() - t0 < MIN_SECONDS:
        step()
        torch.cuda.synchronize()
        n += 1
    dt, de = time.perf_counter() - t0, energy_j() - e0
    vram = torch.cuda.max_memory_allocated() / 2**20
    return n * BATCH / dt, de / (n * BATCH), de / dt, vram


print(f"{'model':26}{'L':>5}{'phase':>7}{'ex/s':>9}{'J/ex':>8}{'W':>7}{'VRAM MB':>9}", flush=True)
for name in MODELS:
    config = AutoConfig.from_pretrained(name, num_labels=2)
    model = AutoModelForSequenceClassification.from_config(config).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    for length in LENGTHS:
        ids = torch.randint(1000, 20000, (BATCH, length), device="cuda")
        mask = torch.ones_like(ids)
        labels = torch.randint(0, 2, (BATCH,), device="cuda")

        def train_step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        def infer_step():
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                model(input_ids=ids, attention_mask=mask)

        for phase, step in (("train", train_step), ("infer", infer_step)):
            model.train(phase == "train")
            try:
                rate, joules, watts, vram = measure(step)
                print(f"{name:26}{length:5}{phase:>7}{rate:9.1f}{joules:8.3f}{watts:7.1f}{vram:9.0f}", flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"{name:26}{length:5}{phase:>7}      OOM", flush=True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
