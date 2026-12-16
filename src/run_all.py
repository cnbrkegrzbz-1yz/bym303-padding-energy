"""Resumable driver: skips finished runs, one subprocess per run. Usage: run_all.py [C A B] or, for protocol addendum 3, P then D"""
import ctypes
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/runs.jsonl"
ERR = ROOT / "results/errors.log"
REJECTED = ROOT / "results/excluded/rejected.jsonl"
MIN_LIMIT_W = 130  # normal limit is 140 W; modern standby caps it at 55 W, Armoury Crate Silent at 100 W (15.12)
MAX_TRIES = 3
KEYS = ["block", "model", "max_len", "batch", "seed", "n", "policy", "attn"]
MODELS = ["distilbert", "albert", "bert", "roberta"]


def block_runs(block, seed):
    if block == "C":
        grid = [(m, 512, 16, 25000, p, "sdpa") for m in ("bert", "distilbert") for p in ("fixed", "dynamic", "bucket")]
        grid += [("bert", L, 16, 25000, "dynamic", "sdpa") for L in (128, 256)]
    elif block == "A":
        lengths = (64, 128, 256, 384, 512)
        grid = [(m, L, 8, 0, "fixed", "sdpa") for m in MODELS for L in lengths]
        grid += [("bert", L, 8, 0, "fixed", "eager") for L in lengths]
    elif block == "P":
        grid = [(m, L, 16, 0, "fixed", "sdpa") for m in ("bert", "distilbert") for L in (64, 128, 256, 384, 512)]
    elif block == "D":
        grid = [(m, 512, 16, 25000, p, "sdpa") for m in ("bert", "distilbert") for p in ("fixed", "dynamic", "bucket")]
    else:
        grid = [(m, 256, 16, n, "fixed", "sdpa") for m in MODELS for n in (2500, 5000, 10000, 25000)]
    random.Random(f"{block}{seed}").shuffle(grid)
    return [(block, m, L, b, seed, n, p, a) for m, L, b, n, p, a in grid]


def power_limit_w():
    out = subprocess.run(["nvidia-smi", "--query-gpu=enforced.power.limit", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True)
    return float(out.stdout)


def wait_for_full_power():
    waited = 0
    while power_limit_w() < MIN_LIMIT_W:
        if waited % 600 == 0:
            print(f"waiting: GPU power limit {power_limit_w()} W {time.ctime()}", flush=True)
        time.sleep(10)
        waited += 10


def is_valid(record):
    return record["on_ac"] and all(record[p]["limit_min_w"] >= MIN_LIMIT_W for p in ("train", "infer"))


def main():
    blocks = sys.argv[1:] or ["C", "A", "B"]
    if "D" in blocks and not (ROOT / "results/yelp_tahmin.json").exists():
        sys.exit("Lock the Yelp predictions first: python src/predict.py lock")
    # Keep system and display on while this process lives: display-off enters modern standby.
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
    done = set()
    if OUT.exists():
        done = {tuple(json.loads(line)[k] for k in KEYS) for line in OUT.open(encoding="utf-8")}
    todo = [r for s in range(5) for b in blocks for r in block_runs(b, s) if r not in done]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    for i, run in enumerate(todo, 1):
        # Protocol addendum 5: A, P and D run on the performance cores; B and C keep the Windows default.
        script = ["pinned.py", "p"] if run[0] in "APD" else ["experiment.py"]
        cmd = [sys.executable, str(ROOT / "src" / script[0]), *script[1:]]
        for key, value in zip(KEYS, run):
            cmd += ["--" + key.replace("_", "-"), str(value)]
        for _ in range(MAX_TRIES):
            wait_for_full_power()
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            line = next((x[7:] for x in p.stdout.splitlines() if x.startswith("RECORD ")), None)
            if not line or is_valid(json.loads(line)):
                break
            with REJECTED.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            print(f"REJECTED (power limit) {run}", flush=True)
            line = None
        if p.returncode == 0 and line:
            with OUT.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        else:
            with ERR.open("a", encoding="utf-8") as f:
                f.write(f"{time.ctime()} {run}\n{p.stderr[-3000:]}\n")
        print(f"[{i}/{len(todo)}] {'ok' if line else 'FAIL'} {run} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
