"""Driver for protocol addendum 8 (blocks W and M): resumable, one subprocess per run.

Results go to results/runs_ext.jsonl, apart from the main runs. A short unrecorded smoke run goes first.
Usage: ext_all.py
"""
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from run_all import MAX_TRIES, MIN_LIMIT_W, wait_for_full_power

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/runs_ext.jsonl"
ERR = ROOT / "results/errors.log"
REJECTED = ROOT / "results/excluded/rejected_ext.jsonl"
KEYS = ["block", "model", "seed", "policy"]
WINDOWS = ["fixed", "w32", "w256", "w1024", "w4096", "w25000"]


def grid():
    runs = []
    for seed in range(3):
        w = [("W", m, seed, p) for m in ("bert", "distilbert") for p in WINDOWS]
        random.Random(f"W{seed}").shuffle(w)
        runs += w
    for seed in range(3):
        runs += [("M", "bert", seed, p) for p in ("fixed", "bucket")]
    return runs


def is_valid(record):
    phases = [p for p in ("train", "infer") if p in record]
    return record["on_ac"] and all(record[p]["limit_min_w"] >= MIN_LIMIT_W for p in phases)


def launch(run, limit=0):
    cmd = [sys.executable, str(ROOT / "src/ext.py")]
    for key, value in zip(KEYS, run):
        cmd += ["--" + key, str(value)]
    if limit:
        cmd += ["--limit", str(limit)]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT / "src")
    line = next((x[7:] for x in p.stdout.splitlines() if x.startswith("RECORD ")), None)
    return p, line


def main():
    done = set()
    if OUT.exists():
        done = {tuple(json.loads(x)[k] for k in KEYS) for x in OUT.open(encoding="utf-8")}
    todo = [r for r in grid() if r not in done]
    print(f"ext: {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    for smoke in (("W", "distilbert", 0, "w256"), ("M", "distilbert", 0, "bucket")):
        p, line = launch(smoke, limit=320)
        if not line:
            with ERR.open("a", encoding="utf-8") as f:
                f.write(f"{time.ctime()} ext smoke {smoke}\n{p.stderr[-3000:]}\n")
            sys.exit(f"ext smoke test failed: {smoke}")
    print("ext: smoke tests ok", flush=True)
    for i, run in enumerate(todo, 1):
        for _ in range(MAX_TRIES):
            wait_for_full_power()
            t0 = time.time()
            p, line = launch(run)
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
        print(f"[ext {i}/{len(todo)}] {'ok' if line else 'FAIL'} {run} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
