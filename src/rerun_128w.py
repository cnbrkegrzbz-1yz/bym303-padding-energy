"""Protocol addendum 6 correction: rerun the one kept run whose GPU limit dipped to 128.3 W.

Waits for night.py to finish, moves that record to results/excluded/kept_128w.jsonl and
measures it again with run_all.py C (same unpinned setup as the rest of block C).
Usage: rerun_128w.py <night.py pid, or 0>
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/runs.jsonl"
MOVED = ROOT / "results/excluded/kept_128w.jsonl"
BACKUP = ROOT / "yedek/runs_before_128w_rerun.jsonl"
LOG = ROOT / "results/progress_gece.log"
TARGET = {"block": "C", "model": "bert", "max_len": 512, "policy": "fixed", "seed": 0}


def say(text):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%F %T')} rerun_128w: {text}\n")


def alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def is_target(line):
    r = json.loads(line)
    return all(r[k] == v for k, v in TARGET.items())


def main():
    pid = int(sys.argv[1])
    while pid and alive(pid):  # pid 0: called by chain.py, nothing to wait for
        time.sleep(60)
    if "ALL DONE" not in LOG.read_text(encoding="utf-8"):
        say("night.py did not finish; nothing done")
        sys.exit(1)
    lines = RUNS.read_text(encoding="utf-8").splitlines(keepends=True)
    old = [x for x in lines if is_target(x)]
    if len(old) == 1 and json.loads(old[0])["train"]["limit_min_w"] < 130:
        shutil.copy2(RUNS, BACKUP)
        tmp = RUNS.with_suffix(".tmp")
        tmp.write_text("".join(x for x in lines if x not in old), encoding="utf-8")
        os.replace(tmp, RUNS)
        with MOVED.open("a", encoding="utf-8") as f:
            f.write(old[0])
        say("moved the 128.3 W run to excluded/kept_128w.jsonl")
    for _ in range(3):
        if any(is_target(x) for x in RUNS.read_text(encoding="utf-8").splitlines()):
            say("DONE")
            return
        with LOG.open("a", encoding="utf-8") as f:
            subprocess.run([sys.executable, "-u", str(ROOT / "src/run_all.py"), "C"],
                           stdout=f, stderr=subprocess.STDOUT)
    say("FAILED: run still missing")
    sys.exit(1)


if __name__ == "__main__":
    main()
