"""Protocol addenda 4-5: finish C and B, archive the first block A, then measure A and P on pinned cores.

Usage: night.py. Safe to restart: finished steps are skipped.
"""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/runs.jsonl"
OLD_A = ROOT / "results/excluded/A_ilk_olcum.jsonl"
BACKUP = ROOT / "yedek/runs_ana.jsonl"
IDLE = ROOT / "results/cpu_log/bosta.csv"
LOG = ROOT / "results/progress_gece.log"
MAIN_RUNS = {"C": 40, "B": 80}
NIGHT_RUNS = {"A": 125, "P": 50}
SAMPLE_S = 30


class LastInput(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint), ("tick", ctypes.c_uint)]


def log_idle():
    info = LastInput(ctypes.sizeof(LastInput), 0)
    ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info))
    idle = ((ctypes.windll.kernel32.GetTickCount() - info.tick) & 0xFFFFFFFF) / 1000
    with IDLE.open("a", encoding="utf-8") as f:
        f.write(f"{time.time():.0f},{idle:.0f}\n")


def say(text):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%F %T')} {text}\n")


def missing(target):
    blocks = [json.loads(x)["block"] for x in RUNS.open(encoding="utf-8")]
    return {b: n - blocks.count(b) for b, n in target.items() if blocks.count(b) != n}


def measure(target):
    """Run the driver until every block is complete; failed runs get two more chances."""
    for _ in range(3):
        if not missing(target):
            return
        with LOG.open("a", encoding="utf-8") as f:
            p = subprocess.Popen([sys.executable, "-u", str(ROOT / "src/run_all.py"), *target],
                                 stdout=f, stderr=subprocess.STDOUT)
            while True:
                try:
                    p.wait(SAMPLE_S)
                    break
                except subprocess.TimeoutExpired:
                    log_idle()
    if missing(target):
        say(f"STOPPED, runs missing: {missing(target)}")
        sys.exit(1)


def archive_block_a():
    lines = RUNS.read_text(encoding="utf-8").splitlines(keepends=True)
    old = [x for x in lines if json.loads(x)["block"] == "A"]
    shutil.copy2(RUNS, BACKUP)
    tmp = RUNS.with_suffix(".tmp")
    tmp.write_text("".join(x for x in lines if x not in old), encoding="utf-8")
    old_tmp = OLD_A.with_suffix(".tmp")
    old_tmp.write_text("".join(old), encoding="utf-8")
    # runs.jsonl first: a crash in between leaves the backup and is caught by the check in main.
    os.replace(tmp, RUNS)
    os.replace(old_tmp, OLD_A)
    say(f"archived {len(old)} block A runs")


def main():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)  # system and display stay on
    say("started")
    if not OLD_A.exists():
        if BACKUP.exists():
            sys.exit("Interrupted while archiving; check yedek/runs_ana.jsonl by hand")
        measure(MAIN_RUNS)
        archive_block_a()
    measure(NIGHT_RUNS)
    say("ALL DONE")


if __name__ == "__main__":
    main()
