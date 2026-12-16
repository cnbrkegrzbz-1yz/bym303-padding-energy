"""Run everything that is left, in protocol order, and survive reboots.

1. night.py (blocks C, B, A, P; skips finished runs)
2. rerun_128w.py (the one kept run below 130 W)
3. predict.py check (IMDB, development data) -> results/predict_check.txt
4. predict.py lock (pre-registered model, before any Yelp run)
5. run_all.py D (Yelp), up to three passes
6. ext_all.py (protocol addendum 8: blocks W and M)
Every step is skipped when its result already exists, so the logon task can start this again.
Usage: chain.py
"""
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(Path(sys.executable).with_name("python.exe"))  # measurements always use python.exe
NO_WINDOW = 0x08000000  # started by pythonw at logon: no console window for children
LOG = ROOT / "results/progress_gece.log"
RUNS = ROOT / "results/runs.jsonl"
CHECK = ROOT / "results/predict_check.txt"
LOCK = ROOT / "results/yelp_tahmin.json"
ISI = Path.home() / "IsiKayit/kayitlar"
MUTEX = "Local\\bym303_chain"
D_RUNS = 30


def say(text):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%F %T')} chain: {text}\n")


def others_running():
    """Another experiment driver already alive (for example night.py started by hand)."""
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
                          "? CommandLine -match 'night\\.py|run_all\\.py|rerun_128w\\.py' | % ProcessId"],
                         capture_output=True, text=True, creationflags=NO_WINDOW).stdout.split()
    return [int(x) for x in out]


def power_mode():
    files = sorted(ISI.glob("*.csv"), key=lambda f: f.stat().st_mtime)
    if not files:
        return "?"
    return files[-1].read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1].split(";")[-1]


def step(args, out=None):
    with (out or LOG).open("a", encoding="utf-8") as f:
        return subprocess.run([PY, "-u", str(ROOT / "src" / args[0]), *args[1:]], cwd=ROOT,
                              stdout=f, stderr=subprocess.STDOUT, creationflags=NO_WINDOW).returncode


def count(block):
    return sum(json.loads(x)["block"] == block for x in RUNS.open(encoding="utf-8"))


def main():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    mutex = kernel32.CreateMutexW(None, False, MUTEX)  # held until this process exits
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        sys.exit("chain.py is already running")
    kernel32.SetThreadExecutionState(0x80000003)
    if "ALL STAGES DONE" in LOG.read_text(encoding="utf-8"):
        return
    say("started")
    while others_running():
        time.sleep(60)
    waited = 0
    while power_mode() != "Turbo" and waited < 1800:  # the GPU limit itself is enforced by run_all.py
        if waited % 600 == 0:
            say(f"waiting for Turbo, mode {power_mode()}")
        time.sleep(30)
        waited += 30
    say(f"power mode {power_mode()}")
    if "ALL DONE" not in LOG.read_text(encoding="utf-8") and step(["night.py"]) != 0:
        sys.exit(1)
    if "rerun_128w: DONE" not in LOG.read_text(encoding="utf-8") and step(["rerun_128w.py", "0"]) != 0:
        sys.exit(1)
    if not CHECK.exists():
        step(["predict.py", "check"], CHECK)
        say("predict check written")
    if not LOCK.exists():
        if step(["predict.py", "lock"]) != 0:
            say("lock FAILED")
            sys.exit(1)
        say("predictions locked")
    for _ in range(3):
        if count("D") >= D_RUNS:
            break
        step(["run_all.py", "D"])
    say(f"D runs: {count('D')}/{D_RUNS}")
    if count("D") >= D_RUNS:
        for _ in range(2):  # protocol addendum 8; ext_all.py skips finished runs
            step(["ext_all.py"])
        ext = ROOT / "results/runs_ext.jsonl"
        n = len(ext.read_text(encoding="utf-8").splitlines()) if ext.exists() else 0
        say(f"ext runs: {n}/42" + (" ALL STAGES DONE" if n >= 42 else ""))


if __name__ == "__main__":
    main()
