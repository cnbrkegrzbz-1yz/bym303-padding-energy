"""Diagnosis for protocol addendum 5: same run under four scheduling modes, interleaved."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/teshis/cekirdek.jsonl"
PLAN = [(m, "64") for m in ("default", "p", "e", "qos", "p", "default")] + [("e", "512"), ("p", "512")]

for mode, length in PLAN:
    cmd = [sys.executable, str(ROOT / "src/pinned.py"), mode, "--block", "A", "--model", "bert",
           "--max-len", length, "--batch", "8", "--seed", "0"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    line = next((x[7:] for x in p.stdout.splitlines() if x.startswith("RECORD ")), None)
    with OUT.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"mode": mode} | (json.loads(line) if line else {"error": p.stderr[-2000:]})) + "\n")
