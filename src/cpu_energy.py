"""CPU package energy of a time window, from the LibreHardwareMonitor log (IsiKayit task, ~2 s period).

Each logged power value is the average since the previous update, so a row covers the interval
that ends at its timestamp. Timestamps have 1 s resolution, hence an edge error of a few seconds.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

# Copies in results/cpu_log are read too, because the logger deletes files after 7 days.
DIRS = [Path("C:/Users/Asus/IsiKayit/kayitlar"), Path(__file__).resolve().parents[1] / "results/cpu_log"]
MAX_GAP_S = 10


@lru_cache(maxsize=1)
def power_log():
    files = {}
    for f in (f for d in DIRS for f in d.glob("kayit_202612*.csv")):
        if f.name not in files or f.stat().st_size > files[f.name].stat().st_size:
            files[f.name] = f  # a copy taken while logging is shorter than the live file
    parts = [pd.read_csv(f, sep=";", decimal=",", usecols=["Zaman", "CPU_Guc_W"], on_bad_lines="skip")
             for f in files.values()]
    df = pd.concat(parts)
    t = pd.to_datetime(df.Zaman, errors="coerce").dt.tz_localize("Europe/Istanbul")
    w = pd.to_numeric(df.CPU_Guc_W, errors="coerce")
    ok = (t.notna() & w.notna() & (w > 0) & (w < 250)).to_numpy()
    unix = (t[ok] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy()
    order = np.argsort(unix, kind="stable")
    return unix[order], w[ok].to_numpy()[order]


def cpu_joules(start, end):
    """Joules in [start, end], or NaN when the log has a gap in the window."""
    if not np.isfinite(start):
        return np.nan
    t, w = power_log()
    i, j = np.searchsorted(t, start, "right"), np.searchsorted(t, end, "left")
    if i == 0 or j >= len(t) or np.diff(t[i - 1:j + 1]).max() > MAX_GAP_S:
        return np.nan
    edges = np.clip(t[i - 1:j + 1], start, end)
    return float(np.sum(np.diff(edges) * w[i:j + 1]))
