"""Run experiment.py (blocks A-C) or extra.py (P, D) unmodified, with the Windows scheduling fixed.

Usage: pinned.py <mode> <experiment arguments>
Modes: default (Windows decides), qos (opt out of background throttling), p (qos + performance cores), e (efficiency cores).
"""
import ctypes
import runpy
import sys
from pathlib import Path

import psutil

P_CORES, E_CORES = list(range(12)), list(range(12, 20))  # i7-13650HX: 6 P-cores with two threads each, 8 E-cores


class PowerThrottling(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("control", ctypes.c_uint32), ("state", ctypes.c_uint32)]


def high_qos():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    state = PowerThrottling(1, 1, 0)  # control execution speed, throttling off
    if not k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, ctypes.byref(state), ctypes.sizeof(state)):
        raise ctypes.WinError(ctypes.get_last_error())


def main():
    mode = sys.argv.pop(1)
    if mode in ("qos", "p"):
        high_qos()
    if mode in ("p", "e"):
        cores = P_CORES if mode == "p" else E_CORES
        psutil.Process().cpu_affinity(cores)
        assert psutil.Process().cpu_affinity() == cores
    block = sys.argv[sys.argv.index("--block") + 1]
    script = Path(__file__).with_name("extra.py" if block in "PD" else "experiment.py")
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
