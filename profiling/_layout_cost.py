"""Per-layout cost attribution: FSRS_LREP=5 gives layout_ms/5 (with layout repeated), and
FSRS_LSKIP1 / FSRS_LSKIP2 remove one half each. One child process per mode."""
import os
import pickle
import re
import subprocess
import sys

SPLIT = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\profiling\devbench\raw1000_split"
CHILD = r"""
import os, pickle, sys
sys.path.insert(0, r"C:\Users\Andrew\fsrs-rs-speed-autoresearch")
import fsrs_rs_python as mod
d, r, th, off = pickle.load(open(sys.argv[1], "rb"))
mod.FSRS(parameters=[]).compute_parameters_raw(d, r, th, off)
"""
MODES = {
    "base": {},
    "x5": {"FSRS_LREP": "5"},
    "x5_nodt": {"FSRS_LREP": "5", "FSRS_LSKIP1": "1"},
    "x5_nowt": {"FSRS_LREP": "5", "FSRS_LSKIP2": "1"},
    "x5_neither": {"FSRS_LREP": "5", "FSRS_LSKIP1": "1", "FSRS_LSKIP2": "1"},
    "x5_wfast": {"FSRS_LREP": "5", "FSRS_WFAST": "1"},
}
sizes = pickle.load(open(SPLIT + r"\index.pkl", "rb"))
users = [int(a) for a in sys.argv[1:]] or [743, 597]
for u in users:
    for name, extra in MODES.items():
        env = dict(os.environ, FSRS_PROFILE="1", PYTHONIOENCODING="utf-8")
        for k in ("FSRS_WFAST", "FSRS_LSKIP1", "FSRS_LSKIP2", "FSRS_LREP"):
            env.pop(k, None)
        env.update(extra)
        out = subprocess.run([sys.executable, "-c", CHILD, f"{SPLIT}\\u{u}.pkl"],
                             capture_output=True, text=True, env=env)
        ms = re.search(r"layout_ms=([\d.]+)", out.stderr)
        nb = re.search(r"batches=(\d+)", out.stderr)
        plan = re.search(r"plan_ms=([\d.]+)", out.stderr)
        v = float(ms.group(1)) if ms else float("nan")
        rep = int(extra.get("FSRS_LREP", "1"))
        print(f"user {u:5d} items {sizes[u]:7d} {name:11s} layout_total={v:7.3f} "
              f"per_layout_us={v * 1000 / max(rep, 1):7.2f} batches={nb.group(1) if nb else '?':>6} "
              f"plan_ms={plan.group(1) if plan else '?':>7}", flush=True)
