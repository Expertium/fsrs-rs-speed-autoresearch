"""Where a user's time goes: total ms plus the PROFILE plan/layout/lead/grad lines, with and
without the table-driven recency weight (FSRS_WFAST). One child process per (user, mode) so the
Rust eprintln lines are captured cleanly."""
import os
import pickle
import re
import subprocess
import sys

SPLIT = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\profiling\devbench\raw1000_split"
CHILD = r"""
import os, pickle, sys, time
sys.path.insert(0, r"C:\Users\Andrew\fsrs-rs-speed-autoresearch")
import fsrs_rs_python as mod
d, r, th, off = pickle.load(open(sys.argv[1], "rb"))
fsrs = mod.FSRS(parameters=[])
best = 1e9
for _ in range(int(sys.argv[2])):
    prm, secs = fsrs.compute_parameters_raw(d, r, th, off)
    best = min(best, secs * 1000.0)
print(f"TOTAL {best:.3f}")
"""
sizes = pickle.load(open(SPLIT + r"\index.pkl", "rb"))
users = [int(a) for a in sys.argv[1:]] or [322, 743, 597]
for u in users:
    for mode in ("shipped", "wfast"):
        env = dict(os.environ, FSRS_PROFILE="1", PYTHONIOENCODING="utf-8")
        env.pop("FSRS_WFAST", None)
        if mode == "wfast":
            env["FSRS_WFAST"] = "1"
        out = subprocess.run([sys.executable, "-c", CHILD, f"{SPLIT}\\u{u}.pkl", "3"],
                             capture_output=True, text=True, env=env)
        lines = [l.strip() for l in out.stderr.splitlines() if l.startswith("PROFILE")]
        total = re.search(r"TOTAL ([\d.]+)", out.stdout)
        last = {}
        for l in lines:
            k, v = l.split("PROFILE ")[1].split("=")[0], l.split("=")[1]
            last[k] = v
        print(f"user {u:5d} {sizes[u]:8d} {mode:8s} total={total.group(1) if total else '?':>7}  "
              f"plan={last.get('plan_ms', '?')} lead={last.get('lead_ms', '?')} "
              f"layout={last.get('layout_ms', '?')} batches={last.get('batches', '?')} "
              f"grad={last.get('pen', '?')}/{last.get('grad', '?')}", flush=True)
