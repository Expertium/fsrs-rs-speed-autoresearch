"""Helper-thread layout time in two builds (PROFILE), so the fusion can be attributed: same user,
same process shape, min of 3 reps, reported per user."""
import os
import pickle
import re
import subprocess
import sys

SPLIT = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\profiling\devbench\raw1000_split"
CHILD = r"""
import importlib.util, os, pickle, sys
pyd, path = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("fsrs_rs_python", pyd)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
d, r, th, off = pickle.load(open(path, "rb"))
fsrs = mod.FSRS(parameters=[])
best = 1e9
for _ in range(3):
    best = min(best, fsrs.compute_parameters_raw(d, r, th, off)[1] * 1000)
print("TOTAL %.3f" % best)
"""
sizes = pickle.load(open(SPLIT + r"\index.pkl", "rb"))
builds = [("round5", r"profiling\measure\cand_round5.pyd"), ("fused", r"profiling\measure\cand_fused.pyd")]
for u in [int(a) for a in sys.argv[1:]] or [743, 597]:
    for tag, pyd in builds:
        env = dict(os.environ, FSRS_PROFILE="1", PYTHONIOENCODING="utf-8")
        out = subprocess.run([sys.executable, "-c", CHILD, pyd, f"{SPLIT}\\u{u}.pkl"],
                             capture_output=True, text=True, env=env)
        lay = re.search(r"layout_helper_ms=([\d.]+) batches=(\d+)", out.stderr)
        tot = re.search(r"TOTAL ([\d.]+)", out.stdout)
        print(f"user {u:5d} items {sizes[u]:7d} {tag:7s} total={tot.group(1) if tot else '?':>7} ms  "
              f"helper layout={lay.group(1) if lay else '?':>7} ms over {lay.group(2) if lay else '?':>4} batches",
              flush=True)
