"""Run one user per subprocess so Rust's println! (PADSTAT) can be captured from the child's
stdout. Prints the batch-plan shape: batches, preds, slots, util, and where the padding goes."""
import os
import pickle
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
sizes = pickle.load(open(SPLIT + r"\index.pkl", "rb"))
users = [int(a) for a in sys.argv[1:]]
for u in users:
    env = dict(os.environ, FSRS_PADSTAT="1", PYTHONIOENCODING="utf-8")
    out = subprocess.run([sys.executable, "-c", CHILD, f"{SPLIT}\\u{u}.pkl"],
                         capture_output=True, text=True, env=env)
    line = next((l for l in out.stdout.splitlines() if l.startswith("PADSTAT")), "")
    print(f"user {u} items {sizes[u]}: {line}", flush=True)
    if not line:
        print(out.stderr[-2000:], flush=True)
