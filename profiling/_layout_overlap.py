"""Discriminator: is the helper's batch layout hidden under training, or serialized with it?
For a user with n_batches ~ 297, time the same call at FSRS_STEPS = 150 / 297 / 400 / 594 / 891.
  * layout-bound (overlapped): t grows only while steps < n_batches, then ~free (t(594) - t(297) small)
  * serialized:                 t grows linearly with steps from step 0 (t(594) - t(297) ~ 297*step)
Solo, min of 3, warm pages."""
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
fsrs = mod.FSRS(parameters=[])
print("TOTAL %.3f" % (min(fsrs.compute_parameters_raw(d, r, th, off)[1] for _ in range(3)) * 1000))
"""
u = int(sys.argv[1]) if len(sys.argv) > 1 else 597
for steps in (60, 150, 297, 400, 594, 891):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", FSRS_STEPS=str(steps))
    for k in ("FSRS_PROFILE", "FSRS_LSKIP1", "FSRS_LSKIP2", "FSRS_LREP", "FSRS_WFAST"):
        env.pop(k, None)
    out = subprocess.run([sys.executable, "-c", CHILD, f"{SPLIT}\\u{u}.pkl"],
                         capture_output=True, text=True, env=env)
    print(f"user {u} steps {steps:4d}: {out.stdout.strip()}", flush=True)
