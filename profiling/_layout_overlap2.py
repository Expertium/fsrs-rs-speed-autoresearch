"""Does the helper's batch layout overlap with training? FSRS_LREP=k lays out every batch k times
and keeps the last result, so the training data is IDENTICAL and only the layout work doubles. If
the total time rises by ~layout_ms for each extra repetition the layout is serialized with the
training; if the total stays flat it is hidden."""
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
fsrs = mod.FSRS(parameters=[])
print("TOTAL %.3f" % (min(fsrs.compute_parameters_raw(d, r, th, off)[1] for _ in range(4)) * 1000))
"""
users = [int(a) for a in sys.argv[1:]] or [597, 743]
for u in users:
    for rep in ("1", "2", "3"):
        env = dict(os.environ, PYTHONIOENCODING="utf-8", FSRS_PROFILE="1", FSRS_LREP=rep)
        out = subprocess.run([sys.executable, "-c", CHILD, f"{SPLIT}\\u{u}.pkl"],
                             capture_output=True, text=True, env=env)
        total = re.search(r"TOTAL ([\d.]+)", out.stdout)
        lay = re.search(r"layout_ms=([\d.]+)", out.stderr)
        print(f"user {u} LREP={rep}: total={total.group(1) if total else '?':>7} "
              f"layout={lay.group(1) if lay else '?':>7}", flush=True)
