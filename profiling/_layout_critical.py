"""Is the batch layout on the critical path? Compare the user's total time with the layout's two
write loops disabled (FSRS_LSKIP1=1 FSRS_LSKIP2=1: the batches come out garbage, so training does
the same instruction count on different data) against the normal run. If the total falls by about
the layout time, the helper's layout is serialized with training; if it barely moves, the layout
already hides under the training."""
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
print("TOTAL %.3f" % (min(fsrs.compute_parameters_raw(d, r, th, off)[1] for _ in range(3)) * 1000))
"""
print("cpus:", os.cpu_count())
sizes = pickle.load(open(SPLIT + r"\index.pkl", "rb"))
users = [int(a) for a in sys.argv[1:]] or [743, 597]
for u in users:
    for name, extra in (("normal", {}), ("nolayout", {"FSRS_LSKIP1": "1", "FSRS_LSKIP2": "1"})):
        env = dict(os.environ, FSRS_PROFILE="1", PYTHONIOENCODING="utf-8")
        for k in ("FSRS_WFAST", "FSRS_LSKIP1", "FSRS_LSKIP2", "FSRS_LREP"):
            env.pop(k, None)
        env.update(extra)
        out = subprocess.run([sys.executable, "-c", CHILD, f"{SPLIT}\\u{u}.pkl"],
                             capture_output=True, text=True, env=env)
        total = re.search(r"TOTAL ([\d.]+)", out.stdout)
        lay = re.search(r"layout_ms=([\d.]+)", out.stderr)
        plan = re.search(r"plan_ms=([\d.]+)", out.stderr)
        print(f"user {u:5d} items {sizes[u]:7d} {name:9s} total_ms={total.group(1) if total else '?':>8}"
              f" layout={lay.group(1) if lay else '?':>7} plan={plan.group(1) if plan else '?':>6}",
              flush=True)
