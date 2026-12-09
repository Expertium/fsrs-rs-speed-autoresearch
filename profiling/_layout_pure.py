"""Pure layout cost: FSRS_LREP=5 makes the build's layout run 5 times per batch (identical data, so
the training is unchanged) and layout_ms/5 is the per-pass cost with the training noise divided out."""
import os
import pickle
import re
import subprocess
import sys

SPLIT = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\profiling\devbench\raw1000_split"
CHILD = r"""
import importlib.util, os, pickle, sys
spec = importlib.util.spec_from_file_location("fsrs_rs_python", sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
d, r, th, off = pickle.load(open(sys.argv[2], "rb"))
mod.FSRS(parameters=[]).compute_parameters_raw(d, r, th, off)
"""
sizes = pickle.load(open(SPLIT + r"\index.pkl", "rb"))
pyd = sys.argv[1]
for u in [int(a) for a in sys.argv[2:]] or [743, 597]:
    for rep in ("1", "5"):
        env = dict(os.environ, FSRS_PROFILE="1", FSRS_LREP=rep, PYTHONIOENCODING="utf-8")
        out = subprocess.run([sys.executable, "-c", CHILD, pyd, f"{SPLIT}\\u{u}.pkl"],
                             capture_output=True, text=True, env=env)
        lay = re.search(r"layout_helper_ms=([\d.]+) batches=(\d+)", out.stderr)
        if lay:
            v = float(lay.group(1))
            print(f"user {u:5d} items {sizes[u]:7d} LREP={rep}  helper layout total={v:7.3f} ms "
                  f"per pass={v / int(rep):7.3f} ms over {lay.group(2)} batches", flush=True)
        else:
            print(f"user {u} LREP={rep}: no PROFILE line\n{out.stderr[-500:]}", flush=True)
