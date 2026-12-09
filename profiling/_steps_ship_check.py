import json
import os
import pickle
import sys

sys.path.insert(0, r"C:\Users\Andrew\fsrs-rs-speed-autoresearch")
import fsrs_rs_python as mod

SPLIT = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\profiling\devbench\raw1000_split"
ref = json.load(open(r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\result\_ll1000_p.json"))["per_user"]
backend = mod.FSRS(parameters=[])
for u in ("1", "2", "3"):
    d, r, th, off = pickle.load(open(f"{SPLIT}\\u{u}.pkl", "rb"))
    for k in ("FSRS_STEPS", "FSRS_N_EPOCHS", "FSRS_BATCH_SIZE", "FSRS_LR", "FSRS_L2", "FSRS_WD"):
        os.environ.pop(k, None)
    p, s = backend.compute_parameters_raw(d, r, th, off)
    ll = mod.FSRS(parameters=p).evaluate_raw(d, r, th, off)
    print(f"user {u}: shipped {ll:.9f}  grid-s340 {ref[u]['s340']['ll']:.9f}  ms {s * 1000:.2f} (grid {ref[u]['s340']['ms']:.2f})")
