"""Fixed-cost split: time with FSRS_STEPS=1 (plan + 1 step) vs 200 / 400 steps, for users
across the size range, so the per-user intercept and the per-step slope are separable.
PADSTAT off."""
import os
import pickle
import sys

sys.path.insert(0, r"C:\Users\Andrew\fsrs-rs-speed-autoresearch")
import fsrs_rs_python as mod

SPLIT = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\profiling\devbench\raw1000_split"
sizes = pickle.load(open(SPLIT + r"\index.pkl", "rb"))
order = sorted(sizes, key=lambda u: sizes[u])
picks = [order[0], order[len(order) // 2], order[-len(order) // 4], order[-1]]
for k in ("FSRS_PADSTAT", "FSRS_STEPS", "FSRS_N_EPOCHS", "FSRS_BATCH_SIZE", "FSRS_LR",
          "FSRS_PROFILE"):
    os.environ.pop(k, None)
backend = mod.FSRS(parameters=[])
print("user   items      s1        s100      s200      s400    (ms, min of 3)")
for u in picks:
    d, r, th, off = pickle.load(open(f"{SPLIT}\\u{u}.pkl", "rb"))
    row = []
    for steps in (1, 100, 200, 400):
        os.environ["FSRS_STEPS"] = str(steps)
        best = 1e9
        for _ in range(3):
            _, s = backend.compute_parameters_raw(d, r, th, off)
            best = min(best, s * 1000)
        row.append(best)
    print(f"{u:5d} {sizes[u]:8d}  " + "  ".join(f"{x:7.3f}" for x in row), flush=True)
