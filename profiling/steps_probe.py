"""Quick probe: per-user LogLoss and ms for a set of step budgets, on users spanning the size range.

Confirms the shape of the step-budget idea before a full 1000-user sweep.
"""
import os
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import fsrs_rs_python as mod  # noqa: E402

SPLIT = REPO / "profiling" / "devbench" / "raw1000_split"
sizes = pickle.load(open(SPLIT / "index.pkl", "rb"))
order = sorted(sizes, key=lambda u: sizes[u])
picks = [order[0], order[len(order) // 10], order[len(order) // 2], order[-len(order) // 10], order[-1]]

BUDGETS = [0, 120, 240, 360, 480, 720, 1200]
KNOBS = ("FSRS_STEPS", "FSRS_N_EPOCHS", "FSRS_BATCH_SIZE", "FSRS_LR")


def run(user, budget):
    d, r, th, off = pickle.load(open(SPLIT / f"u{user}.pkl", "rb"))
    backend = mod.FSRS(parameters=[])
    for k in KNOBS:
        os.environ.pop(k, None)
    if budget:
        os.environ["FSRS_STEPS"] = str(budget)
        os.environ["FSRS_N_EPOCHS"] = "200"
    prm, secs = backend.compute_parameters_raw(d, r, th, off)
    ll = mod.FSRS(parameters=prm).evaluate_raw(d, r, th, off)
    return ll, secs * 1000.0


print(f"{'user':>8} {'items':>9} " + " ".join(f"{('bud' + str(b)) if b else 'e4':>13}" for b in BUDGETS))
for u in picks:
    cells = []
    for b in BUDGETS:
        ll, ms = run(u, b)
        cells.append(f"{ll:.4f}/{ms:5.2f}ms")
    print(f"{u:>8} {sizes[u]:>9} " + " ".join(f"{c:>13}" for c in cells), flush=True)
