"""In-process alternating A/B timing on chosen users: rep k runs A then B back to back, so slow
drift hits both. Reports per-user medians and the median of t_A/t_B. Usage:
  python profiling/ab_time.py <a.pyd> <b.pyd> [--reps N] [user ...]"""
import importlib.util
import os
import pickle
import statistics as st
import sys

SPLIT = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\profiling\devbench\raw1000_split"
args = sys.argv[1:]
reps = 5
if "--reps" in args:
    i = args.index("--reps")
    reps = int(args[i + 1])
    del args[i:i + 2]
a_pyd, b_pyd = args[0], args[1]
users = [int(x) for x in args[2:]]


def load(pyd):
    spec = importlib.util.spec_from_file_location("fsrs_rs_python", pyd)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fsrs_rs_python"] = mod
    spec.loader.exec_module(mod)
    cls = mod.FSRS
    del sys.modules["fsrs_rs_python"]
    return cls(parameters=[])


for k in list(os.environ):
    if k.startswith("FSRS_"):
        os.environ.pop(k)
sizes = pickle.load(open(SPLIT + r"\index.pkl", "rb"))
A, B = load(a_pyd), load(b_pyd)
ratios = []
for u in users:
    d, r, th, off = pickle.load(open(f"{SPLIT}\\u{u}.pkl", "rb"))
    ta, tb = [], []
    for _ in range(reps):
        ta.append(A.compute_parameters_raw(d, r, th, off)[1] * 1000)
        tb.append(B.compute_parameters_raw(d, r, th, off)[1] * 1000)
    ma, mb = st.median(ta), st.median(tb)
    ratios.append(ma / mb)
    print(f"user {u:5d} items {sizes[u]:8d}: A {ma:8.3f} ms  B {mb:8.3f} ms  "
          f"ratio {ma / mb:6.3f}  (min {min(ta):7.3f} / {min(tb):7.3f})", flush=True)
print(f"median ratio over {len(ratios)} users: {st.median(ratios):.4f}")
