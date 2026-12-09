"""Bit-for-bit check of a candidate .pyd against a reference on the raw1000 arena path: does
compute_parameters_raw return EXACTLY the same 34 parameters (and the same eval LogLoss)?
Usage: python profiling/check_bitexact.py <ref.pyd> <cand.pyd> [n_users]"""
import importlib.util
import os
import pickle
import sys

SPLIT = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\profiling\devbench\raw1000_split"


def load(pyd):
    spec = importlib.util.spec_from_file_location("fsrs_rs_python", pyd)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


for k in list(os.environ):
    if k.startswith("FSRS_"):
        os.environ.pop(k)
ref, cand = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
users = sorted(pickle.load(open(SPLIT + r"\index.pkl", "rb")))[:n]
mods = {"ref": load(ref), "cand": load(cand)}
bad = 0
for u in users:
    d, r, th, off = pickle.load(open(f"{SPLIT}\\u{u}.pkl", "rb"))
    out = {}
    for tag, mod in mods.items():
        prm, secs = mod.FSRS(parameters=[]).compute_parameters_raw(d, r, th, off)
        ll = mod.FSRS(parameters=prm).evaluate_raw(d, r, th, off)
        out[tag] = (prm, ll, secs * 1000)
    dp = max(abs(x - y) for x, y in zip(out["ref"][0], out["cand"][0]))
    same = out["ref"][0] == out["cand"][0]
    bad += not same
    print(f"user {u}: identical={same} max|dparam|={dp:.3e} "
          f"ll {out['ref'][1]:.9f} vs {out['cand'][1]:.9f}  "
          f"ms {out['ref'][2]:.2f} -> {out['cand'][2]:.2f}", flush=True)
print("ALL IDENTICAL" if bad == 0 else f"{bad} USER(S) DIFFER")
