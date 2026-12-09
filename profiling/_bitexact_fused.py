"""Bit-exact check (parameters) of cand_trunc vs cand_optpipe5 on big users, where the layout
truncation actually cuts work."""
import importlib.util
import pickle
import sys

SPLIT = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\profiling\devbench\raw1000_split"


def load(p):
    s = importlib.util.spec_from_file_location("fsrs_rs_python", p)
    m = importlib.util.module_from_spec(s)
    sys.modules["fsrs_rs_python"] = m
    s.loader.exec_module(m)
    cls = m.FSRS
    del sys.modules["fsrs_rs_python"]
    return cls(parameters=[])


A = load(r"profiling\measure\cand_round5.pyd")
B = load(r"profiling\measure\cand_fused.pyd")
for u in (532, 597, 819, 425, 580, 22, 333):
    d, r, th, off = pickle.load(open(f"{SPLIT}\\u{u}.pkl", "rb"))
    pa, _ = A.compute_parameters_raw(d, r, th, off)
    pb, _ = B.compute_parameters_raw(d, r, th, off)
    print(u, "identical" if pa == pb else "DIFFER", max(abs(x - y) for x, y in zip(pa, pb)), flush=True)
