"""Sweep optimizer configs on the 1000-user raw cache (accuracy only, no timing).

Accuracy is deterministic, so one pass per config is exact; the speed numbers still come from
profiling/measure_paired.py. Each user is loaded once per worker and then trained once per config,
so a 10-config sweep costs about one load per user.

    python profiling/ll_sweep.py --grid profiling/opt_grids/ll1000_a.json --procs 8

Grid format: [{"name": ..., "env": {...}}, ...]. A "baseline" row with no env is prepended if
absent: it is the shipped build's own result, the reference every dLL is quoted against.
Reference for the 9-epoch champion on this set: 0.31770456.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# The repo's fsrs_rs_python package must win over an older site-packages copy (maturin develop
# leaves one behind), and a spawned worker inherits this sys.path.
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SPLIT = REPO / "profiling" / "devbench" / "raw1000_split"
KNOBS = (
    "FSRS_N_EPOCHS",
    "FSRS_BATCH_SIZE",
    "FSRS_LR",
    "FSRS_BETA1",
    "FSRS_BETA2",
    "FSRS_L2",
    "FSRS_SCHED",
    "FSRS_NESTEROV",
    "FSRS_EMA",
    "FSRS_GRPLR",
    "FSRS_PSCALE",
    "FSRS_L2RAMP",
    "FSRS_GNORM",
    "FSRS_MICRO",
)


def _run_user(task):
    user, configs = task
    import fsrs_rs_python as mod

    d, r, th, off = pickle.load(open(SPLIT / f"u{user}.pkl", "rb"))
    backend = mod.FSRS(parameters=[])
    knobs = set(KNOBS) | {k for c in configs for k in c.get("env", {})}
    out = {}
    for entry in configs:
        name, env = entry["name"], entry.get("env", {})
        saved = {k: os.environ.get(k) for k in knobs}
        for k in knobs:
            os.environ.pop(k, None)
        os.environ.update({k: str(v) for k, v in env.items()})
        try:
            prm, secs = backend.compute_parameters_raw(d, r, th, off)
            ll = mod.FSRS(parameters=prm).evaluate_raw(d, r, th, off)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        out[name] = {"ll": float(ll), "ms": float(secs) * 1000.0}
    return user, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--users", type=int, default=1000)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    configs = json.loads(Path(args.grid).read_text(encoding="utf-8"))
    if not any(c["name"] == "baseline" for c in configs):
        configs.insert(0, {"name": "baseline", "env": {}})

    sizes = pickle.load(open(SPLIT / "index.pkl", "rb"))
    users = sorted(sizes)[: args.users]
    started = time.time()
    results = {}
    with ProcessPoolExecutor(max_workers=args.procs) as pool:
        for done, (user, per_cfg) in enumerate(
            pool.map(_run_user, [(u, configs) for u in users]), start=1
        ):
            results[user] = per_cfg
            if done % 100 == 0:
                print(f"  {done}/{len(users)} users", flush=True)
    wall = time.time() - started

    base = st.mean(results[u]["baseline"]["ll"] for u in users)
    base_ms = st.median(results[u]["baseline"]["ms"] for u in users)
    rows = []
    for c in configs:
        vals = [results[u][c["name"]]["ll"] for u in users]
        ms = st.median(results[u][c["name"]]["ms"] for u in users)
        rows.append(
            {
                "name": c["name"],
                "env": c.get("env", {}),
                "mean_ll": st.mean(vals),
                "d_ll": st.mean(vals) - base,
                "median_ms": ms,
                "ratio": base_ms / ms,
            }
        )

    print()
    print(f"{'config':<26} {'mean LL':>10} {'dLL':>10} {'median ms':>10} {'x':>6}")
    print("-" * 66)
    for r in sorted(rows, key=lambda r: r["mean_ll"]):
        print(
            f"{r['name']:<26} {r['mean_ll']:>10.6f} {r['d_ll']:>+10.6f} "
            f"{r['median_ms']:>10.2f} {r['ratio']:>6.2f}"
        )
    print(f"\n{len(users)} users, {len(configs)} configs, {wall:.0f} s wall")

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({"users": len(users), "rows": rows, "per_user": {str(k): v for k, v in results.items()}}),
            encoding="utf-8",
        )
        print("wrote", args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
