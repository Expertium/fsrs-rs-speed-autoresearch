"""Sweep optimizer / hyperparameter configs on the 50-user accuracy set.

Accuracy is deterministic (seeded), so a config's mean LogLoss is exact; the timing
column is only for ranking (the official speed number still comes from
profiling/measure_paired.py).

Every knob here is an existing runtime override in fsrs-rs/src/training.rs, so a
sweep needs no rebuild:

    FSRS_N_EPOCHS, FSRS_BATCH_SIZE, FSRS_LR, FSRS_BETA1, FSRS_BETA2, FSRS_L2

Usage:
    python profiling/opt_sweep.py --grid profiling/opt_grids/epochs.json --procs 8

The grid file is a JSON list of {"name": ..., "env": {...}}. A config named
"baseline" with no env is always prepended if absent, so every table has the
reference row.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = str(Path(__file__).resolve().parent.parent)
if not sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

CONFIG_ARGS = ["--algo", "FSRS-rs", "--short", "--secs", "--recency", "--max-user-id", "50"]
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
)


def _build_config():
    from config import Config, create_parser

    parser = create_parser()
    args, _ = parser.parse_known_args(CONFIG_ARGS)
    config = Config(args)
    config.partitions = "none"
    return config


def _run_user(task):
    """One user, every config. Returns {name: {"ll": float, "ms": float}}."""
    user_id, configs, reps = task
    from compute_parameters import convert_to_items
    from data_loader import UserDataLoader
    from fsrs_rs_python import FSRS

    config = _build_config()
    items, card_ids = convert_to_items(UserDataLoader(config).load_user_data(user_id))

    # Every knob the grid touches, plus the documented ones: a knob missing from this set leaks
    # into the next config and into the next user on a reused worker process.
    knobs = set(KNOBS) | {k for entry in configs for k in entry.get("env", {})}
    out = {}
    for entry in configs:
        name, env = entry["name"], entry.get("env", {})
        saved = {k: os.environ.get(k) for k in knobs}
        for k in knobs:
            os.environ.pop(k, None)
        os.environ.update({k: str(v) for k, v in env.items()})
        try:
            best = None
            for _ in range(reps):
                params, secs = FSRS(parameters=[]).compute_parameters(items, card_ids)
                best = secs if best is None else min(best, secs)
            ll = FSRS(parameters=params).evaluate(items)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        out[name] = {"ll": float(ll), "ms": float(best) * 1000.0, "params": params}
    return user_id, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True, help="JSON list of {name, env}")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--users", type=int, default=50)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--reps", type=int, default=1, help="time each config N times, keep the min")
    args = ap.parse_args()

    configs = json.loads(Path(args.grid).read_text(encoding="utf-8"))
    if not any(c["name"] == "baseline" for c in configs):
        configs.insert(0, {"name": "baseline", "env": {}})

    users = list(range(1, args.users + 1))
    started = time.time()
    results = {}
    with ProcessPoolExecutor(max_workers=args.procs) as pool:
        for done, (user_id, per_config) in enumerate(
            pool.map(_run_user, [(u, configs, args.reps) for u in users]), start=1
        ):
            results[user_id] = per_config
            print(f"  user {user_id} done ({done}/{len(users)})", flush=True)
    wall = time.time() - started

    names = [c["name"] for c in configs]
    base = results[users[0]]["baseline"]
    rows = []
    for name in names:
        lls = [results[u][name]["ll"] for u in users]
        mss = [results[u][name]["ms"] for u in users]
        ratios = [results[u]["baseline"]["ms"] / results[u][name]["ms"] for u in users]
        rows.append(
            {
                "name": name,
                "env": next(c.get("env", {}) for c in configs if c["name"] == name),
                "mean_ll": statistics.mean(lls),
                "d_ll": statistics.mean(lls) - statistics.mean(
                    [results[u]["baseline"]["ll"] for u in users]
                ),
                "median_ms": statistics.median(mss),
                "median_ratio": statistics.median(ratios),
            }
        )

    print()
    print(f"{'config':<22} {'mean LL':>10} {'dLL':>10} {'median ms':>11} {'x speed':>9}")
    print("-" * 66)
    for r in sorted(rows, key=lambda r: r["mean_ll"]):
        print(
            f"{r['name']:<22} {r['mean_ll']:>10.6f} {r['d_ll']:>+10.6f} "
            f"{r['median_ms']:>11.2f} {r['median_ratio']:>9.3f}"
        )
    print(f"\n{len(users)} users, {len(names)} configs, {wall:.1f} s wall")

    if args.json_out:
        payload = {"users": users, "rows": rows, "per_user": {str(k): v for k, v in results.items()}}
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("wrote", args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
