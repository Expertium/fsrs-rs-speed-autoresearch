#!/usr/bin/env python3
"""
Visualize the FSRS-rs speed autoresearch iteration history.

Reads ``result/history.jsonl`` and draws TWO stacked views vs iteration, twice: linear y axes
(-> ``result/history_plot.png``) and logarithmic y axes (-> ``result/history_plot_log.png``,
the ``--out`` name with a ``_log`` suffix):

1. Cumulative speedup — the running product of the *accepted* iterations' median
   ``speed_ratio`` (the accept metric, constraint 12, compounded). This is the
   real "progress" curve, and it is drift-immune: every ``speed_ratio`` is a
   within-session *paired* ratio, so cross-session machine drift cancels.
   Rejected variants are drawn where they would have landed
   (current cumulative x their ``speed_ratio``). Only the TOP-N biggest wins
   (highest per-iteration ``speed_ratio``) are labelled, with the iteration number only
   (full summaries overlapped), so the panel stays readable (``--label-top``, default 5).
2. Median per-user time (ms) — intuitive, but MACHINE-SPECIFIC and measured per
   session, so it is NOT the accept/reject metric. Informational only.

Each panel: green dots + green step line = champions (best-so-far frontier; the
iter-0 baseline is "accepted" too); grey dots = rejected variants.

The YELLOW STAR, drawn past the last iteration on both panels, is the speed reached once the
optimizer's own hyperparameters were allowed to change. Those changes move the training
trajectory, so they are not arena iterations and never enter the history file; the star is a
separate annotation (``--no-star`` turns it off).

Expected per-row fields: ``iteration``, ``status`` ("accepted"/"rejected"),
``summary``, ``speed_ratio`` (median per-user speedup vs the then-current
champion; 1.0 for the iter-0 baseline), and ``time_after`` (the candidate's
median per-user time, ms).

    python plot_history.py                       # -> result/history_plot.png + history_plot_log.png
    python plot_history.py --no-summaries
    python plot_history.py --history alt.jsonl --out alt.png
    python plot_history.py --benchmark           # Phase-2 benchmark() history
                                                 #   result/history_benchmark.jsonl
                                                 #   -> result/history_benchmark_plot.png
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: render straight to a file, no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parent
HISTORY = REPO / "result" / "history.jsonl"
DEFAULT_OUT = REPO / "result" / "history_plot.png"
# Phase-2 (benchmark()) history file pair, selected by --benchmark.
HISTORY_BENCH = REPO / "result" / "history_benchmark.jsonl"
DEFAULT_OUT_BENCH = REPO / "result" / "history_benchmark_plot.png"

# The best-so-far frontier is the set of accepted records (the iter-0 baseline
# is "accepted" too). "champion" is not a status value.
CHAMPION = {"accepted"}
GREEN = "#2ca02c"
GREEN_DARK = "#176117"
GREY = "0.70"

# ---- The yellow star --------------------------------------------------------------
# Speed reached once the optimizer's own hyperparameters were retuned. Those changes move
# the training trajectory, so they are not arena iterations and never enter
# ``result/history.jsonl`` (its product must stay a like-for-like chain of accepted
# iterations). The star is a separate annotation carrying the direct paired 1000-user
# numbers quoted in the README's two-line result table.
STAR_LABEL = "hyperparameters retuned"
STAR_SPEEDUP: float | None = 1088.0   # median user, 1000 users, vs the original optimizer
STAR_TIME_MS: float | None = 2.86     # ... and its median per-user time
# Both are direct 1000-user paired runs of the shipped code: the cruder transcendentals
# (iter 61b) and the card-grouped arena (iter 61a) were deleted on 2026-12-13 and the anchor
# re-measured end to end at x0.932 (2.617 -> 2.861 ms). 1170 / 2.62 ms were measured with
# both still in place; 1145 / 2.67 ms carried only the transcendental half of the loss.
STAR_FILL = "#FFD400"
STAR_EDGE = "#7a6000"


def load(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"no history at {path}")
    rows = [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    rows = [r for r in rows if r.get("time_after") is not None]
    rows.sort(key=lambda r: r["iteration"])
    return rows


def cumulative(rows: list[dict]):
    """Walk in iteration order; cumulative = running product of *accepted*
    speed_ratios (rejects do not change the champion). Returns
    (champ_pts, reject_pts), each a list of (iteration, y, row)."""
    cum = 1.0
    champ_pts, reject_pts = [], []
    for r in rows:
        sr = r.get("speed_ratio")
        sr = 1.0 if sr is None else float(sr)
        if r.get("status") in CHAMPION:
            cum *= sr
            champ_pts.append((r["iteration"], cum, r))
        else:  # place a reject where it *would* have landed, vs the live champion
            reject_pts.append((r["iteration"], cum * sr, r))
    return champ_pts, reject_pts


def _frontier(ax, cx, cy, xmax):
    ax.step(cx + [xmax], cy + [cy[-1]], where="post", color=GREEN, lw=2.3, zorder=3)
    ax.scatter(
        cx,
        cy,
        s=62,
        color=GREEN,
        edgecolors="white",
        linewidths=0.8,
        zorder=4,
        label="champion",
    )


def _star(ax, x: float, y: float, text: str, label: str) -> Line2D:
    """One yellow star past the last iteration, with its value written to its right.

    The marker is too big for a legend entry, so the legend gets a small ``Line2D`` proxy
    instead (returned here); the scatter itself stays out of ``get_legend_handles_labels``.
    """
    ax.scatter(
        [x], [y], marker="*", s=460, c=STAR_FILL, edgecolors=STAR_EDGE,
        linewidths=1.1, zorder=6,
    )
    ax.annotate(
        text, (x, y), textcoords="offset points", xytext=(21, 0),
        ha="left", va="center", fontsize=14, fontweight="bold",
        color=STAR_EDGE, annotation_clip=False,
    )
    return Line2D(
        [], [], marker="*", linestyle="none", markersize=13,
        color=STAR_FILL, markeredgecolor=STAR_EDGE, label=label,
    )


def _legend(ax, *extra: Line2D) -> None:
    """Legend from the plotted artists, plus any star proxies, in the upper right."""
    handles, labels = ax.get_legend_handles_labels()
    for handle in extra:
        handles.append(handle)
        labels.append(handle.get_label())
    ax.legend(handles, labels, loc="upper right", framealpha=0.9)


def nice_tick_step(max_iter: int) -> int:
    """
    Aim for around 10 x-axis ticks, while keeping integer iteration ticks.

    Examples:
      max_iter <= 10  -> step 1
      max_iter 25     -> step 3
      max_iter 80     -> step 8
    """
    return max(1, math.ceil(max_iter / 10))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--history", type=Path, default=HISTORY)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--benchmark",
        action="store_true",
        help="plot the Phase-2 benchmark() history (result/history_benchmark.jsonl -> "
        "result/history_benchmark_plot.png) unless --history/--out are given explicitly",
    )
    ap.add_argument(
        "--no-summaries",
        action="store_true",
        help="hide the champion iteration labels on the speedup panel",
    )
    ap.add_argument(
        "--label-top",
        type=int,
        default=5,
        help="label only the N biggest wins (highest speed_ratio) on the speedup panel (default 5)",
    )
    ap.add_argument(
        "--no-star",
        action="store_true",
        help="hide the yellow star (the speed reached with retuned hyperparameters)",
    )
    ap.add_argument(
        "--rotation",
        type=float,
        default=0.0,
        help="summary label angle, degrees (default 40)",
    )
    args = ap.parse_args()
    # --benchmark selects the Phase-2 file pair, but only for whichever of --history/--out the
    # user left at its default (so an explicit override always wins).
    if args.benchmark:
        if args.history == HISTORY:
            args.history = HISTORY_BENCH
        if args.out == DEFAULT_OUT:
            args.out = DEFAULT_OUT_BENCH

    rows = load(args.history)
    champs = [r for r in rows if r.get("status") in CHAMPION]
    rejects = [r for r in rows if r.get("status") == "rejected"]
    if not champs:
        raise SystemExit("no champion records to plot")

    log_out = args.out.with_name(f"{args.out.stem}_log{args.out.suffix}")
    for log, out in ((False, args.out), (True, log_out)):
        draw(args, rows, champs, rejects, log, out)


def draw(args, rows, champs, rejects, log: bool, out: Path) -> None:
    """One two-panel figure; `log` puts both y axes on a log scale."""
    xs = [r["iteration"] for r in rows]
    xmin, xmax = min(xs), max(xs)
    xspan = max(1, xmax - xmin)

    # Enough padding for labels, without making small histories look absurdly wide.
    xpad_lo = max(0.6, 0.04 * xspan)
    xpad_hi = max(1.0, 0.10 * xspan)

    # The star takes the slot of the next iteration: it is where the optimizer lands once the
    # training trajectory is allowed to change too, so it reads as the continuation of the curve.
    show_star = STAR_SPEEDUP is not None and not args.benchmark and not args.no_star
    star_x = xmax + 1 if show_star else xmax

    fig, (ax_sp, ax_t) = plt.subplots(2, 1, figsize=(14, 11), sharex=True)

    # ---- Top panel: cumulative speedup (the accept metric, compounded) ----
    champ_pts, reject_pts = cumulative(rows)
    cx = [p[0] for p in champ_pts]
    cy = [p[1] for p in champ_pts]

    ax_sp.axhline(1.0, color="0.6", lw=1.0, ls="--", zorder=1)  # baseline

    if reject_pts:
        ax_sp.scatter(
            [p[0] for p in reject_pts],
            [p[1] for p in reject_pts],
            s=28,
            c=GREY,
            zorder=2,
            label="rejected",
        )

    _frontier(ax_sp, cx, cy, xmax)

    star_handle = None
    if show_star:
        star_handle = _star(
            ax_sp, star_x, STAR_SPEEDUP,
            f"\u00d7{STAR_SPEEDUP:,.0f}",
            f"{STAR_LABEL} (\u00d7{STAR_SPEEDUP:,.0f})",
        )

    if not args.no_summaries:
        # Only label the TOP-N biggest wins (highest per-iteration speed_ratio among the accepted
        # champions). Annotating every champion cluttered the panel as the campaign grew; the
        # baseline (iter 0, no change) and rejects are never labelled. Each label is prefixed with
        # its iteration number only (full summaries overlapped; the history .md has them).
        labellable = [(it, y, r) for it, y, r in champ_pts if r["iteration"] != 0]
        biggest = sorted(labellable, key=lambda p: float(p[2].get("speed_ratio") or 1.0), reverse=True)
        top_iters = {p[0] for p in biggest[: max(0, args.label_top)]}
        for it, y, r in champ_pts:
            if r["iteration"] == 0 or it not in top_iters:
                continue
            ax_sp.annotate(
                f"#{it}",
                (it, y),
                textcoords="offset points",
                xytext=(0, 6),
                rotation=args.rotation,
                rotation_mode="anchor",
                ha="center",
                va="bottom",
                fontsize=12,
                color=GREEN_DARK,
                annotation_clip=False,
                clip_on=False,
            )
        ax_sp.text(
            0.01,
            0.97,
            f"#N marks the {len(top_iters)} iterations with the biggest relative gains",
            transform=ax_sp.transAxes,
            ha="left",
            va="top",
            fontsize=12,
            color=GREEN_DARK,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.8", alpha=0.9),
        )

    ax_sp.set_ylabel("Cumulative speedup vs baseline (×)\nhigher=better", fontsize=14)
    _phase = "benchmark() " if args.benchmark else ""
    ax_sp.set_title(
        f"FSRS-rs speed autoresearch — {_phase}{len(champs) - 1} accepted speedups, "
        f"{len(rejects)} rejected (cumulative ×{cy[-1]:.1f})",
        fontsize=17,
    )
    ax_sp.grid(True, alpha=0.25)
    _legend(ax_sp, *([star_handle] if star_handle is not None else []))

    all_y = cy + [1.0] + [p[1] for p in reject_pts]
    ylo, yhi = min(cy + [1.0]), max(cy + [1.0])
    if show_star:
        yhi = max(yhi, STAR_SPEEDUP)
    # Room above the highest point so its label stays clear of the upper-right legend.
    pad_top = 0.5 if show_star else (0.35 if not args.no_summaries else 0.25)
    if log:
        ax_sp.set_yscale("log")
        lo, hi = math.log10(min(all_y)), math.log10(yhi)
        lr = (hi - lo) or 1.0
        ax_sp.set_ylim(10 ** (lo - 0.05 * lr), 10 ** (hi + pad_top * lr))
    else:
        yr = (yhi - ylo) or 1.0
        ax_sp.set_ylim(ylo - 0.05 * yr - 0.01, yhi + pad_top * yr + 0.01)

    # ---- Bottom panel: median time (machine-specific; NOT the accept metric) ----
    ty = [r["time_after"] for r in rows]
    tmin, tmax = min(ty), max(ty)
    if show_star and STAR_TIME_MS is not None:
        tmin = min(tmin, STAR_TIME_MS)
    tr = (tmax - tmin) or 1.0

    if rejects:
        ax_t.scatter(
            [r["iteration"] for r in rejects],
            [r["time_after"] for r in rejects],
            s=28,
            c=GREY,
            zorder=2,
            label="rejected",
        )

    _frontier(ax_t, [r["iteration"] for r in champs], [r["time_after"] for r in champs], xmax)

    time_handle = None
    if show_star and STAR_TIME_MS is not None:
        time_handle = _star(
            ax_t, star_x, STAR_TIME_MS,
            f"{STAR_TIME_MS:.2f} ms",
            f"{STAR_LABEL} ({STAR_TIME_MS:.2f} ms)",
        )

    ax_t.set_ylabel("Median per-user time (ms)\nlower=better", fontsize=14)
    ax_t.set_xlabel("Iteration", fontsize=14)
    ax_t.set_title(
        "Median per-user time — machine-specific & per-session; "
        "NOT the accept/reject metric (see README)",
        fontsize=11,
        color="0.40",
    )
    ax_t.grid(True, alpha=0.25)
    _legend(ax_t, *([time_handle] if time_handle is not None else []))
    if log:
        ax_t.set_yscale("log")
        lo, hi = math.log10(tmin), math.log10(tmax)
        lr = (hi - lo) or 1.0
        ax_t.set_ylim(10 ** (lo - 0.08 * lr), 10 ** (hi + 0.10 * lr))
    else:
        ax_t.set_ylim(-0.12 * tmax if show_star else 0, tmax + 0.10 * tr)

    max_iter = max(xs)
    x_step = nice_tick_step(max_iter)
    ax_t.xaxis.set_major_locator(ticker.MultipleLocator(x_step))
    ax_t.xaxis.set_major_formatter(ticker.FormatStrFormatter("%d"))
    x_right = star_x + max(4.5, 0.09 * xspan) if show_star else xmax + xpad_hi
    ax_t.set_xlim(xmin - xpad_lo, x_right)

    fig.tight_layout(rect=(0.03, 0.03, 0.98, 0.95))
    fig.savefig(out, dpi=130, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)

    star_note = f", star ×{STAR_SPEEDUP:,.0f}" if show_star else ""
    print(
        f"wrote {out}  ({len(champs)} champions, {len(rejects)} rejected, "
        f"latest iter {xmax}, cumulative ×{cy[-1]:.1f}{star_note})"
    )


if __name__ == "__main__":
    main()