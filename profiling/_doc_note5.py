"""Append the round-5 section to the project note C:\\Users\\Andrew\\notes\\fsrs-speed-round4.md."""
import io

P = r"C:\Users\Andrew\notes\fsrs-speed-round4.md"
text = io.open(P, "r", encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in text else "\n"

SECTION = """
## Round 5 (2026-12-09): the per-user setup, not the optimizer (branch `opt-pipeline`)

Round 4's leftover time was no longer the optimizer. For the median user the 400 optimizer steps are
about half the wall clock; the rest was one-time per-user setup: transposing every card's reviews
into the kernel's `seq x bsz` tiles ("the layout", 0.6-1.3 ms of one thread's time on a mid-size
collection), the plan (0.2-0.4 ms) and the helper thread's spawn (~0.1 ms). Two **bit-for-bit**
changes (`param_hash_diffs` 0, mean LogLoss identical to the last digit, 0.317581348771113):

1. `first_order.truncate(iterations)` - only lay out the batches the 400-step budget can reach. Every
   user above ~77k predictions was building the whole tail for nothing. Biggest 1000-user collection
   (1 351 847 predictions): 63.2 -> 9.8 ms solo. Paired: median x1.003, **mean x1.12**.
2. The main thread builds the batch it is waiting for (`claimed: Vec<AtomicU8>`, one state per
   batch) instead of spinning on the helper, which is ~1.4x slower per batch (~4.4 us) than the main
   thread is per step (~3.2 us). Paired, on top of 1: median x1.013, mean x1.085.

Cumulative vs round 4: median 2.649 -> 2.620 ms (x1.013), mean x1.085 => **x2.31 median / x3.69 mean
over the round-3 champion**, same mean LogLoss. Records `result/optpipe6-paired-1000u.json` (1 alone)
and `result/optpipe7-paired-1000u.json` (both).

### Measurements that matter

- The two threads are SMT siblings of ONE core (round 3: 1 thread 6.01 vs 2 threads 5.36 ms), so the
  second thread adds ~12%: work moved between threads gains ~nothing, work REMOVED gains ~1:1.
- Doubling the layout work with identical data (`FSRS_LREP=2/3`, a diagnostic knob: re-run each
  layout k times, keep the last) adds ~its full cost to the total => only ~half the layout hides
  under the training. Re-applied by `profiling/patch_layout_parts.py`.
- Splitting the layout half/half across the threads is **7-9% slower** on mid-size users (the main
  thread's half is pure added serial time). Tried and reverted: `profiling/patch_split_layout.py` +
  `patch_unsplit.py` record it.
- Skipping the layout's writes (`FSRS_LSKIP1/2`) is NOT a valid ablation: zero ratings/deltas change
  the kernel's own work.
- The plan build is ~19 ns per card; the layout ~16.7 ns per slot (comparable to the kernel's own
  24 ns per thread-slot), so the layout is not pathologically slow - it is one extra pass.
- New harnesses: `profiling/ab_time.py` (alternating in-process A/B on chosen users - this is what
  made the ablations readable through the ~10% run-to-run noise) and `profiling/check_bitexact.py`
  (parameter-exact comparison against a reference `.pyd`, the cheapest gate before a paired run).
- Solo single-user timings have ~10% run-to-run noise here; only the paired 1000-user run decides.

### Dead ends (do not redo)

- "A batch must hold a multiple of 8 cards" (advisor idea #1): a card of length L needs L rows but
  scores L-1 predictions, so utilisation cannot exceed (L-1)/L. Measured 0.578 / 0.672 / 0.724 for
  users 322 / 743 / 597, median ceiling ~0.75 => x1.12 at best for the median. It would also
  multiply a long-card collection's data per step by 8, i.e. 8x fewer updates at a fixed budget.
- Size-dependent step budget: re-refuted offline (flat 400 wins on both axes).
- Lahy diagnostic weights (table-driven recency weight instead of the f64 pow): 2% of the layout, not
  the 30% the pow's cycle count suggested.

### What is left

For the median-time user (~50k predictions, 2.6 ms): ~1.3 ms of SIMD kernel at ~24 ns per
thread-slot (round 3 says this kernel is at its SSE2 limit), ~0.6 ms of exposed layout, ~0.3 ms plan,
~0.1 ms spawn. The honest remaining levers are (a) the layout's instruction count (a 2x-faster layout
is worth ~25% on the median), (b) dropping the per-card row 0 (the kernel's structural (L-1)/L
waste) which needs the init formulas' vector-Jacobian product in the kernel, or (c) an optimizer that
reaches the same mean LogLoss in fewer than 400 steps - the gate has only ~1.7e-4 of room, and the
measured frontier says ~78k processed predictions is what 0.3176 costs.
"""

text = text.rstrip(nl) + nl + SECTION.replace("\n", nl)
io.open(P, "w", encoding="utf-8", newline="").write(text)
print("ok note")
