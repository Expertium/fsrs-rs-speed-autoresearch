"""Add the Round 5 section to DETAILS.md (before ## Portability)."""
import io

P = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\DETAILS.md"
text = io.open(P, "r", encoding="utf-8", newline="").read()

SECTION = """## Round 5 (2026-12-09): build each batch only when the steps reach it, on whichever thread

Round 4 moved the optimizer; by the end of it the optimizer was no longer where the time was. For the
median user the 400 optimizer steps of SIMD kernel are about half the wall clock, and the other half
was one-time per-user setup that the round-4 step budget had made relatively more expensive: the
batch layout (every card's review sequence transposed into the kernel's `seq x bsz` tiles) is
0.6-1.3 ms of one thread's time on a mid-size collection, the plan is 0.2-0.4 ms, and the helper
thread's spawn is ~0.1 ms. Two **bit-for-bit** changes (`param_hash_diffs` 0, mean LogLoss identical
to the last digit):

| change | why | paired 1000-user effect |
|---|---|---|
| truncate the layout to the batches the step budget reaches (`first_order.truncate(iterations)`) | a collection with more batches than optimizer steps was laying out the whole tail for nothing: at 400 steps, every user above ~77k predictions | median x1.003, **mean x1.12**; the biggest collection (1 351 847 predictions) goes 63.2 -> 9.8 ms solo |
| the main thread builds the batch it is waiting for instead of spinning (`claimed`, an `AtomicU8` per batch) | the helper is ~1.4x slower per batch (~4.4 us) than the main thread is per step (~3.2 us), so in the first pass the main thread idles behind it | median x1.013, mean x1.085 (on top of the row above) |

**Cumulative vs round 4: x1.013 median, x1.085 mean; median 2.649 -> 2.620 ms per user, mean LogLoss
0.317581348771113 in both.** Records: `result/optpipe6-paired-1000u.json` (truncation alone) and
`result/optpipe7-paired-1000u.json` (both).

Where the time actually is, measured on the way (`FSRS_PROFILE` plus the layout timers that
`profiling/patch_layout_probe.py` and `profiling/patch_layout_parts.py` re-apply): user 597 (74 879
predictions, 297 batches, 78 768 slots) spends 0.37 ms in the plan, ~1.3 ms in the layout (16.7 ns
per slot, i.e. about the kernel's own per-thread cost per slot, 24 ns) and ~1.3 ms in 400 kernel
steps. User 322 (1 191 predictions) is 1.35 ms total with almost no layout: its 400 steps reuse five
L1-resident batches.

**What the layout costs, and what does not work:**

- Doubling or tripling the layout work with *identical* data (`FSRS_LREP=2/3`, one of the diagnostic
  knobs) adds roughly its full cost to the total, so only about half the layout is hidden behind the
  training: the main thread cannot run ahead of the helper, which builds batches in the order the
  main thread consumes them.
- Splitting the layout half/half across the two threads (main thread builds the first half before it
  trains) is **7-9% slower** on mid-size users: that half is pure added serial time. Reverted.
- Skipping the layout's writes (`FSRS_LSKIP1/2`) is not a valid control: zero ratings and zero
  deltas change the kernel's own work, so the ablation measures the data, not the layout.
- Nothing here changes the arithmetic, so `cargo test --release` (9 tests) and
  `profiling/check_bitexact.py` against the previous build agree exactly, on big users too.

**Packing the lanes further is a dead end for the median user.** A card of length L needs L rows but
scores L-1 predictions, so lane utilisation cannot exceed (L-1)/L; the measured figures are 0.578 /
0.672 / 0.724 for users 322 / 743 / 597, and the median-size user's ceiling is ~0.75, i.e. x1.12 at
best. Forcing "a batch must hold a multiple of 8 cards" would also multiply a long-card collection's
data per step by 8, which under a fixed step budget means 8x fewer updates rather than a saving: the
padding lanes are what buys many small steps for those users. For the same reason the size-dependent
step budget was refuted again offline (see round 4).

**Harnesses added:** `profiling/ab_time.py` (alternating in-process A/B on chosen users, which is
where the LREP and skip ablations were measured) and `profiling/check_bitexact.py` (parameter-exact
comparison of a candidate `.pyd` against a reference one, the cheapest correctness gate before a
paired run).

"""

anchor = "## Portability"
assert text.count(anchor) == 1
text = text.replace(anchor, SECTION.replace("\n", "\r\n") + anchor)
io.open(P, "w", encoding="utf-8", newline="").write(text)
print("ok DETAILS.md round 5")
