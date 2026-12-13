# Technical details

Background for the [README](README.md): how the numbers are measured, why the progress plot is slightly optimistic, and where the speedup came from. The authoritative spec for the campaign is [`CLAUDE.md`](CLAUDE.md).

## Measurement

### Paired A/B timing (official from iter 34)

`profiling/measure_paired.py <champion.pyd> <candidate.pyd> [out.json]` runs the champion and the candidate **on the same user at the same time**, on neighbouring CPU blocks, so background load that changes over time (other programs, thermal drift) hits both binaries equally and cancels in the ratio. Each user runs 3 times on both binaries; the per-user time is the min of the 3 (timing noise is one-sided — interference only slows a run). Between reps the binaries swap CPU blocks and start order (a fixed start order leaned ~0.3% toward the first). The next user starts only when both binaries finish, so the faster binary never leaves the slower one a quieter machine.

- **Validation:** with a ~7-core job loading the machine, A/A runs (champion vs itself, ×10) landed within 0.9952–1.0075 (worst 0.75%); the old back-to-back protocol showed ~±5% under the same load.
- **Load:** 1 pair slot by default = 2 worker processes × 2 logical CPUs = 4 threads (`FSRS_PAIRED_SLOTS=5` restores the original 10-worker load). A split per-user cache (`profiling/devbench/split_raw.py`) keeps the 1000-user run at ~1.5 GB instead of ~6 GB per worker.
- **Timed region:** the Rust `compute_parameters()` call only, fed through the bit-for-bit `compute_parameters_raw` twin from cached arrays. Each user's LogLoss under the frozen `evaluate()` is computed afterwards, untimed.

**One user alone:** every accepted speedup must also be a gain for one user optimized alone (`profiling/devbench/bench_min.py`, one process on one core, min of K reps). Wins that only appear when several users run in parallel — less contention, shared caches, cross-user amortization — do not count.

### Low-noise setup (Windows)

Workers run at HIGH priority, off logical CPUs 0–3 (where the OS and background apps tend to land), each pinned to its own pair of cores. The CPU clock is pinned by capping the max and min processor state at 99%, which disables turbo and holds the clock flat:

```bat
powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMAX 99
powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMIN 99
powercfg /setactive SCHEME_CURRENT
```

Measured effect (3×10 identical-build runs): pinning lowered the median compute level ~2.6% and "largest users first" cut wall-clock ~10%, but neither changed run-to-run noise (~1% CV). To reduce noise further you could close other programs or lock fan speed and voltage in the BIOS; I didn't, because I still use the PC for other things.

### Accuracy band

The 50-user mean LogLoss must stay in **[0.3078, 0.3113]** — the original 0.3098 with −0.0020/+0.0015. The band is anchored to the original baseline (not to the current champion), so it bounds the *cumulative* cost of all precision trades together. The lower end was widened by 0.0005 on 2026-09-29: the champion sat 1.8e-5 above the old edge (0.3083), so even a small accuracy *gain* would have failed the check. Any inexact change that moves the mean LogLoss by ≥1e-4 also gets an **equal-wall-clock** check: the faster side gets the extra epochs its speedup buys, and the trade counts as good only if it is at least as accurate at equal time.

## Why the cumulative number is slightly optimistic (winner's curse)

The top panel of the progress plot is a **product of measured ratios**, and that product is biased a little high. Two effects compound:

1. **Selection bias.** A candidate is kept only if its *measured* median speedup clears 1.05. Each measurement carries some noise, so the bar preferentially admits iterations whose noise landed favourably: a change whose true speedup is 1.045 but measured 1.055 is recorded at 1.055, while the unlucky mirror case is rejected and never counted.
2. **Multiplicative compounding.** The line multiplies dozens of noisy ratios, so the small upward biases multiply too.

The fix is to **re-anchor**: measure the current champion directly against an old baseline in one paired session. That single ratio has no accept/reject filter, so it is unbiased. At iter 18 the product read ×65.5 against a direct ×62.0 (~5% high). In round 2 the product from iter 27 to iter 58 is ×3.70 against a direct paired ×3.38 on 50 users. (Early in round 2 the 10-worker load understated some wins, so the gap is not purely winner's curse.) In round 3 the product from iter 58 to iter 61 is ×1.062 (iter 60 alone, because iter 61 is struck) against a direct paired ×1.10 on 50 users; with both halves of iter 61 deleted and the segment re-measured end to end on 1000 users, it is ×1.055 (the recorded ×1.109 times the measured ×0.951). The final word is the 1000-user validation.

### How the plotted product and the two headline numbers fit together

They are not three estimates of one quantity.

- **×404** is the progress plot: the product of the accepted iterations' 50-user median ratios, all on one model version (the pre-port prototype). It leans high, as described above, and it counts only the wins that are still in the code (iters 23 and 61 are struck).
- **×481, the code-only number**: the end-to-end claim with the training trajectory frozen — four 1000-user paired runs chained with the model port, three of them direct and the round-3 segment a two-step estimate after the deletion (below). The README states it as "about ×480".
- **×1088, the retuned number**: the same chain with the optimizer's hyperparameters allowed to change, i.e. with rounds 4 and 5 replacing the trajectory-preserving finish, times the deletion measured at that recipe. The README states it as "about ×1090".

Every round's direct number is *below* that round's product, as expected: round 3's 0.993 is the deletion coming out - the direct segment is measured on the shipped code, which no longer has iter 61, while the logged 1.062 is what iter 60 alone was worth before iter 61 existed. The port factor is what lifts the total above the product.

| round | product of accepted ratios (50 users) | direct 1000-user | ratio |
| --- | --- | --- | --- |
| 1 (iters 0–27) | ×102.9 | ×98.2 | 0.95 |
| 2 (iters 28–58) | ×3.70 | ×3.39 | 0.92 |
| 3 (iters 59–61) | ×1.062 | ×1.055 (two-step estimate) | 0.99 |
| finished-model port | not in the log | ×1.37 | — |

```
404.34 × (98.2/102.9) × (3.39/3.70) × (1.055/1.062) × 1.37
= 404.34 × 0.954 × 0.916 × 0.993 × 1.37
= 481
```

The three factors multiply to ×0.868; the port factor ×1.37 is larger, so the composed total lands at about ×481 for the shipped code (round 5 is inside it, not missing - see the note under the chain above). Round 1 shrinks the most (0.954), because the 50-user product runs high against the 1000-user measurement. Round 3's 0.993 is the deletion: the direct chain is the shipped code, which no longer has iter 61, while the product's 1.062 is iter 60 alone as it measured before iter 61 existed. The port has no entry in `result/history.jsonl`, because it changed the model version rather than the optimizer, so the plot cannot show it.

The two headline numbers in the README are the same chain with and without the retune:

```
98.2 (round 1) × 1.37 (port) × 3.39 (round 2) × 1.055 (round 3, shipped code) = 481.0  -> README "about ×480"
505.8 (= the same chain with the recorded 1.109) × 1.013 (round 5)            = 512   (the pre-deletion chain)
505.8 × 2.31 (rounds 4 + 5 together; 2.28 × 1.013)                            = 1168
1168 × 0.932 (the deletion at the retuned recipe)                             = 1088  -> README "about ×1090"
```

Round 5 appears once in each row, by two different routes. The retuned row multiplies its ×1.013 explicitly. The code-only row does not need to: its ×1.055 comes from a run whose post-deletion side is the shipped code (see [What was deleted, and what it cost](#what-was-deleted-and-what-it-cost)), so the round-5 setup trims are already inside it, at the frozen recipe. The ×512 line is the code-only row as it stood before iters 61a and 61b were deleted; it is kept for reference and is not a current figure.

Both are the paired median over the same 1000 users. Round 5 is bit-for-bit, so it belongs to both rows; the only difference between them is the optimizer's hyperparameters (round 4). ×1.055 is a two-step estimate, not one paired run: iter 58 against iter 61's champion (×1.109), then that champion against the shipped code (×0.951). A single run of iter 58 against today's build is not possible, because iter 58's build is no longer on this machine. Accuracy: mean LogLoss **0.3175** for the code-only row (the frozen recipe) and **0.3173** for the retuned one, against 0.3175 for the original optimizer. Those two numbers come from the new paired runs' own `evaluate()`, i.e. they are measured on the shipped code rather than inherited: deleting iter 61's cruder transcendentals gave back the 2.5e-4 they had been costing, so the frozen recipe is exactly as accurate as it started.

The progress plot carries the retune as a **yellow star** past the last iteration rather than as a point on the curve, because it is not an arena iteration and must not enter the compounded product in `result/history.jsonl`. The star is drawn at ×1088 (top panel, direct 1000-user figure) and at 2.86 ms median per-user time (bottom panel, measured on the shipped build), and it is set by `STAR_SPEEDUP` / `STAR_TIME_MS` at the top of `plot_history.py`. It sits *above* the curve's last point on the time panel because the deletion made the shipped build slower than the 2026-12-05 champion.

## Round 1 in detail

### 1000-user validation (end of round 1)

| build | median ms/user | median reviews/s | median speedup vs iter-0 |
| --- | --- | --- | --- |
| iter-0 baseline (x86) | 3659 | 7.4k | 1× |
| round-1 champion (x86, default build) | 36.0 | 726k | ×98.2 |

The champion's mean LogLoss was +0.0014 vs iter-0 on this set, about one band-width. Per-user records: `result/iter0-1000u-baseline.jsonl` and `result/avx2-1000u.jsonl`; `result/champ-1000u.jsonl` is the champion **with iter 23's cruder transcendentals in place** (median 34.0 ms, 763k reviews/s, ×103.8); that trade was reverted in June 2026 and its code was deleted in December 2026. The ×98.2 row is the same record with the trade taken back out: 34.0 → 36.0 ms and 763k → 726k reviews/s, the same ×1.057 the revert cost (103.8/98.2).

### The cruder transcendentals, tried and reverted twice

One accepted change (iter 23, a cruder polynomial for `exp`/`ln` in the windowed kernel) was **undone** in June 2026: it cost ~0.0004 LogLoss for what re-measured as only ~5–6% speed, because a later change had already removed most of the work it targeted. So the round-1 champion is ×98.2 at mean LogLoss 0.3110 (50 users) rather than the ×103.8 / 0.3112 that the campaign had measured on 1000 users with that change in place. The same trade came back as iter 61b in round 3 and was reverted again; the const-generic `FAST` switch and both cruder polynomial pairs are now **deleted**, and both iterations are struck from the log, so the plot's round-1 product reads ×102.9 rather than ×112.7. [The cruder transcendentals, removed for good](#what-was-deleted-and-what-it-cost) has the measurement.

### Buying accuracy back with more epochs

The round-1 champion ran 8 epochs. Its ~0.0012 LogLoss cost vs the original is fully recoverable with more epochs, and the optimizer is still much faster:

| epochs | mean LogLoss (50u) | speedup vs iter-0 |
| --- | --- | --- |
| **8** (shipped then) | 0.3110 | ~×98 |
| 20 | 0.3098 (= original) | ~×43 |

(Diagnostic via `profiling/epoch_sweep.py`; the shipped default was not changed.)

### Finished-model port and dropped per-epoch validation

The optimizer was then ported to the finished FSRS-7 model, and its per-epoch validation pass (for best-epoch selection) was replaced by a fixed 9-epoch schedule. On 1000 users that was a **net ×1.37** (median 34.0 → 24.0 ms/user) and slightly *more* accurate (mean LogLoss 0.31766 → 0.31744). The 34.0 side is the **finished model still at 8 epochs with its validation pass**, not the round-1 champion: that build's 1000-user record also reads 34.0 ms, by coincidence (its 50-user LogLoss is 0.3110, while this run's 1000-user LogLoss is 0.3177). The paired run is logged in `profiling/noval1k_run.log`. The validation pass alone cost ×1.53 at fixed epochs, with bit-for-bit identical weights. The ×1.37 itself is measured within one model; the ×98.2 it composes with was measured on the pre-release model, so the product spans two versions rather than measuring one chain. It is not an arena iteration and has no entry in `result/history.jsonl`, so the progress plot cannot show it: the ×404 product is the campaign log, and the ×481 headline is the chain that includes this port.

### How much of round 1 was "free" vs a precision trade?

Splitting the 20 accepted round-1 iterations by whether they were bit-for-bit and multiplying each group's ratios:

| kind of change | cumulative factor | share of the log speedup |
| --- | --- | --- |
| bit-for-bit (exactly accuracy-preserving) | ×3.25 | ~25% |
| precision / reassociation trades | ×31.6 | ~75% |
| total (product of all accepted) | ×102.9 | 100% |

Shares are of the **log** speedup, the only split that adds up (speedups compound multiplicatively). The three giants were all reassociations: the analytic gradient replacing autodiff (×2.17), SIMD across 8 cards (×2.50) and the O(N) expanding window (×3.12) — each changes the order floats are summed in, so none can be bit-for-bit. Caveats: the ratios are path-dependent, so this is a decomposition of the logged product, not a forecast; and two "bit-for-bit" entries (SIMD/analytic *validation*) were precision changes that happened not to flip the best-epoch pick — counting only strictly math-unchanged work gives ~×2.25.

Round 2, by contrast, was mostly exact: 10 of its 16 accepted iterations reproduced the champion bit-for-bit. Iters 40–43 (for example the one-exponential sigmoid form and base-2 logs in the recurrence) and iter 58 (card order within a length, and the order of the gradient lane sums) are reassociations; iter 56 changed one user's weights because its recency power is correctly rounded where the C library's `powf` is off by one ulp.

## Round 3 in detail

Round 3 (iters 59–61) was about the **shape of the training data**, not the arithmetic — except for 61b, which traded transcendental accuracy. Both halves of iter 61 have since been deleted; only iter 60 (the flat arena itself) is in the code.

- **iter 60 (bit-for-bit, ×1.062).** The timed region used to free 37,970 `FSRSItem`s, each owning its own heap block of reviews. A leak probe (never freeing them) put that at 5.3% of a large user's time, with the kernel at 74.5%. The binding now hands Rust one flat *arena* — every card's reviews concatenated, an offsets table, and one `u64` per scored step — and the plan built from it is identical (same batches, same reduction order), so the weights are bit-for-bit.
- **iter 61a (bit-for-bit, ×1.019 on its own) — REMOVED 2026-12-13.** Storing the arena's steps *card-grouped* makes the plan O(cards) instead of O(steps): a card's longest prefix is its last step and its prediction count is its step count, so the hash index and the link array disappear. Plan build on the largest user: 0.9 ms → 0.6 µs. It was logged at ×1.019 because the median user took 5.4 ms in December; rounds 4 and 5 then made the rest of the call cheaper, so in today's build (2.6 ms) the same saving re-measures at **×1.040** (50 users, paired, bit-for-bit: identical parameters and LogLoss). It is below the 5% floor, so it cannot be an accepted iteration, and an unlogged trim is exactly what the log must not contain: the card-grouped storage, the hash-index-free `new_arena` and the one-walk layout it enabled are all deleted, and the arena is back to one `u64` per scored step in training order with a `link` chain that `layout` pointer-chases.
- **iter 61b (×1.052 for 61a + 61b together; this part was measured on top of 61a, so its own marginal is ×1.033) — REMOVED 2026-12-13.** The training forward switched to the degree-2 relative-minimax `exp2` (1.7e-3) and a degree-1 `log2` (2.3e-4 absolute in ln) — one FMA less per transcendental, ~17 per timestep — while the validation path and the frozen `evaluate()` kept the accurate polynomials. Mean LogLoss 0.308260 → 0.308283 on the 50 users the band is defined on (+2.3e-5, below the 1e-4 equal-wall-clock trigger); on 1000 users the same trade reads 0.317451 → 0.317705 (+2.5e-4), inside the band's width. It cleared every gate the campaign had, and it is gone anyway: constraint 14 forbids the trade, so the accurate polynomials are now the only ones in the build and the log records iter 61 as rejected.

**Which entry point carries the round-3 gains.** The arena is an optional field of `ComputeParametersInput`, and the campaign's timed call fills it: `compute_parameters_raw` is the bit-for-bit twin the paired protocol times for both sides of every comparison, so each ratio is arena-vs-arena (and, before the arena existed, item-vs-item under the same protocol). A caller that hands over prefix items — `compute_parameters(train_set, card_ids)`, which `compute_parameters.py` and `benchmark.py` use — trains the identical model through the older plan and does not get the iter-60/61 representation speedup. Both entry points were timed identically in every iteration, so the campaign's comparisons stay valid; the round-3 factor is a property of the arena path.

**Where the time went after iter 61** (`FSRS_PROFILE`, median user, 19.9k scored steps, 4.82 ms wall): gradient kernel 4.1 ms, batch layout 0.4 ms, gradient reduction 0.2 ms, Adam 0.1 ms, plan ~0 (this profile was taken with iters 61a and 61b in place; with both deleted the plan and the layout cost more and the kernel's share is a little larger). Everything except the kernel is hidden behind it on the second thread — ablating the entire recency weight is worth only ×1.010 — so only kernel instruction count can pay. The measured cost model: one transcendental ≈ 1% of the wall clock, ~10 kernel instructions ≈ 1%, and all 15 per-step divisions together only 3.2%.

**Dead ends measured** with the paired protocol: merging the two mutually exclusive post-lapse exponentials (×1.0065 — correct and bit-for-bit, but under the floor); a 4-card-per-lane kernel for the whole run (×0.948, iter 34); cached reciprocals instead of divisions (×0.989); fat LTO with one codegen unit (×1.0009); the `exp2` polynomial in Estrin form (×1.0066); a degree-1 `exp2` (×1.0566, but mean LogLoss 0.3166 — outside the band, and forbidden outright since constraint 14); and a stronger model's structural suggestion, clustering lapse-free cards so the post-lapse block can be skipped (×0.9936 — the median-by-size user lapses on 54% of its reviews, so only 52% → 54% of group-steps become block-free).

**Anchor and validation.** Direct paired runs of the iter-58 champion against the iter-61 champion: **×1.10** on 50 users (mean ×1.118) and **×1.109** on 1000 users (mean ×1.178), median 7.06 → 6.32 ms per user, 90% of users between ×1.06 and ×1.22. Those runs had both halves of iter 61 in place. After the deletion the segment is a **two-step estimate**, not a direct run: ×1.109 for iter 58 → the iter-61 champion, times the **×0.951** measured for that champion → the shipped code at the frozen recipe ([below](#what-was-deleted-and-what-it-cost)), giving **×1.055**, 6.14 → 6.45 ms per user. The two medians multiply to a median-of-ratios estimate rather than to a measured median, because iter 58's build is no longer on this machine and only the endpoints of each step were timed. The logged product is now ×1.062, which is iter 60 alone.

**One core, not two.** Both worker threads sit on the two SMT siblings of one physical core (1 thread 6.01 ms vs 2 threads 5.36 ms per user), so the second thread adds only 12%: removing work gains ~1:1, while moving work between the threads gains ~nothing.

## Round 4 (2026-12-08): the optimizer pipeline

Round 4 changes the *optimizer*, not the arithmetic: same FSRS formulas, same kernels. Two rule
changes from Andrew made it possible and made it measurable on a bigger set:

- **The constraint "don't change epochs/seed/hyperparameters" is lifted for this round.** Optimizer,
  hyperparameters and epoch count are all fair game.
- **The measurement set is the 1000-user split only** (no more 50-user anchors), and the gate is
  "mean LogLoss no worse than the champion's **after rounding to 4 decimals**". The champion reads
  0.31770456, so anything below 0.31775 passes.

**Result: ×2.28 median, ×3.40 mean, and a *lower* mean LogLoss (0.317581 vs 0.317705)** — paired
protocol, 1000 users, median 6.145 → 2.643 ms per user. Per-user record:
`result/optpipe5-paired-1000u.json`.

### The changes

| change | why it pays | measured |
| --- | --- | --- |
| NAdam (bias-corrected lookahead momentum) | the update leans on the gradient about to be seen, not just the one just used | −1.4e-4 at 5 epochs, −5e-5 at 4 |
| LR 0.0118 → 0.024, 9 epochs → 4 | the old LR was ~2x undertuned; nine passes were paying for a bad step size | at 7 epochs lr 0.0472 already beat the 9-epoch champion |
| batch 512 → 192 | twice the updates for the same data | −8e-4 at a fixed epoch budget |
| **decoupled anchor decay** (AdamW-style) instead of the coupled L2 gradient term | Adam's per-parameter `1/sqrt(v)` normalization makes a coupled anchor pull hardest on exactly the parameters the data constrains least | −1.6e-4 at the same cost |
| **per-user step budget** instead of a pass count | collections differ 1000x in size, so a pass count gave the smallest 20 optimizer steps and the largest 20 000 | −4.3e-4 at the same median time |

The anchor is now `w -= lr * wd * (w - init) / sigma^2` applied to the weights, with
`wd = 8e-4` and the coupled L2 term off (`FSRS_L2` restores it). The optimum is flat: 6e-4 / 8e-4 /
1e-3 differ by 3e-5, while 2.4e-3 and 3e-3 are clearly worse.

### The step budget is the interesting one

A per-user step budget replaces "run N epochs": the cosine horizon becomes the step count, so every
user anneals over the same number of steps. `num_epochs` is now only a cap on the epoch loop
(default 256, high enough that the budget decides for anything above ~2 batches per epoch). The
1000-user frontier (mean LogLoss @ median ms from `profiling/ll_sweep.py`), all at or below the
champion's 0.317705:

| steps × batch | mean LogLoss | median ms | paired |
| --- | --- | --- | --- |
| 320 × 256 | 0.317602 | 2.28 | ×2.34 (only 1.5e-4 from the gate) |
| **400 × 192** | **0.317581** | **2.29** | **×2.28 (shipped)** |
| 340 × 256 | 0.317479 | 2.39 | ×2.17 |
| 400 × 256 | 0.317113 | 2.74 | ×2.17 |
| 480 × 256 | 0.316813 | 3.20 | |
| 560 × 256 | 0.316509 | 3.60 | |
| 800 × 256 | 0.315913 | 4.94 | still 25% faster than the champion, best loss of all |

Because cost is now roughly `steps × batch` plus a per-user floor, the budget also makes the
optimizer's cost per collection nearly **independent of the collection's size** — a 1.35M-prediction
collection went from 344 ms to 38 ms. That is where the ×3.40 mean comes from against the ×2.28
median.

### Rejected after measurement (1000 users)

AMSGrad (+1.8e-4); linear LR warmup (+2.8e-4, +3.4e-4 with a higher LR); beta2 0.95 / 0.92
(+4e-5 / +2e-5); beta1 0.6 / 0.75 / 0.8 and beta2 0.97 / 0.99 / 0.995; per-group LR scaling;
per-parameter sigma step scaling; EMA of iterates; L2-strength ramps; global grad-norm clipping;
micro-stepping; warm start from a population-mean init; batch 384 / 512 / 768 / 1024; every
non-cosine LR shape (constant / WSD / WSDC / inverse / linear / cos8 / cos7 / exp6 / poly2); and, at
the shipped step budget, batch 128 (13% faster, +5e-4 loss), batch 64 (does not catch up) and
128 × 560 / 128 × 720 (slower than 192 × 400 at the same loss).

### Tooling notes

- Grid definitions live in `profiling/opt_grids/ll1000_*.json`; the aggregate row of every sweep (mean
  LogLoss, dLL, median ms per config) is collected in `result/round4-ll1000-summary.json`, and the
  per-user payloads stay out of git (they are ~1 MB each).
- The harnesses are `profiling/ll_sweep.py` (accuracy + timing, `compute_parameters_raw` on the
  `raw1000_split` cache, parallel workers, one config grid per run) and `profiling/measure_paired.py`
  with `FSRS_PAIRED_RAW=raw1000_split` (the official paired number).
- Every knob is still an `FSRS_*` env var: `FSRS_N_EPOCHS`, `FSRS_BATCH_SIZE`, `FSRS_LR`,
  `FSRS_BETA1`, `FSRS_BETA2`, `FSRS_L2`, `FSRS_WD`, `FSRS_STEPS`, `FSRS_NESTEROV`, plus the
  profiling-only `FSRS_PROFILE` / `FSRS_VALIDATE`.
- `hp_tune.py` and `default_param_tune.py` assume the old 9-epoch / lr 0.0118 operating point; their
  grids need re-basing before they mean anything again.
- Training is deterministic (same seed, group-ordered sums), so a mean LogLoss reproduces exactly
  between `ll_sweep.py` and the paired run: 0.31758135 both times.
- This round is **not** logged in `result/history.jsonl`: it ran under a different gate (1000 users,
  4-dp rounding) and its ratios are not comparable with the arena's 50-user ones. The plot and the
  ×404 product are the earlier campaign's record and are left untouched.

## Round 5 (2026-12-09): build each batch only when the steps reach it, on whichever thread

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

The two threads sit on the two SMT siblings of ONE physical core (round 3: 1 thread 6.01 ms vs 2
threads 5.36 ms per user, so the second thread adds ~12%), which is why the layout cannot be hidden
by moving it between threads, and why its instruction count pays ~1:1.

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

**One walk per card through the layout (bit-for-bit, x1.0015 median) - removed with iter 61a.**
The arena stored a card's scored steps ascending in `t`, so the delta/rating write and the weight
write became one ascending walk: no second pass, no per-slot index multiply, no re-read of the
rating, and the weight array came from plain zeroed memory (a padded lane's +0.0 reads as
`|swt| = 0`) instead of a `-0.0` fill. The layout pass itself went **0.50 -> 0.32 ms** (user 743) and
**1.27 -> 0.85 ms** (user 597) per layout with `FSRS_LREP=5` (the same data laid out 5 times, so the
training is untouched) - a 1.5x. End to end on 1000 users it was worth only **x1.0015 median,
x1.0046 mean**: the layout is almost entirely hidden behind the kernel on the other SMT thread. It
needed the card-grouped storage, so it went out with iter 61a (it was never in the headline chain,
which carries the x1.013 of the two changes above it). Record: `result/optpipe8-paired-1000u.json`.
Lesson: the earlier "a 2x-faster layout is worth ~25%" was an inference from the exposed half of the
layout, and it was wrong by more than 10x.

**Harnesses added:** `profiling/ab_time.py` (alternating in-process A/B on chosen users, which is
where the LREP and skip ablations were measured) and `profiling/check_bitexact.py` (parameter-exact
comparison of a candidate `.pyd` against a reference one, the cheapest correctness gate before a
paired run).

## What was deleted, and what it cost

Two things the campaign accepted are no longer in the code, and the log no longer counts them:
iters 23 and 61b (the cruder transcendentals, a lever Andrew has reverted twice and constraint 14 now
forbids) and iter 61a, the card-grouped arena that cleared every gate except the 5% floor.

**The transcendentals.** `exp` and `ln` are the most expensive instructions in the training kernel,
so a cheaper polynomial is a tempting lever, and it has been pulled twice. Iter 23 (round 1) replaced
the accurate minimax polynomials with a cruder pair in the windowed kernel: accepted at ×1.0958,
reverted on 2026-06-04, because a later change had already removed most of the work it targeted, so
the 5-6% it measured bought 4e-4 of LogLoss for very little. Iter 61b (round 3) made the same trade
again in the training forward, ×1.033 on its own on top of 61a. The code that made both possible
was a const-generic `FAST` flag threaded through every kernel function, with a second, cruder
polynomial pair compiled in behind it. On 2026-12-13 that machinery and both cruder pairs were
**deleted**: `kernel_simd.rs` holds one implementation of each transcendental (degree-3 `exp`,
degree-2 `ln`), and constraint 14 in [`CLAUDE.md`](CLAUDE.md) forbids reintroducing the trade - a
cheaper `exp`/`ln`, a lookup table or fast-math is rejected on sight, however much time it saves.

**The arena.** Iter 61a stored the arena's steps card-grouped, which made the plan O(cards) instead of
O(steps) and let the layout do one ascending walk per card. It is bit-for-bit, and in today's build it
is worth ×1.040 (see the round-3 notes above) - but it was measured at ×1.019 when it was
accepted, i.e. below the 5% floor, so it was never a legal accepted iteration and lived on as an
unlogged trim. The log is meant to be the code, so it is deleted too: the arena is back to one `u64`
per scored step in training order, `new_arena` builds its `link` array again, and the layout
pointer-chases it.

**What the deletion costs**, measured end to end on the 1000-user split with the paired protocol
(`profiling/measure_paired.py`, both sides on the same recipe, LogLoss from each side's own frozen
`evaluate_raw`):

| recipe | speed | median ms/user | mean LogLoss | what the two sides are |
| --- | --- | --- | --- | --- |
| original (frozen) | **×0.951** | 6.142 → 6.452 | 0.317705 → **0.317451** | 2026-12-05 iter-61 champion → shipped code |
| retuned (shipped) | **×0.932** | 2.617 → 2.861 | 0.317581 → **0.317322** | shipped code with the deletion removed → shipped code |

The frozen row compares a build from before rounds 4 and 5 with today's code, so it also carries round 5's two bit-for-bit setup trims (the layout truncation and the main thread building the batch it waits for). That is exactly the comparison the code-only row needs - iter 58 → the shipped code at the frozen recipe - and it is why the ×481 chain multiplies no separate ×1.013. The retuned row compares two builds that both have rounds 4 and 5, so ×0.932 is the deletion on its own. Round 5 is bit-for-bit, so neither LogLoss column is affected by it.

At the retuned recipe the deletion costs **7.3%** of the wall clock, and that row is the deletion alone
(both of its builds have rounds 4 and 5). At the frozen recipe the row reads **4.9% slower**, but that
is the deletion plus round 5's setup trims, because its starting build predates them; the deletion by
itself is therefore a little smaller there, and the chain above uses the row as a whole. The deletion
costs more at the retuned recipe because rounds 4-5 shrank the kernel's share of the call, so the plan
build and the layout walk the arena optimised are a bigger part of a 2.6 ms call than of a 6.1 ms one.
In exchange the mean LogLoss falls by 2.5e-4 / 2.6e-4, which is what iter 61b had been buying with
accuracy.

The two components, measured separately on the 50-user set where the band is defined: the cruder
transcendentals ×0.980 (mean LogLoss 0.308995 → 0.308567) and the arena ×0.961
(bit-for-bit: identical parameters and LogLoss on all 50 users). The per-user records are in
`result/removal-1000u-frozen-recipe-paired.json`, `result/removal-1000u-retuned-recipe-paired.json`,
`result/removal-50u-arena-only-paired.json` and `result/removal-50u-transcendentals-paired.json`, so
every ratio above can be recomputed from the committed files.

**What it does to the numbers in this file and in the README:**

- **The product loses two accepted iterations** (23 and 61), so the progress plot's cumulative figure
  drops from ×466.3 to ×404.3 and its round-1 product from ×112.7 to ×102.9.
  Round 3's product is now iter 60 alone (×1.062).
- **Both chains are re-anchored on the runs above**: the code-only row is 98.2 × 1.37 × 3.39
  × 1.109 × 0.951 = ×481, and the retuned row is the old ×1168 × 0.932 =
  ×1088. The plot's yellow star moves to ×1088 / 2.86 ms with them.

## Portability

All numbers are from one x86 machine (Ryzen 9 5950X). Most of the speedup is portable; part is not:

- **AVX2 is a further x86 bonus.** Rebuilding with `RUSTFLAGS="-C target-cpu=native"` turns each 8-wide SIMD op from two 128-bit SSE2 ops into one 256-bit AVX2 op — ~1.9× more at the end of round 1 (~×188). It cannot count: the binary is built for one machine, and shipping it would need runtime CPU dispatch. The round-2 kernels are also dispatch-bound partly because SSE2's two-operand form forces register copies that AVX's three-operand form would remove.
- **ARM / Apple Silicon.** The explicit SIMD did not speed up an Apple M-chip when the fsrs-rs maintainers tried it: `wide` compiles to real NEON there, but Apple's very wide out-of-order cores already extract the cross-card parallelism from scalar code. The algorithmic core — analytic gradient, O(N) window, host-side Adam, build-once batching — transfers everywhere, and is what went upstream in [PR #411](https://github.com/open-spaced-repetition/fsrs-rs/pull/411) and [PR #419](https://github.com/open-spaced-repetition/fsrs-rs/pull/419).

## `benchmark.py` options

`uv run benchmark.py --help` lists all flags. The common ones:

| Flag | Description | Default |
| --- | --- | --- |
| `--processes` | Number of worker processes. | `8` |
| `--data` | Path to `revlogs/*.parquet`. | `../anki-revlogs-10k` |
| `--max-user-id` | Maximum user ID to process (inclusive). | unset |
| `--default` | Evaluate default parameters without per-user training. | off |
| `--n_splits` | Number of TimeSeriesSplit folds. | `5` |
| `--short` | Include short-term reviews. | off |
| `--secs` | Use `elapsed_seconds` as the interval instead of days. | off |
| `--recency` | Recency-weight the training items. | off |
| `--raw` | Save raw per-review predictions to `raw/<name>.jsonl`. | off |
| `--file` | Save per-user evaluation results to `evaluation/<name>/`. | off |
