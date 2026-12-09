# fsrs-rs-speed-autoresearch

An **autoresearch loop** that made [FSRS-rs](https://github.com/open-spaced-repetition/fsrs-rs) parameter optimization **over 500× faster** — so Anki users spend less time staring at the optimizer's progress bar and more time doing reviews — **while keeping its accuracy within a fixed band**. An AI agent (Claude) proposes a change, measures it under a strict protocol, and keeps it only if it clears both the speed and the correctness bars. Its portable core is already upstream in FSRS-rs ([PR #411](https://github.com/open-spaced-repetition/fsrs-rs/pull/411), [#419](https://github.com/open-spaced-repetition/fsrs-rs/pull/419)). Inspired by AlphaEvolve and [Andrej Karpathy's "autoresearch"](https://github.com/karpathy/autoresearch); see also [my other autoresearch repo](https://github.com/Expertium/fsrs-autoresearch) and an [LLM benchmark based on this repo](https://github.com/Expertium/fsrs-optimizer-bench).

[![Campaign progress: cumulative median speedup (top) and median per-user optimizer time (bottom) vs iteration](result/history_plot.png)](result/history_plot.png)

Logarithmic Y axes:
[![The same two panels with logarithmic y axes](result/history_plot_log.png)](result/history_plot_log.png)

*Each point is an accepted change, measured against the then-current champion. The top panel is the compounding median speedup vs the original baseline; see [Tracking progress](#tracking-progress).*

> **Working on this repo (human or AI)? Read [`CLAUDE.md`](CLAUDE.md) first.** It is the authoritative spec: goal, measurement protocol, constraints, acceptance bars, code map and profiling findings. This README is the human-facing summary.
>
> **Technical details** — the paired timing protocol, the accuracy band, why the progress plot is slightly optimistic (winner's curse), round-1 breakdowns and portability — are in [`DETAILS.md`](DETAILS.md).

## The idea

The target is the Rust `compute_parameters()` in [`fsrs-rs/`](fsrs-rs) (exposed to Python via [`fsrs_rs_python/`](fsrs_rs_python)) — the routine Anki runs when a user optimizes FSRS parameters. `compute_parameters.py` times it per user and scores it with the frozen Rust `evaluate()` (train set == test set); `benchmark.py` is the 5-fold reference harness for honest accuracy.

A candidate is **accepted only if** all of these hold:

- **Speed:** the median user is **≥5% faster** (median over 50 users of the per-user time ratio), and the gain out-runs any added code complexity (`speed ≥ complexity_ratio^2.5`, see `complexity.py`).
- **One user alone:** the gain also holds for a single user optimized alone (no wins that only appear with many users in parallel).
- **Accuracy:** math-preserving changes must reproduce the champion bit-for-bit; reassociation/precision changes must keep the 50-user mean LogLoss in **[0.3078, 0.3113]** — the original 0.3098, −0.0020/+0.0015 (the lower end was widened by 0.0005 on 2026-09-29, when the champion sat just above the old edge, so a small accuracy *gain* no longer fails the check).
- **Portable:** no CPU- or OS-specific tricks (the SIMD is the SSE2/NEON baseline), at most 2 threads per user, same epochs, seed and hyperparameters.

## Measuring

**Official timing is paired A/B** (`profiling/measure_paired.py champion.pyd candidate.pyd`): the champion and the candidate run the **same user at the same time** on neighbouring CPU blocks, so background load hits both equally and cancels in the ratio (run-to-run spread ~0.5%, vs ~5% when the two binaries ran one after the other). Each user runs 3 times per binary (min of 3); the binaries swap cores and start order between reps. It uses 4 threads by default (`FSRS_PAIRED_SLOTS` raises it). `profiling/devbench/bench_min.py` is the one-user-alone check.

Setup: put [anki-revlogs-10k](https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k) next to this repo (`../anki-revlogs-10k`), run `uv sync` (builds the Rust extension), then `python profiling/devbench/cache_raw.py` once to cache the per-user arrays. The original speed harness still works:

```bash
uv run compute_parameters.py --algo FSRS-rs --short --secs --recency --processes 10 --max-user-id 50
```

For low-noise timing on Windows the campaign pins the CPU clock and keeps workers off logical CPUs 0–3; see [`DETAILS.md`](DETAILS.md#low-noise-setup-windows).

## Tracking progress

`uv run plot_history.py` renders `result/history.jsonl` to `result/history_plot.png` (linear) and `result/history_plot_log.png` (log y). The top panel is the **product of the accepted iterations' median speed ratios**; the bottom panel is the median per-user time, which is machine- and session-specific and only informational.

The product leans slightly high (a noisy ratio is kept only when it clears 1.05), so the campaign re-checks it with direct **anchor** measurements: in round 2 the product from iter 27 to 58 is ×3.70, while a direct paired run of the iter-27 champion against the final one gives **×3.38** (50 users); in round 3 the product from iter 58 to 61 is ×1.117 against a direct **×1.10**. See [`DETAILS.md`](DETAILS.md#why-the-cumulative-number-is-slightly-optimistic-winners-curse).

**Why the graph ends at ×466 and the headline says ×505.** They measure different things, and every round's 1000-user number is *below* that round's product. ×466 is the product of 50-user marginal ratios on one model version, and it leans high for the reason above. ×505 chains three direct 1000-user runs with the model port: 98.2 (round 1) × 1.37 (the port) × 3.39 (round 2) × 1.109 (round 3). The port is not an arena iteration, so it has no entry in `result/history.jsonl` and the graph cannot show it; it is larger than the combined shrink of the three rounds (112.7 → 98.2, 3.70 → 3.39, 1.117 → 1.109), so the end-to-end number lands above the plotted one. `DETAILS.md` has the arithmetic.

## Results

**Round 1 (iters 0–27): ×98.2 on 1000 users.** The big steps were a hand-written analytic gradient instead of autodiff (×2.17), SIMD across 8 cards (`f32x8`, ×2.50), and an O(N) expanding window instead of O(N²) per-prefix re-runs (×3.12), plus a hand-rolled Adam and build-once batching. One precision trade was later reverted, and porting the finished FSRS-7 model without the per-epoch validation pass added ×1.37 (details in [`DETAILS.md`](DETAILS.md#round-1-in-detail)).

**Round 2 (iters 28–58): a further ×3.38 (50-user anchor), ×3.39 on 1000 users.** Main wins: a second thread that shares each batch's card groups (bit-for-bit, via per-group sums added in a fixed order), SSE2-friendly kernels (the loop is dispatch-bound, so removing moves and spills paid most), a cheaper sigmoid form, skipping lapse-only terms when no card lapsed, caching forward values the backward needs, a lighter batch plan (open-addressing card index, per-card chains), and lazy batch layout plus item frees on the second thread. Mean LogLoss is 0.30826 (50 users), inside the band.

**Round 3 (iters 59–61): a further ×1.10 (50-user anchor), ×1.109 on 1000 users.** Both accepted changes were about the *shape of the training data*, not the arithmetic. Iter 60 replaced the 37,970 per-prefix review vectors that a large user's timed region used to allocate and free (5.3% of a large user's time) with one flat "arena" of three buffers, and rebuilt the identical batch plan from it — bit-for-bit, ×1.062. Iter 61 then stored the arena's steps grouped per card, so the plan is built in one pass over the cards instead of one pass over all 37,970 steps (bit-for-bit, ×1.019 on its own), and switched the training forward to cheaper degree-2 `exp`/degree-1 `log` polynomials (the two parts together measure ×1.052; mean LogLoss 0.308260 → 0.308283). Iter 59 (merging the two mutually exclusive post-lapse exponentials) was correct and bit-for-bit but only +0.65%, so it was rejected. *Scope:* the arena is an optional input, so these two changes speed up the timed call (`compute_parameters_raw`); a caller that passes prefix items (`compute_parameters(train_set, card_ids)`) trains the same model through the older plan and does not get them.

**Why it stopped there.** After iter 61 the gradient kernel is ~85% of the timed region on the median user, so only kernel instruction count can pay. Ceiling probes: replacing all 15 per-step divisions with multiplies is worth ×1.032 (every real replacement costs more than the single `divps` it removes), and a degree-1 `exp` polynomial reaches ×1.057 but pushes the mean LogLoss to 0.3166, outside the band. A consultation with a stronger model (Claude Fable 5.2) produced one structural idea — making the post-lapse block skippable — which measured ×0.994: slower, because the median-by-size user lapses on 54% of its reviews. With SSE2 only (no AVX), this is the practical limit.

**1000-user validation.** Round 2 (round-2 start vs the iter-58 champion, paired): median speedup **×3.39** (mean ×3.39; 90% of users between ×3.16 and ×3.73), median time 23.9 → 7.1 ms per user, mean LogLoss 0.317462 → 0.317451. Round 3 (iter-58 champion vs the iter-61 champion, paired): median **×1.109** (mean ×1.178; 90% of users between ×1.06 and ×1.22), median time 7.06 → 6.32 ms per user, mean LogLoss 0.317451 → 0.317705 (the degree-2 `exp` trade; the 50-user band check reads 0.30828, inside [0.3078, 0.3113]). Composed with round 1 (×98.2) and the finished-model port (×1.37), the optimizer is **about ×505 faster** than the original on 1000 users (a composition across two model versions, not one measured chain). The ×1.37 port is not an arena iteration, so the ×466 product cannot include it: that is why the headline sits above the graph. Per-user records: `result/round2-1000u-paired-iter58.json`, `result/round3-1000u-paired-iter61.json`.

**Round 4 (2026-12-08): the optimizer pipeline, ×2.28 median / ×3.40 mean on 1000 users.** Same
formulas, same kernels: only the optimizer moved. NAdam instead of plain Adam, lr 0.0118 → 0.024,
9 → 4 epochs, batch 512 → 192, a decoupled anchor decay instead of the coupled L2 gradient term, and
a per-user **step budget** instead of a pass count (collections differ 1000x in size, so a pass count
gave the smallest 20 optimizer steps and the largest 20 000). Mean LogLoss went *down*,
0.317705 → 0.317581, so no accuracy was traded away; median time 6.15 → 2.64 ms per user. This round
ran under a rule change from Andrew that lifted the "same epochs/hyperparameters" constraint,
measured on the 1000-user split only, with the gate applied to the mean LogLoss after rounding to 4
decimals. Negative results and the full frontier are in
[`DETAILS.md`](DETAILS.md#round-4-2026-12-08-the-optimizer-pipeline).

**Round 5 (2026-12-09): the batch layout, bit-for-bit.** Same optimizer, same kernel, same
weights to the last digit: the one-time per-user setup was cut instead. A collection with more
batches than optimizer steps no longer lays out the batches the 400-step budget never reaches (the
biggest 1000-user collection goes 63.2 -> 9.8 ms alone), and the main thread now builds the batch it
would otherwise wait for, since the helper thread is slower per batch than the main thread is per
step. Paired, 1000 users: **median x1.013 reaching x2.31 cumulative over the round-3 champion, mean
x1.085 reaching x3.69**, mean LogLoss unchanged at 0.31758135.

**Portability.** All numbers are x86 (Ryzen 9 5950X). The algorithmic core transfers everywhere; the explicit SIMD did not speed up Apple Silicon when the fsrs-rs maintainers tried it (its wide cores already extract that parallelism from scalar code), so ARM users should expect a smaller factor. An AVX2 build (`-C target-cpu=native`) roughly doubles the SIMD part on x86 but is not portable, so it does not count.

## Repo tour

`compute_parameters.py` (speed harness) · `benchmark.py` (reference) · `fsrs-rs/src/` (the Rust crate: `training.rs` plan/threads/Adam, `kernel_simd.rs` the SIMD forward+backward, `inference.rs` the frozen scorer) · `fsrs_rs_python/` (PyO3 binding) · `profiling/` (paired timing, probes) · `result/` (per-user records, history, plots). Full map: *Code layout* in [`CLAUDE.md`](CLAUDE.md).
