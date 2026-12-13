# fsrs-rs-speed-autoresearch

An **autoresearch loop** that made [FSRS-rs](https://github.com/open-spaced-repetition/fsrs-rs) parameter optimization **about ×480 faster** with the training recipe frozen — same optimizer, same learning rate, epochs, batch size and seed — and **about ×1090 faster** once the optimizer's own hyperparameters were allowed to move. Accuracy stayed where it was. Now Anki users can spend less time watching the optimization progress bar and more time doing reviews.

An AI agent proposes a change, measures it under a strict protocol, and keeps it only if it clears both the speed and the accuracy bars. The FSRS-7 formulas themselves were never touched. A lot of these improvements have been merged into FSRS-rs ([PR #411](https://github.com/open-spaced-repetition/fsrs-rs/pull/411), [#419](https://github.com/open-spaced-repetition/fsrs-rs/pull/419)). Inspired by AlphaEvolve and [Andrej Karpathy's "autoresearch"](https://github.com/karpathy/autoresearch); see also [my other autoresearch repo](https://github.com/Expertium/fsrs-autoresearch) and an [LLM benchmark based on this repo](https://github.com/Expertium/fsrs-optimizer-bench).

[![Campaign progress: cumulative median speedup (top) and median per-user optimizer time (bottom) vs iteration](result/history_plot.png)](result/history_plot.png)

Logarithmic Y axes:
[![The same two panels with logarithmic y axes](result/history_plot_log.png)](result/history_plot_log.png)

*Green: one point per accepted change, each timed against the then-current champion, compounded into a cumulative speedup (top) and the median per-user time it was measured at (bottom). The **yellow star** marks the second row of the table below: the same optimizer with its hyperparameters retuned. The curve compounds the campaign's own per-change ratios, so it ends at ×404 — about a sixth below the table's direct end-to-end figures. Two wins the campaign accepted and later removed (iters 23 and 61, the cruder transcendentals and the sub-5% arena) are struck from the product, and the product is upward-biased by selection; DETAILS.md reconciles the two numbers.*

> **Working on this repo (human or AI)? Read [`CLAUDE.md`](CLAUDE.md) first** — the authoritative spec: goal, protocol, constraints, acceptance bars, code map and profiling findings. [`DETAILS.md`](DETAILS.md) is the long-form record: the paired timing protocol, why the compounded product is slightly optimistic, the measurements behind every number above, and every negative result.

## Results

Median user, 1000-user split of [anki-revlogs-10k](https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k), paired A/B timing (protocol below), mean LogLoss on the same split:

| build | speedup | mean LogLoss |
| --- | --- | --- |
| **code only** — the training trajectory is untouched | **×481** | 0.3175 |
| **+ retuned hyperparameters** — NAdam instead of Adam, lr 0.0118 → 0.024, batch 512 → 192, a 400-step per-user budget instead of a pass count, decoupled anchor decay instead of an L2 gradient term | **×1088** | 0.3173 |

The first row shows the results of the campaign run under the original training recipe; the second row shows the results after re-tuning the hyperparameters of the optimizer, which changes the training trajectory but not FSRS formulas.
In the code-only era the big wins were a hand-written analytic gradient instead of autodiff, SIMD across eight cards, one expanding-window pass instead of per-prefix re-runs, and a batch plan built once and shared by two threads; [`DETAILS.md`](DETAILS.md) has the full story. On this machine the median user's optimizer call went from roughly 3 s to 2.6 ms. Both rows were measured with iters 61a and 61b in place. Both are now out of the code (constraint 14 for the cruder transcendentals, the 5% floor for 61a), and the removal was re-measured end to end on the same 1000 users: **4.9% slower** at the original recipe and **7.3% slower** at the retuned one, for mean LogLoss **2.5e-4 / 2.6e-4 lower**. The two figures above carry those measured factors. The original-recipe run starts from the 2026-12-05 build, so besides the removal it carries round 5's two bit-for-bit setup trims; the retuned run compares two builds that both have rounds 4 and 5, so it is the removal alone. The round-3 segment that feeds the code-only row is a two-step estimate (iter 58 → the iter-61 champion × that champion → today's code), not one paired run: iter 58's build no longer exists. [`DETAILS.md`](DETAILS.md) has both paired runs and both estimates.

## How a change gets accepted

The target is the Rust `compute_parameters()` in [`fsrs-rs/`](fsrs-rs) (exposed to Python via [`fsrs_rs_python/`](fsrs_rs_python)) — the routine Anki runs when a user optimizes FSRS parameters. `compute_parameters.py` times it per user and scores it with the frozen Rust `evaluate()` (train set == test set); `benchmark.py` is the 5-fold reference harness for honest accuracy.

A candidate is kept only if:

- **Speed:** the median user is **≥5% faster**, and the gain out-runs the added code complexity (`speed ≥ complexity_ratio^2.5`, see `complexity.py`).
- **One user alone:** the gain also holds for a single user optimized alone (no wins that only appear with many users in parallel).
- **Accuracy:** a change that only rearranges the math must reproduce the champion bit-for-bit; anything that changes precision or the training trajectory must keep the mean LogLoss within a certain range (code-only era), or at or below the champion's, compared after rounding to 4 decimals (optimizer tuning era).
- **Portable:** no CPU- or OS-specific tricks (the SIMD is the SSE2/NEON baseline), at most 2 threads per user, with each thread doing *different* kind of work, not simply parallelizing the same work.
- **No cruder transcendentals:** the accuracy of `exp`/`ln` is not a speed lever. A cheaper polynomial, a lookup table or fast-math is rejected however much time it saves (constraint 14; the trade passed twice and was reverted twice).

## Measuring

**Official timing is paired A/B** (`profiling/measure_paired.py champion.pyd candidate.pyd`): the champion and the candidate run the **same user at the same time** on neighbouring CPU blocks, so background load hits both equally and cancels in the ratio (run-to-run spread ~0.5%, against ~5% when the two binaries are timed one after the other). Each user runs 3 times per binary (min of 3); the binaries swap cores and start order between reps. It uses 4 threads by default (`FSRS_PAIRED_SLOTS` raises it). `profiling/devbench/bench_min.py` is the one-user-alone check, `profiling/check_bitexact.py` compares the parameters two builds produce user by user, and `profiling/ab_time.py` does the same A/B timing in-process for quick ablations.

Setup: put anki-revlogs-10k next to this repo (`../anki-revlogs-10k`), run `uv sync` (builds the Rust extension), then `python profiling/devbench/cache_raw.py` once to cache the per-user arrays. The original speed harness still works:

```bash
uv run compute_parameters.py --algo FSRS-rs --short --secs --recency --processes 10 --max-user-id 50
```

For low-noise timing on Windows the campaign pins the CPU clock and keeps workers off logical CPUs 0–3; see [`DETAILS.md`](DETAILS.md#low-noise-setup-windows).

## Portability

All numbers are x86 (Ryzen 9 5950X). The algorithmic core transfers everywhere; the explicit SIMD did not speed up Apple Silicon when the fsrs-rs maintainers tried it (its wide cores already extract that parallelism from scalar code), so ARM users should expect a smaller factor. An AVX2 build (`-C target-cpu=native`) roughly doubles the SIMD part on x86 but is not portable, so it does not count.

## Repo tour

`compute_parameters.py` (speed harness) · `benchmark.py` (reference) · `fsrs-rs/src/` (the Rust crate: `training.rs` plan/threads/optimizer, `kernel_simd.rs` the SIMD forward+backward, `inference.rs` the frozen scorer) · `fsrs_rs_python/` (PyO3 binding) · `profiling/` (paired timing, probes) · `result/` (per-user records, history, plots). Full map: *Code layout* in [`CLAUDE.md`](CLAUDE.md).
