## What this branch does

Two rounds of work on one file, `fsrs-rs/src/training.rs` (plus docs and the profiling
harnesses that measured it). **No FSRS formula change and no kernel arithmetic change**: every
commit is either the optimizer/schedule or the per-user setup, and all of it is gated on the mean
LogLoss over the 1000-user split.

| | median speedup | mean speedup | mean LogLoss |
|---|---|---|---|
| round 4: the optimizer pipeline | **x2.28** | x3.40 | 0.31770456 -> **0.31758135** (lower) |
| round 5: the per-user setup | x1.013 | x1.085 | unchanged |
| **cumulative vs the round-3 champion** | **x2.31** | **x3.71** | **0.31758135** |

Paired protocol (`profiling/measure_paired.py`, 1000 users, `FSRS_PAIRED_RAW=raw1000_split`):
median 6.145 -> 2.614 ms per user. The gate for these rounds was the mean LogLoss after 4-decimal
rounding (champion 0.31770456 reads 0.3177, so anything below 0.31775 passes).

## Round 4: the optimizer pipeline

| change | why | effect |
|---|---|---|
| NAdam (bias-corrected lookahead momentum) | the update leans on the gradient about to be seen, not only the one just used | -1.4e-4 at 5 epochs |
| LR 0.0118 -> 0.024, 9 epochs -> 4 | the old LR was ~2x undertuned | at 7 epochs lr 0.0472 already beat the 9-epoch champion |
| batch 512 -> 192 | twice the updates for the same data | -8e-4 at a fixed epoch budget |
| decoupled anchor decay (`wd = 8e-4`) instead of the coupled L2 gradient term | Adam's per-parameter `1/sqrt(v)` makes a coupled anchor pull hardest on exactly the parameters the data constrains least | -1.6e-4 at the same cost |
| per-user step budget (400 x 192) instead of a pass count | collections differ 1000x in size, so a pass count gave the smallest 20 optimizer steps and the largest 20 000 | -4.3e-4 at the same median time |

The step budget also makes the cost per collection nearly independent of the collection's size, and
the cosine horizon is the true step count. `FSRS_STEPS=0` restores plain epoch counting.

## Round 5: the per-user setup (bit-for-bit)

`param_hash_diffs` is 0 against the round-4 build and the mean LogLoss is identical to the last
digit, so this part cannot move the accuracy gate at all.

- **Lay out only the batches the step budget can reach.** A collection with more batches than
  optimizer steps was transposing the whole tail into kernel tiles first; at 400 steps that is every
  user above ~77k predictions. The biggest collection (1 351 847 predictions) goes 63.2 -> 9.8 ms on
  its own. Paired: median x1.003, **mean x1.12**.
- **The main thread builds the batch it is waiting for** (a per-batch `AtomicU8` claim, so the two
  threads never build the same batch) instead of spinning. The helper is ~1.4x slower per batch
  (~4.4 us) than the main thread is per step (~3.2 us), so the tail of the first pass was idle spin.
- **One ascending walk per card through the layout** (the arena already stores a card's scored steps
  ascending in `t`), with running offsets and a zeroed weight array instead of a `-0.0` fill: the
  layout pass itself is 1.5x cheaper (0.50 -> 0.32 ms per pass on a 31k-prediction user, 1.27 ->
  0.85 ms on a 75k one). End to end that one is only x1.0015 median: the layout is almost fully
  hidden behind the kernel on the sibling SMT thread.

## Where the remaining time is

For the median-time user (~50k predictions, 2.6 ms): ~1.3 ms of the 400 optimizer steps of SIMD
kernel, ~0.3 ms building the batch plan, ~0.1 ms of thread spawn, and the batch layout mostly hidden.
The kernel is at the SSE2 limit from round 3, and the LogLoss gate leaves ~1.7e-4 of room, which is
about 3% of the step budget, so further median gains need an optimizer that converges in fewer
passes rather than more micro-work.

## Correctness and reproduction

- `cargo test --release`: 9/9, after every build.
- `profiling/check_bitexact.py` compares the 34 parameters against a reference `.pyd`; the round-5
  commits are identical on 11 users including the largest.
- Mean LogLoss reproduces exactly between the sweep and the paired run (0.31758135 both times), so
  training is deterministic.
- Every knob stays an `FSRS_*` env var and defaults to the shipped value.

## Rejected, with numbers

AMSGrad (+1.8e-4); linear LR warmup (+2.8e-4); beta2 0.95 / 0.92 (+4e-5 / +2e-5); per-group LR;
sigma scaling; EMA of iterates; L2 ramps; gradient clipping; micro-stepping; population-mean warm
start; batch >= 384 (and batch 128, +5e-4); every non-cosine LR shape; a size-dependent step budget
(worse on both axes in an offline fit over the measured frontier); packing a batch to a multiple of 8
cards (a card of length L needs L rows but scores L-1 predictions, so utilisation cannot exceed
(L-1)/L = ~0.75 against a measured 0.672, i.e. x1.12 at best for the median); and cruder
transcendentals (round 1's cruder `exp2` bought ~5% for ~4e-4 LogLoss, so it is off the table).

## Records

`result/optpipe{3..8}-paired-1000u.json` (paired summaries), `result/round4-ll1000-summary.json`
(every grid's aggregate rows), `profiling/opt_grids/*.json` (the grids), `DETAILS.md` round 4 and
round 5 sections, and `profiling/ll_sweep.py` / `profiling/opt_sweep.py` /
`profiling/measure_paired.py` for the harnesses.

Round 4 and round 5 are deliberately **not** logged in `result/history.jsonl` and not plotted: they
ran under a different gate (1000 users, 4-decimal rounding) and their ratios are not comparable with
the arena's 50-user ones, so mixing them would corrupt the x466 product.

🤖 Written by an AI agent
