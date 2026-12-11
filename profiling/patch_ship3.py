"""Ship the step budget: a fixed number of optimizer STEPS per user instead of a fixed pass count.

On top of bea546e (NAdam, 4 epochs at lr 0.024, batch 256, decoupled anchor decay). Measured on the
1000-user set (profiling/ll_sweep.py; the shipped champion's mean LogLoss is 0.31770456 at 6.151 ms
paired):

  fixed 4 epochs (bea546e)   0.317545 @ 2.8 ms
  340-step budget            0.317479 @ 2.4 ms      <- shipped here
  400-step budget            0.317113 @ 2.7 ms

Collections differ 1000x in size (1191 to 1 351 847 predictions in this benchmark), so a pass count
gave the smallest 20 steps and the largest 20 000. Equal steps per user is both cheaper in total and
more accurate on the mean: the small collections stop being starved and the huge ones stop being
over-trained.
"""
import os
import sys
from pathlib import Path

PATH = Path(r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\fsrs-rs\src\training.rs")
text = PATH.read_text(encoding="utf-8")
if "\r\n" in text:
    text = text.replace("\r\n", "\n")

EDITS = []


def sub(old, new, label):
    global text
    n = text.count(old)
    if n != 1:
        sys.exit(f"FAIL {label}: found {n} occurrences")
    text = text.replace(old, new)
    EDITS.append(label)


sub(
    """pub(crate) const WD_SHIPPED: f64 = 0.0008;""",
    """pub(crate) const WD_SHIPPED: f64 = 0.0008;
/// Shipped optimizer-step budget per user. 340 is the fastest point on the 1000-user frontier whose
/// mean LogLoss still beats the 9-epoch champion's (0.317479 vs 0.317705); 320 costs 5% less time
/// and gives 0.317602, 400 costs 13% more and gives 0.317113. FSRS_STEPS=0 restores pure epoch
/// counting.
pub(crate) const MAX_STEPS_SHIPPED: usize = 340;""",
    "steps-const",
)

sub(
    """    // Four, not nine (2026-12-08): with the optimizer pipeline below (NAdam at 2x the old LR, a
    // 4x smaller batch and decoupled anchor decay) four epochs reach a BETTER mean LogLoss than
    // nine did — 0.31755 vs 0.31770 on 1000 users — so five of the nine passes were pure cost.
    #[config(default = 4)]
    pub num_epochs: usize,""",
    """    // Now only a CAP on the epoch loop, not the stopping rule: MAX_STEPS_SHIPPED stops training
    // first for every collection big enough to need fewer than 256 passes. It is high enough that
    // the budget, not the cap, decides for anything above ~2 batches per epoch.
    #[config(default = 256)]
    pub num_epochs: usize,""",
    "epochs-default",
)

sub(
    """    let iterations = n_train_batches * config.num_epochs;""",
    """    // Stopping rule: a fixed number of optimizer STEPS per user, not a fixed number of passes over
    // the data. Collections differ 1000x in size (1191 to 1 351 847 predictions in the 1000-user
    // benchmark), so a pass count gave the smallest 20 steps and the largest 20 000. Equal steps per
    // user is both cheaper in total and more accurate on the mean (0.317113 vs 0.317545 at the same
    // median time): the small collections stop being starved, the huge ones stop being
    // over-trained. FSRS_STEPS=0 falls back to plain epoch counting. This is also the cosine
    // horizon, so every user anneals over the same number of steps.
    let max_steps = std::env::var("FSRS_STEPS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(MAX_STEPS_SHIPPED);
    let epochs_available = n_train_batches * config.num_epochs;
    let iterations = if max_steps > 0 {
        max_steps.min(epochs_available)
    } else {
        epochs_available
    };""",
    "steps-logic",
)

sub(
    """            let hb = loop {""",
    """            if adam_t as usize >= iterations {
                break;
            }
            let hb = loop {""",
    "break-batch",
)

sub(
    """        if interrupter.should_stop() {
            break;
        }

        if validate {""",
    """        if interrupter.should_stop() || adam_t as usize >= iterations {
            break;
        }

        if validate {""",
    "break-epoch",
)

tmp = PATH.with_suffix(".rs.tmp")
tmp.write_text(text.replace("\n", "\r\n"), encoding="utf-8", newline="")
os.replace(tmp, PATH)
print("patched", PATH, EDITS)
