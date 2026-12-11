"""EXPERIMENTAL: a step budget instead of a fixed epoch count (FSRS_STEPS, default off).

Every user gets the same number of optimizer steps, so a user with 1191 reviews (5 batches/epoch)
no longer trains for 20 steps while a user with 1.3M reviews trains for 20 000. The cosine horizon
is the true step count either way. Default (no FSRS_STEPS) keeps the epoch path bit-for-bit.

Pair with a large FSRS_N_EPOCHS: the budget is what stops training, the epoch count is just a cap.
"""
import os
import sys
from pathlib import Path

PATH = Path(r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\fsrs-rs\src\training.rs")
text = PATH.read_text(encoding="utf-8")
if "\r\n" in text:
    text = text.replace("\r\n", "\n")

DONE = []


def sub(old, new, label):
    global text
    n = text.count(old)
    if n != 1:
        sys.exit(f"FAIL {label}: found {n} occurrences")
    text = text.replace(old, new)
    DONE.append(label)


sub(
    """    let iterations = n_train_batches * config.num_epochs;""",
    """    // EXPERIMENTAL (2026-12-08): FSRS_STEPS caps the optimizer steps per user, so a small
    // collection is not left with 20 steps while a huge one gets 20 000. Absent => the epoch path.
    let step_budget = std::env::var("FSRS_STEPS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0);
    let iterations = match step_budget {
        Some(n) => n.min(n_train_batches * config.num_epochs),
        None => n_train_batches * config.num_epochs,
    };""",
    "budget-read",
)

sub(
    """            let hb = loop {""",
    """            if step_budget.is_some_and(|n| adam_t as usize >= n) {
                break;
            }
            let hb = loop {""",
    "budget-break-batch",
)

sub(
    """        if interrupter.should_stop() {
            break;
        }

        if validate {""",
    """        if interrupter.should_stop() || step_budget.is_some_and(|n| adam_t as usize >= n) {
            break;
        }

        if validate {""",
    "budget-break-epoch",
)

tmp = PATH.with_suffix(".rs.tmp")
tmp.write_text(text.replace("\n", "\r\n"), encoding="utf-8", newline="")
os.replace(tmp, PATH)
print("patched", PATH, DONE)
