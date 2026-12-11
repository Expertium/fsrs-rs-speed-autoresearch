"""Final comment pass: name the shipped point (batch 192, 400 steps) in the two doc comments."""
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
    """/// Shipped optimizer-step budget per user. 340 is the fastest point on the 1000-user frontier whose
/// mean LogLoss still beats the 9-epoch champion's (0.317479 vs 0.317705); 320 costs 5% less time
/// and gives 0.317602, 400 costs 13% more and gives 0.317113. FSRS_STEPS=0 restores pure epoch
/// counting.""",
    """/// Shipped optimizer-step budget per user. On the 1000-user frontier every point below still beats
/// the 9-epoch champion's mean LogLoss (0.317705): 400 steps x 192 cards ships (0.317581 at
/// x2.28 paired), 340 x 256 is 4% slower with a lower loss (0.317479), 400 x 256 gives 0.317113 at
/// x2.17, and 320 x 256 gives 0.317602 at x2.34 but is only 1.5e-4 from the gate.
/// FSRS_STEPS=0 restores pure epoch counting.""",
    "steps-const",
)

sub(
    """    // 256, not 512: at a fixed four-epoch budget the smaller batch buys twice the updates for
    // ~0.2 ms of extra per-batch overhead, and that is worth -8e-4 mean LogLoss.""",
    """    // 192, not the historical 512. With a step budget the batch size is mostly a cost knob (cost
    // ~ steps x batch), and 192 x 400 is the cheapest point that still reaches the champion's mean
    // LogLoss. Smaller is cheaper still but noisier per step: 128 x 400 is 13% faster and 5e-4
    // worse, and 64 x 800 does not catch up either.""",
    "batch-comment",
)

tmp = PATH.with_suffix(".rs.tmp")
tmp.write_text(text.replace("\n", "\r\n"), encoding="utf-8", newline="")
os.replace(tmp, PATH)
print("patched", EDITS)
