"""Try the next frontier point: batch 192 with a 400-step budget (400 x 192 = 76 800 item-updates vs
340 x 256 = 87 040, so it is ~4% cheaper and its mean LogLoss is 1.0e-4 higher: 0.317581 vs 0.317479).
Both pass the gate; this decides which one ships."""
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


sub("pub(crate) const MAX_STEPS_SHIPPED: usize = 340;", "pub(crate) const MAX_STEPS_SHIPPED: usize = 400;", "steps")
sub(
    """    #[config(default = 256)]
    pub batch_size: usize,""",
    """    #[config(default = 192)]
    pub batch_size: usize,""",
    "batch",
)

tmp = PATH.with_suffix(".rs.tmp")
tmp.write_text(text.replace("\n", "\r\n"), encoding="utf-8", newline="")
os.replace(tmp, PATH)
print("patched", EDITS)
