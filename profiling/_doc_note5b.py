"""Fix two lines in the round-5 note (typo + an overstated lever)."""
import io

P = r"C:\Users\Andrew\notes\fsrs-speed-round4.md"
text = io.open(P, "r", encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in text else "\n"


def sub(anchor, replacement, name):
    global text
    a = anchor.replace("\n", nl)
    assert text.count(a) == 1, (name, text.count(a))
    text = text.replace(a, replacement.replace("\n", nl))
    print("ok", name)


sub(
    """- Lahy diagnostic weights (table-driven recency weight instead of the f64 pow): 2% of the layout, not
  the 30% the pow's cycle count suggested.""",
    """- A table-driven recency weight instead of the f64 `pow_11_25` (a 4096-entry lerp table, error
  ~2e-7): 2% of the layout, not the 30% the pow's cycle count suggested. Not worth it.""",
    "typo fix",
)
sub(
    """(b) dropping the per-card row 0 (the kernel's structural (L-1)/L
waste) which needs the init formulas' vector-Jacobian product in the kernel,""",
    """(b) the per-card row 0 that scores no prediction, which needs the
init formulas' vector-Jacobian product inside the kernel and saves only its recurrence part (maybe
half a row per card, not the whole 1/L),""",
    "row-0 caveat",
)
io.open(P, "w", encoding="utf-8", newline="").write(text)
print("written")
