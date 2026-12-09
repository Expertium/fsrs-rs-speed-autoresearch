"""Record the fused layout: DETAILS.md round-5 section + the project note's 'what is left' line."""
import io

D = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\DETAILS.md"
N = r"C:\Users\Andrew\notes\fsrs-speed-round4.md"


def patch(path, anchor, replacement, name):
    text = io.open(path, "r", encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in text else "\n"
    a = anchor.replace("\n", nl)
    assert text.count(a) == 1, (name, text.count(a))
    text = text.replace(a, replacement.replace("\n", nl))
    io.open(path, "w", encoding="utf-8", newline="").write(text)
    print("ok", name)


patch(
    D,
    """**Harnesses added:** `profiling/ab_time.py`""",
    """**One walk per card through the layout (bit-for-bit, x1.0015 median).** The arena stores a
card's scored steps ascending in `t`, so the delta/rating write and the weight write became one
ascending walk: no second pass, no per-slot index multiply, no re-read of the rating, and the weight
array comes from plain zeroed memory (a padded lane's +0.0 reads as `|swt| = 0`) instead of a `-0.0`
fill. The layout pass itself went **0.50 -> 0.32 ms** (user 743) and **1.27 -> 0.85 ms** (user 597)
per layout with `FSRS_LREP=5` (the same data laid out 5 times, so the training is untouched) - a
1.5x. End to end on 1000 users it is worth only **x1.0015 median, x1.0046 mean**: the layout is
almost entirely hidden behind the kernel on the other SMT thread. Kept because it is strictly less
work and bit-for-bit (parameters identical on 11 users including the largest). Record:
`result/optpipe8-paired-1000u.json`. Lesson: the earlier "a 2x-faster layout is worth ~25%" was an
inference from the exposed half of the layout, and it was wrong by more than 10x.

**Harnesses added:** `profiling/ab_time.py`""",
    "DETAILS fused layout",
)

patch(
    N,
    """The honest remaining levers are (a) the layout's instruction count (a 2x-faster layout
is worth ~25% on the median), (b) the per-card row 0""",
    """The honest remaining levers are (a) the plan build and the per-user setup, (b) the per-card row 0""",
    "note levers",
)

patch(
    N,
    """### What is left""",
    """### Fused layout (2026-12-09, second commit): measured, and the 25% estimate was wrong

One ascending walk per card instead of two (the arena's steps are already ascending in `t`) plus a
zeroed weight array instead of a `-0.0` fill. The layout pass itself: 0.50 -> 0.32 ms (user 743),
1.27 -> 0.85 ms (user 597), i.e. 1.5x, measured with `FSRS_LREP=5` (`profiling/patch_lrep_only.py`
re-applies the knob; identical data, so the training is untouched). End to end, paired on 1000 users:
**median x1.0015, mean x1.0046** (`result/optpipe8-paired-1000u.json`). So the layout was ~fully
hidden behind the kernel on the sibling thread, and my "2x layout = 25% of the median" estimate was
too optimistic by more than 10x: the exposed share is not half, it is nearly none once the layout
loop is cheaper. Kept (strictly less work, parameters identical on 11 users including the largest).

### What is left""",
    "note fused layout",
)
