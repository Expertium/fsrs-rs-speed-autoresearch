"""Round-5 follow-ups: the one-core context in DETAILS.md, a README paragraph, and the project note."""
import io

REPO = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch"


def patch(path, anchor, replacement, name, newline="\r\n"):
    text = io.open(path, "r", encoding="utf-8", newline="").read()
    a = anchor.replace("\n", newline)
    assert text.count(a) == 1, (name, text.count(a))
    text = text.replace(a, replacement.replace("\n", newline))
    io.open(path, "w", encoding="utf-8", newline="").write(text)
    print("ok", name)


# 1. DETAILS: the round-3 one-core finding is what bounds these two changes.
patch(
    REPO + r"\DETAILS.md",
    """**Cumulative vs round 4: x1.013 median, x1.085 mean;""",
    """The two threads sit on the two SMT siblings of ONE physical core (round 3: 1 thread 6.01 ms vs 2
threads 5.36 ms per user, so the second thread adds ~12%), which is why the layout cannot be hidden
by moving it between threads, and why its instruction count pays ~1:1.

**Cumulative vs round 4: x1.013 median, x1.085 mean;""",
    "one-core context",
)

# 2. README: a round-5 paragraph after the round-4 one.
patch(
    REPO + r"\README.md",
    """**Portability.**""",
    """**Round 5 (2026-12-09): the batch layout, bit-for-bit.** Same optimizer, same kernel, same
weights to the last digit: the one-time per-user setup was cut instead. A collection with more
batches than optimizer steps no longer lays out the batches the 400-step budget never reaches (the
biggest 1000-user collection goes 63.2 -> 9.8 ms alone), and the main thread now builds the batch it
would otherwise wait for, since the helper thread is slower per batch than the main thread is per
step. Paired, 1000 users: **median x1.013 reaching x2.31 cumulative over the round-3 champion, mean
x1.085 reaching x3.69**, mean LogLoss unchanged at 0.31758135.

**Portability.**""",
    "README round 5",
    newline="\n",
)
