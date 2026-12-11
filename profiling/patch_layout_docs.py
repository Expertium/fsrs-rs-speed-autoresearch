"""Doc comments for the layout-sharing change (no code change)."""
import io

P = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\fsrs-rs\src\training.rs"
text = io.open(P, "r", encoding="utf-8", newline="").read()


def sub(anchor, replacement, name):
    global text
    a = anchor.replace("\n", "\r\n")
    assert text.count(a) == 1, (name, text.count(a))
    text = text.replace(a, replacement.replace("\n", "\r\n"))
    print("ok", name)


sub(
    """    /// The second thread: lay out the windowed batches in the order training first uses them, free
    /// the prefix-items, then help with every published job. It takes the plan and the items once
    /// the main thread has laid out its lead batches (it holds the lock until then).""",
    """    /// The second thread: lay out the windowed batches in the order training first uses them
    /// (skipping any the main thread claimed and built itself), then help with every published
    /// job. The plan and its review source stay owned by train(), so both threads borrow them.""",
    "helper doc",
)
sub(
    """/// train()'s batches: already laid out (plain path), or a windowed plan that train()'s second
/// thread lays out (it owns the prefix-items and frees them afterwards).""",
    """/// train()'s batches: already laid out (plain path), or a windowed plan whose batches train()'s
/// two threads lay out as they are needed.""",
    "TrainBatches doc",
)
io.open(P, "w", encoding="utf-8", newline="").write(text)
print("written")
