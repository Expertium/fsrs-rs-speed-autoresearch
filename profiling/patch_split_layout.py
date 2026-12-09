"""Round-5 speedup #1: split the one-time batch layout across both threads, and never lay out a
batch the step budget will not reach.

Measured (users 597 = 74 879 predictions, 743 = 30 974):
  * the layout is ~1.0-1.3 ms of ONE thread's time for a mid-size user, and repeating it
    (FSRS_LREP) adds its full cost to the total => it is serialized against the training: the
    main thread starves on every batch the helper has not laid out yet, and while the helper lays
    out it cannot help with gradients.
  * so the two threads should split it. n_batches before training, the rest on the helper:
    wall = layout/2 + kernel/2, which is the 2-thread optimum, whichever way the split falls.
  * a collection with more batches than steps (every user above ~77k predictions) was laying out
    batches that the step budget never reaches: truncate the layout list to `iterations`.
Both changes are bit-for-bit: the batches, their contents and their order are unchanged.
"""
import io
import sys

P = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\fsrs-rs\src\training.rs"
text = io.open(P, "r", encoding="utf-8", newline="").read()
assert "\r\n" in text


def sub(anchor, replacement, name):
    global text
    a = anchor.replace("\n", "\r\n")
    n = text.count(a)
    if n != 1:
        print(f"FAIL {name}: found {n} occurrences")
        sys.exit(1)
    text = text.replace(a, replacement.replace("\n", "\r\n"))
    print(f"ok {name}")


sub(
    """    let mut first_order: Vec<usize> = (0..n_train_batches).collect();
    first_order.shuffle(&mut shuffle_rng.clone());""",
    """    let mut first_order: Vec<usize> = (0..n_train_batches).collect();
    first_order.shuffle(&mut shuffle_rng.clone());
    // Only the first `iterations` batches of the epoch-1 order are ever reached (the step budget
    // stops training earlier), so a collection with more batches than steps would lay out the tail
    // for nothing. The 1000-user benchmark reaches 10x more batches than steps on its biggest users.
    first_order.truncate(iterations.min(first_order.len()));""",
    "layout truncation",
)

sub(
    """    if let Some(planned) = &planned {
        // The first batches are laid out here, after the spawn: the helper thread takes ~0.1 ms to
        // start.
        let weight = recency_weight_tuned();
        let lead = first_order.len().min(2);
        let guard = planned.lock().unwrap();
        let (shared, rest) = (&shared, &first_order[lead..]);
        scope.spawn(move || shared.helper(planned, rest, weight));
        let (plan, src) = guard.as_ref().expect("the plan");
        for &b in &first_order[..lead] {
            let _ = train_host[b].set(plan.layout(src, b, &weight));
        }
        drop(guard);
    }""",
    """    if let Some(planned) = &planned {
        // The layout is split in half: the main thread builds the batches it trains on first, the
        // helper the rest, so one thread's layout work is not added to the other's training (see
        // the note on TrainBatches). Half and half is the optimum: the wall is
        // max(p*layout + kernel/2) over the two threads, minimised at p = 1/2. The spawn comes
        // first (it blocks on the plan lock, so the helper thread's ~0.1 ms start overlaps this
        // thread's share).
        let weight = recency_weight_tuned();
        let mid = first_order.len() / 2;
        let guard = planned.lock().unwrap();
        let (shared, rest) = (&shared, &first_order[mid..]);
        scope.spawn(move || shared.helper(planned, rest, weight));
        let (plan, src) = guard.as_ref().expect("the plan");
        let t_layout = std::time::Instant::now();
        for &b in &first_order[..mid] {
            let _ = train_host[b].set(plan.layout(src, b, &weight));
        }
        if std::env::var_os("FSRS_PROFILE").is_some() {
            eprintln!("PROFILE layout_main_ms={:.4}", t_layout.elapsed().as_secs_f64() * 1000.0);
        }
        drop(guard);
    }""",
    "split layout",
)

sub(
    """        let (plan, src) = planned.lock().unwrap().take().expect("the plan");
        for &b in first_order {
            let _ = self.host[b].set(plan.layout(&src, b, &weight));
        }""",
    """        let (plan, src) = planned.lock().unwrap().take().expect("the plan");
        let t_layout = std::time::Instant::now();
        let n_layout = first_order.len();
        for &b in first_order {
            let _ = self.host[b].set(plan.layout(&src, b, &weight));
        }
        if std::env::var_os("FSRS_PROFILE").is_some() {
            eprintln!(
                "PROFILE layout_helper_ms={:.4} batches={}",
                t_layout.elapsed().as_secs_f64() * 1000.0,
                n_layout
            );
        }""",
    "helper layout timer",
)

io.open(P, "w", encoding="utf-8", newline="").write(text)
crlf = text.count("\r\n")
print(f"written: CRLF {crlf}, bare LF {text.count(chr(10)) - crlf}")
