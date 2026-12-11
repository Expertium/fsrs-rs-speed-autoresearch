"""Revert the half/half layout split from patch_split_layout.py (measured: it made mid-size users
7-9% SLOWER, because their layout was already hidden under the training, so the main thread's half
became serial work). Keep the first_order truncation, which is the real win (user 532: 63 -> 11 ms)."""
import io
import sys

P = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\fsrs-rs\src\training.rs"
text = io.open(P, "r", encoding="utf-8", newline="").read()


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
    """    if let Some(planned) = &planned {
        // The first batches are laid out here, after the spawn: the helper thread takes ~0.1 ms to
        // start. (Splitting this half/half across both threads was measured 7-9% SLOWER on
        // mid-size users: their layout already hides under the training, so the main thread's
        // share is pure added serial time. It only pays off if the helper cannot keep up.)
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
    "un-split layout",
)

io.open(P, "w", encoding="utf-8", newline="").write(text)
print("written")
