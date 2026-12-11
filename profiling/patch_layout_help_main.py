"""Round-5 speedup #2: let the MAIN thread build the batch it is waiting for instead of spinning.

The helper thread builds the windowed batches in epoch-1 order while the main thread trains, so the
main thread is paced by the helper. Measured (FSRS_LREP doubling the layout work adds its full cost
to the total; splitting it half/half made mid-size users 7-9% slower): the layout is only ~50% hidden
and the helper is ~1.4x slower per batch (~4.4 us) than the main thread is per step (~3.2 us), so the
tail of the first pass is idle spin. Now both threads claim batches through an atomic state array:
the helper walks the epoch-1 order, the main thread builds the batch it needs when it is not ready.
Bit-for-bit: same batches, same contents, same order (layout is deterministic).
Note: the prefix-items (the non-arena path) are no longer moved to the idle-free slot, so they are
freed when train() returns instead of in the helper's spare time.
"""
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


# 1. shared state: the per-batch layout claim
sub(
    """    /// The prefix-items, once the helper has laid out every batch: freed a block at a time by a
    /// thread that would otherwise wait (see free_some).
    trash: Mutex<Vec<FSRSItem>>,
}""",
    """    /// The prefix-items, once the helper has laid out every batch: freed a block at a time by a
    /// thread that would otherwise wait (see free_some).
    trash: Mutex<Vec<FSRSItem>>,
    /// Per-batch layout claim: 0 = nobody has started it, 1 = in progress, 2 = built. BOTH threads
    /// build batches (the helper in epoch-1 order, the main thread just-in-time for the batch it is
    /// about to train on), so a claim keeps them from building the same batch twice.
    claimed: &'a [AtomicU8],
}""",
    "claimed field",
)

# 2. the plan is shared by reference, not moved into the helper
sub(
    """/// The windowed plan and its review source, handed from the main thread to the helper.
type Planned = Mutex<Option<(CardedPlan, PlanSource)>>;

""",
    "",
    "drop Planned alias",
)
sub(
    """    let planned: Option<Planned> = match batches {
        TrainBatches::Built(host) => {
            for (slot, hb) in train_host.iter().zip(host) {
                let _ = slot.set(hb);
            }
            None
        }
        TrainBatches::Planned(plan, src) => Some(Mutex::new(Some((plan, src)))),
    };""",
    """    let planned: Option<(CardedPlan, PlanSource)> = match batches {
        TrainBatches::Built(host) => {
            for (slot, hb) in train_host.iter().zip(host) {
                let _ = slot.set(hb);
            }
            None
        }
        TrainBatches::Planned(plan, src) => Some((plan, src)),
    };
    let claimed: Vec<AtomicU8> = (0..n_train_batches).map(|_| AtomicU8::new(0)).collect();""",
    "planned by value",
)
sub(
    """        ready: (0..max_bsz / 8).map(|_| AtomicU32::new(0)).collect(),
        trash: Mutex::new(Vec::new()),
    };""",
    """        ready: (0..max_bsz / 8).map(|_| AtomicU32::new(0)).collect(),
        trash: Mutex::new(Vec::new()),
        claimed: &claimed,
    };""",
    "claimed init",
)

# 3. helper: borrow the plan/source, claim each batch before building it
sub(
    """    fn helper(&self, planned: &Planned, first_order: &[usize], weight: impl Fn(usize, f32) -> f32) {
        let (plan, src) = planned.lock().unwrap().take().expect("the plan");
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
        }
        match src {
            // Hand the prefix-items to the trash so a waiting thread can free them in its idle time.
            PlanSource::Items(items) => *self.trash.lock().unwrap() = items,
            // The arena is a handful of large buffers: one free each, right here.
            PlanSource::Arena(_) => {}
        }""",
    """    fn helper(
        &self,
        plan: &CardedPlan,
        src: &PlanSource,
        first_order: &[usize],
        weight: impl Fn(usize, f32) -> f32,
    ) {
        let t_layout = std::time::Instant::now();
        let mut n_layout = 0usize;
        for &b in first_order {
            if self.claimed[b].compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                let _ = self.host[b].set(plan.layout(src, b, &weight));
                self.claimed[b].store(2, Ordering::Release);
                n_layout += 1;
            }
        }
        if std::env::var_os("FSRS_PROFILE").is_some() {
            eprintln!(
                "PROFILE layout_helper_ms={:.4} batches={}",
                t_layout.elapsed().as_secs_f64() * 1000.0,
                n_layout
            );
        }""",
    "helper signature",
)

# 4. spawn helper with references; main thread lays out the lead batches
sub(
    """    std::thread::scope(|scope| {
    if let Some(planned) = &planned {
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
    """    let weight = recency_weight_tuned();
    std::thread::scope(|scope| {
    if let Some((plan, src)) = &planned {
        // The first batches are laid out here, after the spawn: the helper thread takes ~0.1 ms to
        // start. The rest is the helper's, except that the main thread builds (instead of waiting
        // on) any batch the helper has not reached yet -- see the wait loop below.
        let lead = first_order.len().min(2);
        for &b in &first_order[..lead] {
            claimed[b].store(1, Ordering::Relaxed);
            let _ = train_host[b].set(plan.layout(src, b, &weight));
            claimed[b].store(2, Ordering::Release);
        }
        let (shared, rest) = (&shared, &first_order[lead..]);
        scope.spawn(move || shared.helper(plan, src, rest, weight));
    }""",
    "spawn with refs",
)

# 5. wait loop: build the batch myself rather than spin
sub(
    """            let hb = loop {
                match train_host[bi].get() {
                    Some(hb) => break hb,
                    None => std::hint::spin_loop(),
                }
            };""",
    """            let hb = loop {
                match train_host[bi].get() {
                    Some(hb) => break hb,
                    // Not built yet: build it here rather than spin. The helper is ~1.4x slower per
                    // batch than this thread is per step, so in the first pass it falls behind and
                    // this thread would idle. `claimed` makes the two threads take different
                    // batches, so no layout is ever done twice.
                    None => {
                        if claimed[bi]
                            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                        {
                            if let Some((plan, src)) = &planned {
                                let _ = train_host[bi].set(plan.layout(src, bi, &weight));
                            }
                            claimed[bi].store(2, Ordering::Release);
                        } else {
                            std::hint::spin_loop();
                        }
                    }
                }
            };""",
    "wait loop builds",
)

io.open(P, "w", encoding="utf-8", newline="").write(text)
print("written")
