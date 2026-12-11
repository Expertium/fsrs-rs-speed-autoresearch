"""Instrumentation for the round-4 investigation of the ONE-TIME batch layout:
  * FSRS_PROFILE now also prints plan= (main thread, plan build), lead_ms= (first batches laid out
    on the main thread) and layout_ms= + batches= (the helper thread's bulk layout).
  * FSRS_WFAST=1 routes the recency weight through a 4096-entry lerp table instead of the f64
    x^11.25 pow, to measure how much of the layout is that pow (max error ~2e-7, invisible to LL).
Both default off, so the shipped path stays bit-for-bit. Uncommitted experiment.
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


# --- 1. fast recency weight --------------------------------------------------------------
sub(
    """        None => match idx as f32 / length {
            x if x <= 0.17 => 0.0667,
            x => 0.0667 + 0.9333 * pow_11_25(x),
        },""",
    """        None => {
            let x = idx as f32 / length;
            if x <= 0.17 {
                0.0667
            } else if fast {
                recency_weight_fast(x)
            } else {
                0.0667 + 0.9333 * pow_11_25(x)
            }
        }""",
    "fast-weight arm",
)
sub(
    """    let tuned = (c0_env.is_some() || exp_env.is_some())
        .then(|| (c0_env.unwrap_or(0.0667), exp_env.unwrap_or(11.25)));""",
    """    let tuned = (c0_env.is_some() || exp_env.is_some())
        .then(|| (c0_env.unwrap_or(0.0667), exp_env.unwrap_or(11.25)));
    let fast = std::env::var_os("FSRS_WFAST").is_some();""",
    "fast flag",
)
sub(
    """fn pow_11_25(x: f32) -> f32 {""",
    """/// 4096-entry linear-interpolation table of the same weight curve (max error ~2e-7 relative):
/// the f64 pow below is ~25-30 cycles and runs once per PREFIX ITEM during the batch layout, which
/// is a large share of a mid-size user's total time. Built once per process, user-independent.
fn recency_weight_fast(x: f32) -> f32 {
    const N: usize = 4096;
    static TABLE: std::sync::OnceLock<[f32; N + 1]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0.0f32; N + 1];
        for (i, v) in t.iter_mut().enumerate() {
            *v = 0.0667 + 0.9333 * pow_11_25(i as f32 / N as f32);
        }
        t
    });
    let x = (x.clamp(0.0, 1.0) * N as f32).min(N as f32);
    let i = x as usize;
    if i >= N {
        return table[N];
    }
    let f = x - i as f32;
    table[i] + (table[i + 1] - table[i]) * f
}

fn pow_11_25(x: f32) -> f32 {""",
    "weight table",
)

# --- 2. layout timers --------------------------------------------------------------------
sub(
    """    fn helper(&self, planned: &Planned, first_order: &[usize], weight: impl Fn(usize, f32) -> f32) {
        let (plan, src) = planned.lock().unwrap().take().expect("the plan");
        for &b in first_order {
            let _ = self.host[b].set(plan.layout(&src, b, &weight));
        }""",
    """    fn helper(&self, planned: &Planned, first_order: &[usize], weight: impl Fn(usize, f32) -> f32) {
        let (plan, src) = planned.lock().unwrap().take().expect("the plan");
        let t_layout = std::time::Instant::now();
        let n_layout = first_order.len();
        for &b in first_order {
            let _ = self.host[b].set(plan.layout(&src, b, &weight));
        }
        if std::env::var_os("FSRS_PROFILE").is_some() {
            eprintln!(
                "PROFILE layout_ms={:.4} batches={}",
                t_layout.elapsed().as_secs_f64() * 1000.0,
                n_layout
            );
        }""",
    "helper layout timer",
)
sub(
    """        for &b in &first_order[..lead] {
            let _ = train_host[b].set(plan.layout(src, b, &weight));
        }""",
    """        let t_lead = std::time::Instant::now();
        for &b in &first_order[..lead] {
            let _ = train_host[b].set(plan.layout(src, b, &weight));
        }
        if std::env::var_os("FSRS_PROFILE").is_some() {
            eprintln!("PROFILE lead_ms={:.4}", t_lead.elapsed().as_secs_f64() * 1000.0);
        }""",
    "lead layout timer",
)

# --- 3. plan timer -----------------------------------------------------------------------
sub(
    """    let (batches, total_size) = match (card_arena, train_card_ids) {""",
    """    let t_plan = std::time::Instant::now();
    let (batches, total_size) = match (card_arena, train_card_ids) {""",
    "plan timer start",
)
sub(
    """            let mut weighted_train_set = recency_weighted_fsrs_items_tuned(train_set);
            weighted_train_set.retain(|item| item.item.reviews.len() <= config.max_seq_len);
            let total_size = weighted_train_set.len();
            (TrainBatches::Built(build_host_batches(weighted_train_set, config.batch_size)), total_size)
        }
    };""",
    """            let mut weighted_train_set = recency_weighted_fsrs_items_tuned(train_set);
            weighted_train_set.retain(|item| item.item.reviews.len() <= config.max_seq_len);
            let total_size = weighted_train_set.len();
            (TrainBatches::Built(build_host_batches(weighted_train_set, config.batch_size)), total_size)
        }
    };
    if std::env::var_os("FSRS_PROFILE").is_some() {
        eprintln!("PROFILE plan_ms={:.4}", t_plan.elapsed().as_secs_f64() * 1000.0);
    }""",
    "plan timer end",
)

io.open(P, "w", encoding="utf-8", newline="").write(text)
crlf = text.count("\r\n")
print(f"written: CRLF {crlf}, bare LF {text.count(chr(10)) - crlf}")
