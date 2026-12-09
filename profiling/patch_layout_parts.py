"""Attribute the per-batch LAYOUT cost: FSRS_LSKIP1 skips the delta_t/rating write loop, FSRS_LSKIP2
skips the per-prediction weight loop (the f64 pow), FSRS_LREP=k repeats each layout k times before
storing it (so a clean per-layout cost can be read off layout_ms/k without the training noise).
Diagnostic only; the data written under a skip flag is garbage, so only layout_ms is meaningful.
Applied on top of patch_layout_probe.py."""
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
    """        for (c, &ci) in batch.iter().enumerate() {
            let card = &self.cards[ci];
            let reviews = src.card_reviews(card);
            for (t, r) in reviews.iter().enumerate() {
                th[t * bsz + c] = r.delta_t.max(0.0);
                rh[t * bsz + c] = r.rating as f32;
            }""",
    """        let skip1 = std::env::var_os("FSRS_LSKIP1").is_some();
        let skip2 = std::env::var_os("FSRS_LSKIP2").is_some();
        for (c, &ci) in batch.iter().enumerate() {
            let card = &self.cards[ci];
            let reviews = src.card_reviews(card);
            if !skip1 {
                for (t, r) in reviews.iter().enumerate() {
                    th[t * bsz + c] = r.delta_t.max(0.0);
                    rh[t * bsz + c] = r.rating as f32;
                }
            }""",
    "skip1",
)
sub(
    """            for (t, idx) in src.steps(card, &self.link, span) {
                let slot = &mut wts[t * bsz + c];
                if slot.to_bits() == (-0.0f32).to_bits() {""",
    """            for (t, idx) in src.steps(card, &self.link, span) {
                if skip2 {
                    continue;
                }
                let slot = &mut wts[t * bsz + c];
                if slot.to_bits() == (-0.0f32).to_bits() {""",
    "skip2",
)
# repeat knob: applied in the two layout call sites is messy; instead repeat inside layout() itself
# is wrong (it allocates fresh arrays each call). Use a wrapper: layout_repeat() -> run k times,
# keep the last. Insert as an inherent method right after `fn layout`.
sub(
    """    fn layout(&self, src: &PlanSource, b: usize, weight: &impl Fn(usize, f32) -> f32) -> BatchHost {
        let (first, end) = self.bounds[b];""",
    """    fn layout(&self, src: &PlanSource, b: usize, weight: &impl Fn(usize, f32) -> f32) -> BatchHost {
        let rep = std::env::var("FSRS_LREP")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
        let mut out = self.layout_once(src, b, weight);
        for _ in 1..rep {
            out = self.layout_once(src, b, weight);
        }
        out
    }

    fn layout_once(&self, src: &PlanSource, b: usize, weight: &impl Fn(usize, f32) -> f32) -> BatchHost {
        let (first, end) = self.bounds[b];""",
    "repeat wrapper",
)

io.open(P, "w", encoding="utf-8", newline="").write(text)
crlf = text.count("\r\n")
print(f"written: CRLF {crlf}, bare LF {text.count(chr(10)) - crlf}")
