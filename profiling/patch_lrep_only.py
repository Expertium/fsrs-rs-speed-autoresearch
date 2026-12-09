"""LREP-only diagnostic knob (layout repeated k times, keeping the last result: identical data, so
the training is untouched) for the fused-layout build."""
import io
import sys

P = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\fsrs-rs\src\training.rs"
text = io.open(P, "r", encoding="utf-8", newline="").read()


def sub(anchor, replacement, name):
    global text
    a = anchor.replace("\n", "\r\n")
    n = text.count(a)
    if n != 1:
        print(f"FAIL {name}: found {n}")
        sys.exit(1)
    text = text.replace(a, replacement.replace("\n", "\r\n"))
    print("ok", name)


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
    "LREP wrapper",
)
io.open(P, "w", encoding="utf-8", newline="").write(text)
print("written")
