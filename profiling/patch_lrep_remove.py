"""Remove the LREP diagnostic wrapper (it costs an env lookup per layout in the shipped path)."""
import io
import sys

P = r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\fsrs-rs\src\training.rs"
text = io.open(P, "r", encoding="utf-8", newline="").read()

a = """    fn layout(&self, src: &PlanSource, b: usize, weight: &impl Fn(usize, f32) -> f32) -> BatchHost {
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
        let (first, end) = self.bounds[b];""".replace("\n", "\r\n")
b = """    fn layout(&self, src: &PlanSource, b: usize, weight: &impl Fn(usize, f32) -> f32) -> BatchHost {
        let (first, end) = self.bounds[b];""".replace("\n", "\r\n")
assert text.count(a) == 1, text.count(a)
text = text.replace(a, b)
io.open(P, "w", encoding="utf-8", newline="").write(text)
print("removed LREP wrapper")
