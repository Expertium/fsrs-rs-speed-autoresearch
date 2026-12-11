"""Round-6: one walk per card through the batch layout (arena path) instead of two, with running
offsets, and a zeroed weight array instead of a -0.0 fill.

Per slot the old code did: a delta store, a rating store with a fresh `t * bsz + c` multiply, then a
second pass over the same rows re-reading reviews[t].rating and a bounds check, loading the weight
slot and comparing its bits. The arena already stores each card's scored steps in ascending t, so one
ascending walk can write all three arrays: the rating is already in hand, the offsets only add, and
the step pointer advances at most once per row. Bit-for-bit: +0.0 is the "no prediction" value the
kernel reads as |swt| = 0, and two steps on one row keep the last one's weight, as before.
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
    """        // Signed weights (analytic::signed_weight): their sign bits are the labels.
        let mut wts = vec![-0.0f32; seq * bsz];""",
    """        // Signed weights (analytic::signed_weight): their sign bits are the labels. A padded lane
        // keeps +0.0, which the kernel reads as |swt| = 0, so the allocation can be plain zeroed
        // memory (no fill pass) and "bits == 0" marks a row that is not a scored prediction.
        let mut wts = vec![0.0f32; seq * bsz];""",
    "wts zero init",
)

sub(
    """        for (c, &ci) in batch.iter().enumerate() {
            let card = &self.cards[ci];
            let reviews = src.card_reviews(card);
            for (t, r) in reviews.iter().enumerate() {
                th[t * bsz + c] = r.delta_t.max(0.0);
                rh[t * bsz + c] = r.rating as f32;
            }
            // The card's steps, last item first. Two items of one card with the same step (not in
            // real data) share one slot: the later item's weight stays, as in input order. Only the
            // arena has spans; the prefix-items path walks `link` and has none.
            let span = match src {
                PlanSource::Arena(_) => (self.step_offsets[2 * ci], self.step_offsets[2 * ci + 1]),
                PlanSource::Items(_) => (0, 0),
            };
            for (t, idx) in src.steps(card, &self.link, span) {
                let slot = &mut wts[t * bsz + c];
                if slot.to_bits() == (-0.0f32).to_bits() {
                    let label = if reviews[t].rating == 1 { 0.0 } else { 1.0 };
                    *slot = crate::analytic::signed_weight(weight(idx, length), label);
                }
            }
            predictions += card.n_preds as usize;
        }""",
    """        for (c, &ci) in batch.iter().enumerate() {
            let card = &self.cards[ci];
            let reviews = src.card_reviews(card);
            let mut o = c;
            match src {
                // The arena's steps are stored card-grouped and ascending in t, so the delta/rating
                // write and the weight write are ONE walk over the card's rows: no second pass, no
                // per-slot index multiply, no re-read of the rating. Two steps on one row (not in
                // real data) keep the LAST one's weight, as input order did.
                PlanSource::Arena(arena) => {
                    let (lo, hi) = (
                        self.step_offsets[2 * ci] as usize,
                        self.step_offsets[2 * ci + 1] as usize,
                    );
                    let mut p = lo;
                    for (t, r) in reviews.iter().enumerate() {
                        th[o] = r.delta_t.max(0.0);
                        rh[o] = r.rating as f32;
                        let mut rank = usize::MAX;
                        while p < hi && arena.step_t[p] as usize <= t {
                            if arena.step_t[p] as usize == t {
                                rank = arena.step_rank[p] as usize;
                            }
                            p += 1;
                        }
                        if rank != usize::MAX {
                            let label = if r.rating == 1 { 0.0 } else { 1.0 };
                            wts[o] = crate::analytic::signed_weight(weight(rank, length), label);
                        }
                        o += bsz;
                    }
                }
                // The prefix-items path walks a `link` chain (last item first) and has no spans.
                PlanSource::Items(_) => {
                    for r in reviews {
                        th[o] = r.delta_t.max(0.0);
                        rh[o] = r.rating as f32;
                        o += bsz;
                    }
                    for (t, idx) in src.steps(card, &self.link, (0, 0)) {
                        let slot = &mut wts[t * bsz + c];
                        if slot.to_bits() == 0 {
                            let label = if reviews[t].rating == 1 { 0.0 } else { 1.0 };
                            *slot = crate::analytic::signed_weight(weight(idx, length), label);
                        }
                    }
                }
            }
            predictions += card.n_preds as usize;
        }""",
    "fused arena layout",
)

io.open(P, "w", encoding="utf-8", newline="").write(text)
print("written")
