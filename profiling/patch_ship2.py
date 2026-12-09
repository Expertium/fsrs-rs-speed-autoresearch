"""Bake the winning optimizer pipeline into the shipped defaults (2026-12-08, branch opt-pipeline).

Measured on the 1000-user set (profiling/ll_sweep.py; the reference is the 9-epoch shipped
champion's mean LogLoss 0.31770456 at 6.151 ms paired):

  config                         mean LL    median ms   note
  champion (9 ep, lr 0.0118)     0.317705      6.151    reference
  e4 b256 lr24 + decoupled decay 0.317554      2.8      shipped here

The wins, in the order they were found:
  1. NAdam (bias-corrected lookahead momentum) instead of plain Adam.
  2. A much higher LR (0.0118 -> 0.024) and 4 epochs instead of 9. The old LR was ~2x undertuned.
  3. Decoupled anchor decay (AdamW-style, applied to the weights) instead of the coupled L2 term
     (a gradient term): -1.6e-4 mean LogLoss at the same cost. With Adam's per-parameter 1/sqrt(v)
     normalization the coupled anchor pulls hardest on the parameters the data constrains least.

FSRS formulas are untouched: only the optimizer, its hyperparameters and the epoch count move.
Every knob stays overridable through the same FSRS_* env vars.
"""
import os
import sys
from pathlib import Path

PATH = Path(r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\fsrs-rs\src\training.rs")
text = PATH.read_text(encoding="utf-8")
if "\r\n" in text:
    text = text.replace("\r\n", "\n")

EDITS = []


def sub(old, new, label):
    global text
    n = text.count(old)
    if n != 1:
        sys.exit(f"FAIL {label}: found {n} occurrences")
    text = text.replace(old, new)
    EDITS.append(label)


sub(
    """pub(crate) const PENALTY_W_L2: f64 = 0.3333;""",
    """pub(crate) const PENALTY_W_L2: f64 = 0.3333;
/// Shipped anchor strength for the COUPLED anchor (a gradient term). 0 = off: at the shipped
/// four-epoch budget the decoupled decay below beats it by -1.6e-4 mean LogLoss, because Adam's
/// per-parameter 1/sqrt(v) normalization makes a coupled anchor pull hardest exactly on the
/// parameters the data constrains least. FSRS_L2 restores the old behaviour.
pub(crate) const PENALTY_W_L2_SHIPPED: f64 = 0.0;
/// Shipped DECOUPLED anchor decay (AdamW-style: applied to the weights, not the gradient), toward
/// the initial parameters, scaled per parameter by 1/sigma^2. 8e-4 is the middle of a flat optimum
/// (6e-4 / 8e-4 / 1e-3 differ by 3e-5 mean LogLoss); 3e-3 and 2.4e-3 are clearly worse.
pub(crate) const WD_SHIPPED: f64 = 0.0008;""",
    "anchor-consts",
)

sub(
    """const L2_PENALTY_WEIGHT: f64 = training_v7::PENALTY_W_L2;""",
    """const L2_PENALTY_WEIGHT: f64 = training_v7::PENALTY_W_L2_SHIPPED;""",
    "l2-alias",
)

sub(
    """    #[config(default = 9)]
    pub num_epochs: usize,""",
    """    // Four, not nine (2026-12-08): with the optimizer pipeline below (NAdam at 2x the old LR, a
    // 4x smaller batch and decoupled anchor decay) four epochs reach a BETTER mean LogLoss than
    // nine did — 0.317554 vs 0.317705 on 1000 users — so five of the nine passes were pure cost.
    #[config(default = 4)]
    pub num_epochs: usize,""",
    "epochs",
)

sub(
    """    #[config(default = 512)]
    pub batch_size: usize,""",
    """    // 256, not 512: at a fixed four-epoch budget the smaller batch buys twice the updates for
    // ~0.2 ms of extra per-batch overhead, and that is worth -8e-4 mean LogLoss.
    #[config(default = 256)]
    pub batch_size: usize,""",
    "batch",
)

sub(
    """    #[config(default = 0.0118)]
    pub learning_rate: f64,""",
    """    // 0.024, not 0.0118 (2026-12-08): the old value was ~2x undertuned — at nine epochs it was
    // still short of the loss 0.024 reaches in four. See the campaign log in DETAILS.md.
    #[config(default = 0.024)]
    pub learning_rate: f64,""",
    "lr",
)

sub(
    """    let beta2 = std::env::var("FSRS_BETA2")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .unwrap_or(ADAM_BETA2);""",
    """    let beta2 = std::env::var("FSRS_BETA2")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .unwrap_or(ADAM_BETA2);
    // NAdam's bias-corrected lookahead is the shipped default (worth -1.4e-4 at five epochs and
    // -5e-5 at four); FSRS_NESTEROV=0 restores plain Adam.
    let nesterov = std::env::var("FSRS_NESTEROV").map_or(true, |v| v.trim() != "0");""",
    "nesterov-default",
)

sub(
    """        .unwrap_or(L2_PENALTY_WEIGHT);
""",
    """        .unwrap_or(L2_PENALTY_WEIGHT);
    // TUNER decoupled-anchor override; FSRS_WD=0 disables the anchor entirely.
    let wd = std::env::var("FSRS_WD")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(training_v7::WD_SHIPPED);
    // Per-parameter decay vectors for the vectorized step below (padding lanes stay 0, so the
    // update leaves them alone): decay_k = wd / sigma^2, decay_init = the anchor's centre.
    let mut decay_init = [0.0f32; 40];
    let mut decay_k = [0.0f32; 40];
    for (i, (d, k)) in decay_init.iter_mut().zip(decay_k.iter_mut()).enumerate().take(34) {
        let sigma = training_v7::PARAMS_STDDEV[i] as f64;
        *d = init_w_vec[i];
        *k = (wd / (sigma * sigma)) as f32;
    }
""",
    "wd-knob",
)

sub(
    """            let mut manual_grad = l2_penalty(
                w_vec,
                &init_w_vec,
                real_batch_size,
                total_size,
                l2_weight,
                &training_v7::PARAMS_STDDEV,
            );""",
    """            // The coupled anchor is off in the shipped config (L2_PENALTY_WEIGHT = 0), so skip its
            // 34-parameter gradient entirely; FSRS_L2 turns it back on for the tuner.
            let mut manual_grad: [f32; 34] = if l2_weight == 0.0 {
                [0.0; 34]
            } else {
                l2_penalty(
                    w_vec,
                    &init_w_vec,
                    real_batch_size,
                    total_size,
                    l2_weight,
                    &training_v7::PARAMS_STDDEV,
                )
            };""",
    "l2-skip",
)

sub(
    """            let bc2 = 1.0f32 - beta2.powi(adam_t);
            let f1 = 1.0f32 - beta1;""",
    """            let bc2 = 1.0f32 - beta2.powi(adam_t);
            // NAdam: bias-correct the momentum with the NEXT step's denominator, so the update
            // leans on the gradient about to be seen as well as the one just used.
            let bc1_next = 1.0f32 - beta1.powi(adam_t + 1);
            let f1 = 1.0f32 - beta1;""",
    "nadam-bc",
)

sub(
    """                let m_hat = m / k(bc1);
                let v_hat = v / k(bc2);
                let w = ld(&wp) - k(lr_f32) * (m_hat / (v_hat.sqrt() + k(ADAM_EPS)));""",
    """                let m_hat = if nesterov {
                    m / k(bc1_next) * k(beta1) + g / k(bc1) * k(f1)
                } else {
                    m / k(bc1)
                };
                let v_hat = v / k(bc2);
                let w0 = ld(&wp);
                let w = w0
                    - k(lr_f32) * (m_hat / (v_hat.sqrt() + k(ADAM_EPS)))
                    - k(lr_f32) * ld(&decay_k) * (w0 - ld(&decay_init));""",
    "nadam-step",
)

tmp = PATH.with_suffix(".rs.tmp")
tmp.write_text(text.replace("\n", "\r\n"), encoding="utf-8", newline="")
os.replace(tmp, PATH)
print("patched", PATH, EDITS)
