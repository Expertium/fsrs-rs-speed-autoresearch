"""Add three EXPERIMENTAL optimizer knobs to training.rs (all default off => shipped path unchanged).

- FSRS_AMS=1     AMSGrad: the second-moment estimate used in the denominator is a running max, so a
                 late large gradient cannot be washed out by earlier small ones.
- FSRS_WD=<x>    Decoupled (AdamW-style) anchor decay toward the init instead of the coupled L2 term
                 that goes into the gradient. Compare against FSRS_L2=0.
- FSRS_WARM=<f>  Linear LR warmup over the first f * total_steps steps (cosine still ends at 0).

Idempotent: re-running after a successful apply fails loudly on the first sub() (0 occurrences).
"""
import os
import sys
from pathlib import Path

PATH = Path(r"C:\Users\Andrew\fsrs-rs-speed-autoresearch\fsrs-rs\src\training.rs")
text = PATH.read_text(encoding="utf-8")
if "\r\n" in text:
    text = text.replace("\r\n", "\n")

DONE = []


def sub(old, new, label):
    global text
    n = text.count(old)
    if n != 1:
        sys.exit(f"FAIL {label}: found {n} occurrences")
    text = text.replace(old, new)
    DONE.append(label)


sub(
    """        .unwrap_or(L2_PENALTY_WEIGHT);
""",
    """        .unwrap_or(L2_PENALTY_WEIGHT);
    // EXPERIMENTAL (2026-12-08 optimizer-pipeline campaign). All default off, so the shipped path is
    // bit-for-bit unchanged.
    let amsgrad = std::env::var("FSRS_AMS").map_or(false, |v| v.trim() != "0");
    let wd = std::env::var("FSRS_WD")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(0.0);
    let warm_steps = std::env::var("FSRS_WARM")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map_or(0i64, |f| (iterations as f64 * f) as i64);
    let mut vmax = [0.0f32; 40]; // AMSGrad's running max of v_hat
""",
    "knob-reads",
)

sub(
    """            let lr = LrScheduler::step(&mut lr_scheduler);
""",
    """            let lr = LrScheduler::step(&mut lr_scheduler);
            let lr = if warm_steps > 0 && (adam_t as i64) < warm_steps {
                lr * ((adam_t as f64 + 1.0) / warm_steps as f64)
            } else {
                lr
            };
""",
    "warmup",
)

sub(
    """                let v_hat = v / k(bc2);
                let w = ld(&wp) - k(lr_f32) * (m_hat / (v_hat.sqrt() + k(ADAM_EPS)));
""",
    """                let v_hat = if amsgrad {
                    let mut vh = (v / k(bc2)).to_array();
                    for (j, x) in vh.iter_mut().enumerate() {
                        let s = &mut vmax[r.start + j];
                        *s = s.max(*x);
                        *x = *s;
                    }
                    wide::f32x8::from(vh)
                } else {
                    v / k(bc2)
                };
                let w = ld(&wp) - k(lr_f32) * (m_hat / (v_hat.sqrt() + k(ADAM_EPS)));
""",
    "amsgrad",
)

sub(
    """            w_host.copy_from_slice(&wp[..34]);
""",
    """            w_host.copy_from_slice(&wp[..34]);
            if wd != 0.0 {
                // Decoupled anchor decay: shrink toward the init by lr * wd * (w - init) / sigma^2,
                // i.e. the same shape as the coupled L2 gradient but applied to the weights directly.
                let lr64 = lr;
                for i in 0..34 {
                    let sigma = training_v7::PARAMS_STDDEV[i] as f64;
                    let d = (w_host[i] as f64 - init_w_vec[i] as f64) / (sigma * sigma);
                    w_host[i] = (w_host[i] as f64 - lr64 * wd * d) as f32;
                }
            }
""",
    "decoupled-wd",
)

tmp = PATH.with_suffix(".rs.tmp")
tmp.write_text(text.replace("\n", "\r\n"), encoding="utf-8", newline="")
os.replace(tmp, PATH)
print("patched", PATH, DONE)
