"""Collect the aggregate rows of every 1000-user sweep into one small record (the per-user payloads stay
out of git: ~1 MB each). Round 4 of the optimizer-pipeline campaign."""
import json
from pathlib import Path

REPO = Path(r"C:\Users\Andrew\fsrs-rs-speed-autoresearch")
out = {}
for path in sorted((REPO / "result").glob("_ll1000_*.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    out[path.stem] = {
        "users": data["users"],
        "rows": [
            {k: r.get(k) for k in ("name", "env", "mean_ll", "d_ll", "median_ms", "ratio")}
            for r in data["rows"]
        ],
    }
for path in sorted((REPO / "result").glob("optpipe*-paired-*.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    out[path.stem] = {k: v for k, v in data.items() if k != "per_user"}
target = REPO / "result" / "round4-ll1000-summary.json"
target.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", target, len(out), "sections", f"{target.stat().st_size / 1024:.0f} KB")
