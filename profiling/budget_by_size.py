"""How does the step budget redistribute accuracy across user sizes?"""
import json
import pickle
import statistics as st
from pathlib import Path

REPO = Path(r"C:\Users\Andrew\fsrs-rs-speed-autoresearch")
sizes = pickle.load(open(REPO / "profiling/devbench/raw1000_split/index.pkl", "rb"))
res = json.load(open(REPO / "result/_ll1000_n.json"))
per = {int(k): v for k, v in res["per_user"].items()}

order = sorted(sizes, key=lambda u: sizes[u])
buckets = [order[i::8] for i in range(8)]  # interleaved deciles: bucket 0 = smallest 1/8

print(f"{'bucket':>6} {'items<=':>9} {'base LL':>9} " + " ".join(f"{n:>9}" for n in ("bud160", "bud240", "bud320", "bud400", "bud480", "bud640", "bud800")))
names = ["bud160", "bud240", "bud320", "bud400", "bud480", "bud640", "bud800"]
for b, users in enumerate(buckets):
    base = st.mean(per[u]["baseline"]["ll"] for u in users)
    cells = [st.mean(per[u][n]["ll"] for u in users) - base for n in names]
    print(f"{b:>6} {max(sizes[u] for u in users):>9} {base:>9.4f} " + " ".join(f"{c:>+9.5f}" for c in cells))

print("\nworst per-user regressions at bud320 vs the shipped default:")
d = sorted(((per[u]["bud320"]["ll"] - per[u]["baseline"]["ll"], u, sizes[u]) for u in sizes), reverse=True)
for dl, u, n in d[:8]:
    print(f"  user {u:>4} items {n:>8}  dLL {dl:+.5f}  base {per[u]['baseline']['ll']:.4f} -> {per[u]['bud320']['ll']:.4f}")
print("\nbiggest gains at bud320:")
for dl, u, n in d[-5:]:
    print(f"  user {u:>4} items {n:>8}  dLL {dl:+.5f}  base {per[u]['baseline']['ll']:.4f} -> {per[u]['bud320']['ll']:.4f}")

print("\nmedian ms by bucket (bud320 vs base):")
for b, users in enumerate(buckets):
    mb = st.median(per[u]["baseline"]["ms"] for u in users)
    m3 = st.median(per[u]["bud320"]["ms"] for u in users)
    print(f"  bucket {b}: {mb:8.2f} -> {m3:8.2f}  x{mb / m3:.2f}")
