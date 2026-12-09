"""Held-out test of the frozen selling hybrids (v3 test seeds).

Each candidate game is paired with the baseline (team agent) game on the same opponent,
seed and seat. Confidence intervals resample whole seeds (both seats together).
"""
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = [json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "runs" / "stage_V3test").glob("*.json")]
errors = [r for r in rows if r.get("error")]
rows = [r for r in rows if not r.get("error")]
print(f"{len(rows)} games ok, {len(errors)} errors")
POINTS = {"win": 1.0, "tie": 0.5, "loss": 0.0}
base = {(r["opponent"], r["seed"], r["seat"]): r for r in rows if r["label"] == "baseline"}
groups = defaultdict(list)
for r in rows:
    groups[(r["label"], r["opponent"])].append(r)


def seed_ci(diffs_by_seed, reps=10000, rng=random.Random(0)):
    seeds = list(diffs_by_seed)
    means = []
    for _ in range(reps):
        sample = [d for s in (rng.choice(seeds) for _ in seeds) for d in diffs_by_seed[s]]
        means.append(statistics.mean(sample))
    means.sort()
    return means[int(.025 * reps)], means[int(.975 * reps) - 1]


order = ["baseline", "seed_0", "seed_1", "seed_2", "fixed_1", "fixed_2"]
summary = []
print(f"{'policy':9} {'opponent':9} {'W-T-L':>8} {'win%':>5} {'margin':>8} {'pts-base':>8} "
      f"{'margin-base':>11} {'95% CI (margin-base)':>22}")
for opp in ("original", "dsm", "farmcore"):
    for label in order:
        games = groups.get((label, opp), [])
        if not games:
            continue
        w = sum(g["outcome"] == "win" for g in games)
        t = sum(g["outcome"] == "tie" for g in games)
        l = len(games) - w - t
        paired = [(g, base[(opp, g["seed"], g["seat"])]) for g in games if (opp, g["seed"], g["seat"]) in base]
        dpts = statistics.mean(POINTS[g["outcome"]] - POINTS[b["outcome"]] for g, b in paired)
        by_seed = defaultdict(list)
        for g, b in paired:
            by_seed[g["seed"]].append(g["margin"] - b["margin"])
        dm = statistics.mean(d for v in by_seed.values() for d in v)
        lo, hi = seed_ci(by_seed) if label != "baseline" else (0.0, 0.0)
        line = {"policy": label, "opponent": opp, "games": len(games), "wins": w, "ties": t, "losses": l,
                "win_rate": w / len(games), "mean_margin": statistics.mean(g["margin"] for g in games),
                "points_minus_baseline": dpts, "margin_minus_baseline": dm, "ci95": [lo, hi]}
        summary.append(line)
        print(f"{label:9} {opp:9} {f'{w}-{t}-{l}':>8} {100*w/len(games):5.0f} {line['mean_margin']:8.0f} "
              f"{dpts:+8.2f} {dm:+11.0f} {f'[{lo:+.0f}, {hi:+.0f}]':>22}")
    print()
(ROOT / "runs" / "summary_V3test.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
