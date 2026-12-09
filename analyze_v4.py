"""v4 analysis.

  python analyze_v4.py curve      learning curves vs the team agent (+ training-game curve) -> PNG
  python analyze_v4.py dev|test   paired table vs baseline for every policy and opponent
"""
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V4 = ROOT / "hybrid_v4" / "run"
POINTS = {"win": 1.0, "tie": 0.5, "loss": 0.0}
ARMS = {"ddqn_market": "Double DQN + market inputs", "ddqn_nomarket": "Double DQN, no market inputs",
        "qlearn": "Tabular Q-learning"}


def load(stage):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "runs" / f"stage_{stage}").glob("*.json")]
    bad = [r for r in rows if r.get("error")]
    print(f"{stage}: {len(rows) - len(bad)} games ok, {len(bad)} errors")
    for b in bad[:3]:
        print("  ERROR", b["label"], b["opponent"], b["error"][-300:])
    return [r for r in rows if not r.get("error")]


def curve():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load("V4curve")
    ref = defaultdict(list)
    per = defaultdict(list)  # (learner, episode) -> games
    for r in rows:
        if "@" in r["label"]:
            lid, snap = r["label"].split("@")
            per[(lid, int(snap[2:]))].append(r)
        else:
            ref[r["label"]].append(r)
    out = {"reference": {}, "learners": {}}
    for k, games in ref.items():
        out["reference"][k] = {"win_rate": statistics.mean(g["outcome"] == "win" for g in games),
                               "margin": statistics.mean(g["margin"] for g in games)}
    for (lid, ep), games in sorted(per.items()):
        out["learners"].setdefault(lid, []).append(
            {"episode": ep, "win_rate": statistics.mean(g["outcome"] == "win" for g in games),
             "margin": statistics.mean(g["margin"] for g in games)})
    (ROOT / "runs" / "summary_V4curve.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    for prefix, run_dir, outfile, family in (("", V4, "v4_learning_curves.png", "Hybrid"),
                                             ("sa_", V4.parent / "run_sa", "sa_learning_curves.png", "Standalone")):
        learners = {k: v for k, v in out["learners"].items() if k.startswith("sa_") == (prefix == "sa_")}
        if not learners:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        colors = {"ddqn_market": "#1f77b4", "ddqn_nomarket": "#ff7f0e", "qlearn": "#2ca02c"}
        for arm, name in ARMS.items():
            reps = [v for k, v in learners.items() if k.startswith(prefix + arm + "_")]
            if not reps:
                continue
            eps = [p["episode"] for p in reps[0]]
            for metric, ax in (("margin", axes[0]), ("win_rate", axes[1])):
                for rep in reps:
                    ax.plot([p["episode"] for p in rep], [p[metric] for p in rep], color=colors[arm], alpha=.25, lw=1)
                mean = [statistics.mean(rep[i][metric] for rep in reps if i < len(rep)) for i in range(len(eps))]
                ax.plot(eps, mean, color=colors[arm], lw=2.2, label=name)
            # training games vs the team agent: moving average of margin
            for lid in [k for k in learners if k.startswith(prefix + arm + "_")]:
                hist = json.loads((run_dir / lid / "history.json").read_text())["history"]
                pts = [(h["episode"], h["margin"]) for h in hist if h["opponent"] == "original"]
                window = 15
                xs = [pts[i][0] for i in range(window - 1, len(pts))]
                ys = [statistics.mean(p[1] for p in pts[i - window + 1:i + 1]) for i in range(window - 1, len(pts))]
                axes[2].plot(xs, ys, color=colors[arm], alpha=.6, lw=1.2,
                             label=name if lid.endswith("_0") else None)
        refs = (("fixed_2", "--"), ("fixed_1", ":"), ("baseline", "-.")) if not prefix else (("baseline", "-."),)
        for label, style in refs:
            if label in out["reference"]:
                for metric, ax in (("margin", axes[0]), ("win_rate", axes[1])):
                    if label == "baseline" and metric == "win_rate":
                        continue  # the mirror match is all ties, so a 0% line would mislead
                    ax.axhline(out["reference"][label][metric], color="black", ls=style, lw=1,
                               label={"fixed_2": "rule: sell all", "fixed_1": "rule: sell surplus",
                                      "baseline": "team agent"}[label])
        axes[0].set(title=f"{family}: greedy policy vs team agent, mean lead", xlabel="training games",
                    ylabel="coins")
        axes[1].set(title=f"{family}: greedy policy vs team agent, win rate", xlabel="training games",
                    ylim=(-0.05, 1.05))
        axes[2].set(title=f"{family}: training games vs team agent\n(15-game moving mean)",
                    xlabel="training game", ylabel="coins")
        axes[1].legend(fontsize=8, loc="best")
        axes[2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(ROOT / "runs" / outfile, dpi=150)
        print("saved runs/" + outfile)
    for lid, pts in out["learners"].items():
        print(f"{lid:18}", " ".join(f"{p['margin']:6.0f}" for p in pts))
    print("reference", {k: round(v["margin"]) for k, v in out["reference"].items()})


def seed_ci(by_seed, reps=10000, rng=random.Random(0)):
    seeds = list(by_seed)
    means = sorted(statistics.mean([d for s in (rng.choice(seeds) for _ in seeds) for d in by_seed[s]])
                   for _ in range(reps))
    return means[int(.025 * reps)], means[int(.975 * reps) - 1]


def table(stage):
    rows = load(stage)
    base = {(r["opponent"], r["seed"], r["seat"]): r for r in rows if r["label"] == "baseline"}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["label"], r["opponent"])].append(r)
    labels = ["baseline", "fixed_1", "fixed_2"] + sorted({r["label"] for r in rows} - {"baseline", "fixed_1", "fixed_2"})
    summary = []
    print(f"{'policy':16} {'opp':9} {'W-T-L':>8} {'win%':>5} {'margin':>8} {'pts-base':>8} {'gain':>7} {'95% CI gain':>18}")
    for opp in ("original", "dsm", "farmcore"):
        for label in labels:
            games = groups.get((label, opp), [])
            if not games:
                continue
            w = sum(g["outcome"] == "win" for g in games)
            t = sum(g["outcome"] == "tie" for g in games)
            paired = [(g, base[(opp, g["seed"], g["seat"])]) for g in games]
            by_seed = defaultdict(list)
            for g, b in paired:
                by_seed[g["seed"]].append(g["margin"] - b["margin"])
            gain = statistics.mean(d for v in by_seed.values() for d in v)
            lo, hi = seed_ci(by_seed) if label != "baseline" else (0, 0)
            dpts = statistics.mean(POINTS[g["outcome"]] - POINTS[b["outcome"]] for g, b in paired)
            line = {"policy": label, "opponent": opp, "games": len(games), "wins": w, "ties": t,
                    "losses": len(games) - w - t, "win_rate": w / len(games),
                    "mean_margin": statistics.mean(g["margin"] for g in games),
                    "points_minus_baseline": dpts, "margin_minus_baseline": gain, "ci95": [lo, hi]}
            summary.append(line)
            print(f"{label:16} {opp:9} {f'{w}-{t}-{len(games)-w-t}':>8} {100*w/len(games):5.0f} "
                  f"{line['mean_margin']:8.0f} {dpts:+8.2f} {gain:+7.0f} {f'[{lo:+.0f}, {hi:+.0f}]':>18}")
        print()
    (ROOT / "runs" / f"summary_{stage}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


FAMILIES = [  # (key, paper name, label prefix or exact labels)
    ("heuristic", "Heuristic (team agent)", ["baseline"]),
    ("sa_qlearn", "Standalone Q-learning", "sa_qlearn_"),
    ("sa_ddqn_nomarket", "Standalone DDQN, no market", "sa_ddqn_nomarket_"),
    ("sa_ddqn_market", "Standalone DDQN, market", "sa_ddqn_market_"),
    ("qlearn", "Hybrid Q-learning", "qlearn_"),
    ("ddqn_nomarket", "Hybrid DDQN, no market", "ddqn_nomarket_"),
    ("ddqn_market", "Hybrid DDQN, market", "ddqn_market_"),
    ("fixed_1", "Rule: sell surplus", ["fixed_1"]),
    ("fixed_2", "Rule: sell all", ["fixed_2"]),
    ("sa_goal_best", "Executor, fixed goal (best)", None),
    ("sa_goal_random", "Executor, random goal", ["sa_goal_random"]),
]


def members(rows, spec):
    labels = {r["label"] for r in rows}
    if isinstance(spec, list):
        return [l for l in spec if l in labels]
    return sorted(l for l in labels if l.startswith(spec))


def families():
    """Pooled per-family gain vs the heuristic (and vs fixed_2), seed bootstrap over the 8 test seeds."""
    rows = load("V4test")
    idx = {(r["label"], r["opponent"], r["seed"], r["seat"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows if r["label"] == "baseline"})
    # pick the best fixed goal by mean margin vs the team agent
    goals = [l for l in {r["label"] for r in rows} if l.startswith("sa_goal_") and l != "sa_goal_random"]
    best = max(goals, key=lambda l: statistics.mean(r["margin"] for r in rows
                                                     if r["label"] == l and r["opponent"] == "original")) if goals else None
    out = []
    for key_, name, spec in FAMILIES:
        labs = [best] if key_ == "sa_goal_best" and best else ([] if spec is None else members(rows, spec))
        if not labs:
            continue
        for opp in ("original", "dsm", "farmcore"):
            games = [idx[(l, opp, s, t)] for l in labs for s in seeds for t in (0, 1) if (l, opp, s, t) in idx]
            if not games:
                continue
            res = {"family": key_, "name": name, "members": labs, "opponent": opp, "games": len(games),
                   "wins": sum(g["outcome"] == "win" for g in games),
                   "ties": sum(g["outcome"] == "tie" for g in games),
                   "mean_margin": statistics.mean(g["margin"] for g in games)}
            for ref in ("baseline", "fixed_2"):
                by_seed = defaultdict(list)
                for g in games:
                    by_seed[g["seed"]].append(g["margin"] - idx[(ref, opp, g["seed"], g["seat"])]["margin"])
                res[f"gain_vs_{ref}"] = statistics.mean(d for v in by_seed.values() for d in v)
                res[f"ci_vs_{ref}"] = list(seed_ci(by_seed, rng=random.Random(0)))
            out.append(res)
            print(f"{name:30} {opp:9} n={len(games):3} W={res['wins']:3} T={res['ties']:3} "
                  f"vs heur {res['gain_vs_baseline']:+9.0f} [{res['ci_vs_baseline'][0]:+.0f}, "
                  f"{res['ci_vs_baseline'][1]:+.0f}]  vs sell-all {res['gain_vs_fixed_2']:+9.0f} "
                  f"[{res['ci_vs_fixed_2'][0]:+.0f}, {res['ci_vs_fixed_2'][1]:+.0f}]")
    if best:
        print("best fixed goal:", best)
    (ROOT / "runs" / "summary_families.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "curve"
    if arg == "curve":
        curve()
    elif arg == "families":
        families()
    else:
        table({"dev": "V4dev", "test": "V4test", "wheat": "WHEAT"}[arg])
