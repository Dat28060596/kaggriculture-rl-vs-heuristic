"""Write the LaTeX result tables for the rewritten paper from runs/summary_*.json.

  python analyze_v4.py test; python analyze_v4.py families; python make_paper_tables.py
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = Path(__file__).resolve().parent / "paper" / "results_v4"
OPPS = ("original", "dsm", "farmcore")


def n(x):
    s = f"{abs(x):,.0f}".replace(",", "{,}")
    return ("$-" if x < 0 else "$+" if x > 0 else "$") + s + "$"


def ci(c):
    return f"[{n(c[0])[1:-1]}, {n(c[1])[1:-1]}]".join("$$")


def esc(s):
    return s.replace("_", r"\_")


def ladder():
    fam = json.loads((ROOT / "runs" / "summary_families.json").read_text())
    by = {(f["family"], f["opponent"]): f for f in fam}
    order = [("heuristic", None), ("sa_goal_best", "Standalone"), ("sa_goal_random", None),
             ("sa_qlearn", None), ("sa_ddqn_nomarket", None), ("sa_ddqn_market", None),
             ("fixed_1", "Hybrid"), ("fixed_2", None), ("qlearn", None), ("ddqn_nomarket", None),
             ("ddqn_market", None)]
    names = {"heuristic": "Heuristic (team agent)", "sa_goal_best": "Executor, always HOLD (rule)",
             "sa_goal_random": "Executor, random goal (rule)", "sa_qlearn": "Q-learning",
             "sa_ddqn_nomarket": "Double DQN, no market", "sa_ddqn_market": "Double DQN, market",
             "fixed_1": "Sell surplus (rule)", "fixed_2": "Sell all (rule)", "qlearn": "Q-learning",
             "ddqn_nomarket": "Double DQN, no market", "ddqn_market": "Double DQN, market"}
    lines = [r"\begin{table}[ht]", r"\centering\footnotesize", r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{llrlll}", r"\toprule",
             r"Design & Policy & Wins vs heur. & \multicolumn{3}{c}{Change in final lead vs heuristic, coins [95\% CI]}\\",
             r"\cmidrule(l){4-6}", r" & & (games) & vs heuristic & vs DSM & vs Farmcore\\", r"\midrule"]
    for key, group in order:
        if group == "Hybrid":
            lines.append(r"\midrule")
        row = [group or "", names[key]]
        o = by[(key, "original")]
        row.append(f"{o['wins']}/{o['games']}")
        for opp in OPPS:
            f = by[(key, opp)]
            row.append("0 (reference)" if key == "heuristic" else f"{n(f['gain_vs_baseline'])} {ci(f['ci_vs_baseline'])}")
        lines.append(" & ".join(row) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\caption{Main result on the 8 held-out test seeds, both seats. Learner rows pool 3 replicas "
              r"(48 games per opponent); rule rows have 16 games. The change is the policy's final lead minus "
              r"the heuristic's final lead in the same seed and seat. ``Always HOLD'' is the best of the five "
              r"fixed goals, chosen on these test seeds, so it is an optimistic control.}",
              r"\label{tab:ladder}", r"\end{table}"]
    (OUT / "ladder.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def hybrid():
    rows = {(r["policy"], r["opponent"]): r for r in json.loads((ROOT / "runs" / "summary_V4test.json").read_text())}
    fam = {f["members"][0]: f for f in json.loads((ROOT / "runs" / "summary_families.json").read_text())
           if len(f["members"]) == 1 and f["opponent"] == "original"}
    # learner minus fixed_2 per replica, same seed bootstrap as analyze_v4
    import random
    from collections import defaultdict
    import analyze_v4
    raw = analyze_v4.load("V4test")
    idx = {(r["label"], r["opponent"], r["seed"], r["seat"]): r for r in raw}
    minus = {}
    for lab in {r["label"] for r in raw}:
        by_seed = defaultdict(list)
        for (l, o, s, t), r in idx.items():
            if l == lab and o == "original":
                by_seed[s].append(r["margin"] - idx[("fixed_2", o, s, t)]["margin"])
        minus[lab] = {"gain": statistics.mean(d for v in by_seed.values() for d in v),
                      "ci": list(analyze_v4.seed_ci(by_seed, rng=random.Random(0)))}
    labels = ["fixed_1", "fixed_2"] + [f"{a}_{r}" for a in ("qlearn", "ddqn_nomarket", "ddqn_market") for r in range(3)]
    lines = [r"\begin{table}[ht]", r"\centering\small", r"\begin{tabular}{lcll}", r"\toprule",
             r"Policy & W--T--L vs heuristic & Change vs heuristic [95\% CI] & Minus sell all [95\% CI]\\",
             r"\midrule"]
    for lab in labels:
        r = rows[(lab, "original")]
        m = minus.get(lab)
        lines.append(f"{esc(lab)} & {r['wins']}--{r['ties']}--{r['losses']} & "
                     f"{n(r['margin_minus_baseline'])} {ci(r['ci95'])} & "
                     f"{'0' if lab == 'fixed_2' else n(m['gain']) + ' ' + ci(m['ci'])}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Hybrid learners and fixed rules against the heuristic (16 games each, 8 seeds). "
              r"The last column is the learner's final lead minus the sell-all rule's final lead in the same game.}",
              r"\label{tab:hybrid}", r"\end{table}"]
    (OUT / "hybrid.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def goals_text():
    rows = {(r["policy"], r["opponent"]): r for r in json.loads((ROOT / "runs" / "summary_V4test.json").read_text())}
    g = {k: rows[(f"sa_goal_{k}", "original")]["margin_minus_baseline"]
         for k in ("crop", "livestock", "sell", "invest", "hold", "random")}
    learners = [rows[(f"sa_{a}_{r}", "original")]["margin_minus_baseline"]
                for a in ("qlearn", "ddqn_nomarket", "ddqn_market") for r in range(3)]
    import analyze_v4
    raw = [r for r in analyze_v4.load("V4test") if r["opponent"] == "original"]

    def bank(prefix):
        return statistics.mean(r["team_bank"] for r in raw if r["label"].startswith(prefix))

    def num(x):
        return f"{x:,.0f}".replace(",", "{,}")

    sa_best = max((bank(f"sa_{a}_{r}"), f"sa_{a}_{r}") for a in ("qlearn", "ddqn_nomarket", "ddqn_market")
                  for r in range(3))
    text = (
        "The reason is the executor's own money, not the opponent. Every game starts with 3{,}000 coins. "
        f"When the heuristic plays itself, each side ends with about {num(bank('baseline'))} coins on average. "
        "The standalone agents end close to where they started: always HOLD keeps exactly 3{,}000 "
        "(it never buys or sells, and always SELL plays the same because there is never anything to sell), "
        f"always CROP ends with {num(bank('sa_goal_crop'))} (it plants but sells only on SELL days), "
        f"a random goal each day ends with {num(bank('sa_goal_random'))}, and the best standalone learner "
        f"ends with {num(sa_best[0])}. The executor farms a patch of only six tiles and a few geese, so even "
        "a much better choice of goals is unlikely to earn more than a few thousand coins. Measured against the heuristic, "
        f"always HOLD scores {n(g['hold'])}, a random goal {n(g['random'])}, and the nine learners "
        f"{n(min(learners))} to {n(max(learners))}. Only {sum(l > g['hold'] for l in learners)} of the nine "
        "learners does better than doing nothing, and standalone Q-learning does worse than random goals on "
        "average. So the standalone gap is set by the weak executor, and learning adds little or nothing on "
        "top of it. (The heuristic also earns more against a passive player, about 152{,}000 coins, than "
        "against itself, because it does not have to share the market.)")
    (OUT / "goals_text.tex").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ladder()
    goals_text()
    hybrid()
    print("written", sorted(p.name for p in OUT.iterdir()))
