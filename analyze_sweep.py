"""Summarise a route-sweep stage: mean margin and wins per forced route, paired with the default."""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
stage = sys.argv[1] if len(sys.argv) > 1 else "A"
rows = [json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "runs" / f"stage_{stage}").glob("*.json")]
errors = [r for r in rows if r.get("error")]
rows = [r for r in rows if not r.get("error")]
print(f"stage {stage}: {len(rows)} games ok, {len(errors)} errors")
for e in errors[:5]:
    print("  ERROR", e["route"], e["opponent"], e["seed"], e["error"][:200])

default = {(r["opponent"], r["seed"], r["seat"]): r["margin"] for r in rows if r["route"] is None}
by_route = defaultdict(lambda: defaultdict(list))
for r in rows:
    by_route[r["route"]][r["opponent"]].append(r)

table = []
for route, opp in by_route.items():
    line = {"route": "default" if route is None else route}
    gains, margins, wins, n = [], [], 0, 0
    for o in ("dsm", "farmcore"):
        games = opp.get(o, [])
        line[o] = statistics.mean(g["margin"] for g in games) if games else float("nan")
        line[o + "_w"] = sum(g["outcome"] == "win" for g in games)
        for g in games:
            margins.append(g["margin"])
            wins += g["outcome"] == "win"
            n += 1
            base = default.get((g["opponent"], g["seed"], g["seat"]))
            if base is not None:
                gains.append(g["margin"] - base)
    line["mean"] = statistics.mean(margins)
    line["gain"] = statistics.mean(gains) if gains else float("nan")
    line["wins"] = f"{wins}/{n}"
    used = {g["used_route"] for gs in opp.values() for g in gs}
    line["used"] = ",".join(str(u) for u in sorted(used, key=str))
    table.append(line)

table.sort(key=lambda x: -x["mean"])
print(f"{'route':>8} {'vs DSM':>9} {'vs Farm':>9} {'mean':>9} {'gain':>8} {'wins':>6}  used(day25)")
for t in table:
    print(f"{t['route']!s:>8} {t['dsm']:9.0f} {t['farmcore']:9.0f} {t['mean']:9.0f} {t['gain']:8.0f} {t['wins']:>6}  {t['used']}")
(ROOT / "runs" / f"summary_{stage}.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
