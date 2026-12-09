"""Build demo/out/index.html: one card per recorded replay, with the final banks."""
import html
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
ORDER = [
    ("hybrid_ql_vs_team", "Hybrid RL vs heuristic", "The learner only decides when to sell; the heuristic does everything else."),
    ("sell_all_vs_team", "Simple rule vs heuristic", "Always sell everything available. It beats the heuristic by a little more than the learner does."),
    ("standalone_ddqn_vs_team", "Standalone RL vs heuristic", "The learner runs the whole farm by picking a daily goal. It barely grows."),
    ("team_vs_dsm", "Heuristic vs DSM (3rd place)", "A published top agent. It buys land early and keeps investing."),
    ("hybrid_ql_vs_dsm", "Hybrid RL vs DSM", "Better selling does not close a ~30k gap."),
    ("team_vs_farmcore", "Heuristic vs Farmcore", "A published agent trained by imitating many top players."),
]

cards = []
for stem, title, note in ORDER:
    log = OUT / f"{stem}.log"
    if not log.exists():
        continue
    r = json.loads(log.read_text(encoding="utf-8").strip().splitlines()[-1])
    (a, b), (x, y) = r["players"], r["final_banks"]
    win = 0 if x > y else 1
    rows = "".join(
        f'<div class="row{" win" if i == win else ""}"><span>{html.escape(n)}</span><b>{v:,}</b></div>'
        for i, (n, v) in enumerate(((a, x), (b, y))))
    cards.append(f'<a class="card" href="{stem}.html"><h2>{html.escape(title)}</h2><p>{html.escape(note)}</p>'
                 f'{rows}<div class="diff">margin {abs(x - y):,} coins</div><span class="go">Watch replay →</span></a>')

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kaggriculture demo: RL vs heuristic</title>
<style>
:root{{--ink:#18261F;--paper:#F5F2E9;--orange:#B5590F;--blue:#2D5F8B;--line:#d9d2bf}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 Inter,system-ui,sans-serif}}
main{{max-width:1080px;margin:0 auto;padding:48px 24px 64px}}
h1{{font-size:34px;line-height:1.15;margin:0 0 8px}} .lead{{max-width:720px;margin:0 0 32px;color:#3d4a43}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px}}
.card{{display:flex;flex-direction:column;gap:8px;padding:20px;border:1px solid var(--line);border-radius:12px;background:#fff;color:inherit;text-decoration:none;transition:transform .15s,box-shadow .15s}}
.card:hover{{transform:translateY(-2px);box-shadow:0 6px 18px rgba(24,38,31,.12)}}
.card h2{{margin:0;font-size:19px}} .card p{{margin:0 0 6px;font-size:14px;color:#4b5852;min-height:42px}}
.row{{display:flex;justify-content:space-between;padding:6px 10px;border-radius:6px;background:#f3f0e7;font-variant-numeric:tabular-nums}}
.row.win{{background:#e6efe0;font-weight:600}} .row.win span::after{{content:"  🏆"}}
.diff{{font-size:13px;color:#6b756f}} .go{{margin-top:auto;color:var(--orange);font-weight:600}}
footer{{margin-top:36px;font-size:13px;color:#6b756f;max-width:760px}}
</style></head><body><main>
<h1>Can reinforcement learning beat a carefully designed heuristic farmer?</h1>
<p class="lead">Real games from our study on the Kaggle Kaggriculture environment: two farms, one shared market,
30 days, 720 turns. Every game here uses the same seed, so the starting conditions match. Click a card to watch it in
Kaggle's own replay viewer.</p>
<div class="grid">{''.join(cards)}</div>
<footer>One seed per matchup, for illustration. The paper's conclusions use 1,296 held-out games with confidence
intervals. Replay viewer: Kaggle's Kaggriculture visualizer from kaggle-environments 1.32.7 (Apache-2.0).</footer>
</main></body></html>"""
(OUT / "index.html").write_text(page, encoding="utf-8")
print("wrote", OUT / "index.html", len(cards), "cards")
