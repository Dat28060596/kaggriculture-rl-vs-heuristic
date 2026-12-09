# Kaggriculture: can reinforcement learning beat a carefully designed heuristic farming agent?

Code, trained policies, results and paper source for our study on the Kaggle
**Kaggriculture** two-player farming-and-market game (30 days, 719 turns, shared market).

**Research question:** can a reinforcement-learning or hybrid agent outperform a carefully
designed heuristic agent in a dynamic farming and market environment?

## Short answer

| Agent family (pooled over 3 training replicas, 8 held-out seeds × both seats) | Final-bank margin vs heuristic, 95% CI |
|---|---|
| Standalone RL (Q-learning / DDQN choosing a daily goal) | about −150k to −170k coins |
| Hybrid Q-learning (learns when to sell on top of the heuristic) | **+231** [+85, +405] |
| Hybrid DDQN (no market / market features) | +158 / +106 |
| Fixed rule "sell everything available" (fixed_2) | **+332** |

- **Standalone RL** loses heavily. Its fixed-goal controls lose about as much (e.g. "always HOLD" is −149k). The confound is the simple executor the learners use, not only the learning.
- **Hybrid learners** beat the heuristic by a few hundred coins. None of the 9 beat the simple fixed rule `fixed_2`.
- **Against the stronger published agents** (DSM 3rd place, Farmcore), every variant still loses.

`FINDINGS.md` has the full lab notes. `paper/main.tex` has the write-up.

## Layout

| Path | What |
|---|---|
| `sim/` | Kaggriculture engine (from `kaggle-environments` 1.32.7, Apache-2.0); loaded with a SHA-256 check |
| `benchmark.py`, `route_sweep.py` | Game runner and all evaluation stages (`verify`, `A`, `C`, `V3test`, `V4dev`, `V4curve`, `V4test`, `SAcurve`, `SAtest`, `SAfixed`, `WHEAT`) |
| `hybrid/` | v3 selling policy, Q-learning and DDQN code, experiment runner |
| `hybrid_v4/train_v4.py`, `v4_policy.py` | Hybrid: daily sell mode (keep / sell surplus >10 / sell all) chosen by DDQN or tabular Q-learning |
| `hybrid_v4/train_sa.py`, `sa_policy.py` | Standalone: daily goal (CROP, LIVESTOCK, SELL, INVEST, HOLD) |
| `hybrid_v4/run/`, `hybrid_v4/run_sa/` | Frozen policy snapshots every 20 games (`ep*.py` + `ep*.spec.json`), training histories, manifests |
| `hybrid_v4/fixed/`, `hybrid_v4/sa_fixed/` | Fixed-rule and fixed-goal controls |
| `wheat/` | Turn-0 wheat buy/sell-cycle ablation |
| `analyze_v4.py`, `make_paper_tables.py` | Bootstrap analysis (paired seed blocks, 10,000 resamples) and LaTeX tables |
| `runs/` | Per-game results (`stage_*.json`), summaries, learning-curve figures |
| `paper/` | LaTeX source (`main.tex`), figures and generated tables |

## Not included: get these yourself

- **The team heuristic agent** (`antimeta_guarded`) lives in our team repository. Set
  `KAGGRICULTURE_TEAM_REPO` to that repository's root (default `./team_repo`). Its
  `kaggriculture_prize_lab/build/antimeta_guarded/main.py` must have SHA-256
  `d34e00accf21c323423af311fc8b787947b1a9aa04cb02da74f3fd4b361311ee`.
- **Published opponents.** Put them under `vendor/`. `dsm_sources.json` and `farmcore_sources.json` list the source URLs, commits, licences and file hashes, and the adapters check those hashes.
  - DSM 3rd place: https://github.com/seven320/kaggriculture-3rd-place-solution plus the Kaggle dataset `denden12/kaggriculture-dsm-3rd-place-weights`
  - Farmcore: https://github.com/B3tMy3x/farmcore-kaggriculture plus the Kaggle model `betmyex/farmcore-kaggriculture-agent`
- **Training checkpoints** (`checkpoint.pt`, optimizer state). The frozen snapshots are enough to re-run every evaluation.

## Setup

Python 3.12+ and PyTorch (for DDQN training and loading). The engine stubs the one
`kaggle_environments` helper it needs, so that package is not required.

```bash
python route_sweep.py V4test      # needs the team agent and vendor opponents
python analyze_v4.py families     # recompute pooled CIs from runs/
python make_paper_tables.py       # regenerate paper/results_v4/*.tex
```

## Demo: watch games in Kaggle's replay viewer

![Hybrid Q-learning vs the heuristic, one full game sped up](demo/media/demo_hybrid_vs_heuristic.gif)

**[Full demo video (72 s, MP4)](demo/media/demo.mp4)** shows three real games: hybrid RL vs the heuristic,
standalone RL vs the heuristic, and the heuristic vs DSM (3rd place), each followed by its result.
`demo/make_video.py` renders it from the recorded replays (Playwright + ffmpeg).

**[Same game at normal speed (4:24, MP4)](demo/media/hybrid_vs_heuristic_1x.mp4)** is a screen recording of Kaggle's viewer
playing at 1x. Record any replay this way with `python demo/record_playback.py <replay_name>`.

`demo/record_replay.py` plays one game between any two agents (`team`, `hybrid_ql`, `hybrid_ddqn`,
`sell_all`, `standalone_ddqn`, `dsm`, `farmcore`). It saves the game as a Kaggle-format replay inside Kaggle's own
Kaggriculture visualizer, taken from `kaggle-environments` 1.32.7 (`envs/kaggriculture/visualizer/default/dist/index.html`).
`demo/make_index.py` builds a start page with the results.

```bash
python demo/record_replay.py --a hybrid_ql --b team --seed 1891325777 \
    --visualizer <path-to>/index.html --out demo/out/hybrid_ql_vs_team.html > demo/out/hybrid_ql_vs_team.log
python demo/make_index.py
python -m http.server 8765 --directory demo/out
```

Seeds: the development and test seed lists are hard-coded in `route_sweep.py`. The test seeds
were never used for training or selection.
