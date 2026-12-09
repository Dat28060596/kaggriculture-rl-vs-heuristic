# Team agent vs DSM / Farmcore: what limits it (9 Nov 2026)

Dev seeds only (team_improvement_v1 development set). The 32 reserved test seeds and the
paper's 64 test seeds were not used. Runner replays two saved games with identical banks.

## Why the team loses (16 saved games per opponent)
- Final gap: about -31.6k vs DSM, -29.2k vs Farmcore. The team leads until day 15.
- The team replays recorded route scripts; its production is the same whatever the opponent.
- DSM buys all three extra land plots by day 10 (team: two), keeps investing until ~day 14,
  spends ~37k (team ~28k) and earns ~7-10k/day after day 16 (team ~5k).
- The team holds 16-20k idle cash from day 10 on.
- Shared market: the team sells the same volume vs DSM as vs itself but earns ~23k less.

## Real late-game prices (one DSM game)
Tomato ~75 all game, wheat ~39-41, egg ~42-52, milk ~80-90, carrot ~40.
Strawberry falls to ~10 after day 18; wool and fertilizer fall to 1.

## Experiments
- Route sweep (stage A, 336 games): 41 forced routes, 4 seeds x DSM/Farmcore.
  Best route 123: +747 coins vs default. 0 wins for every route. `runs/summary_A.json`.
- Build sweep (stage C, 176 games): 22 other builds in the team repo.
  All within +1 / -539 coins of the default; 0 wins.

## Expansion estimate (not built)
Labour, not land, is the limit: hands are rehired daily at fib(n) cost, and the team already
hires ~11/day (12th = 144, 13th = 233, 14th = 377 per day). Best use of a fourth plot
(wheat with 2-3 extra workers) nets roughly +5k per game. Tomatoes and geese are lower;
fertilizer is worth ~1 late. This cannot close a ~32k gap.

## Files
- `route_sweep.py` game runner (stages verify / A / B / C), `analyze_sweep.py`
- `farm_census.py` daily farm, hands, land and prices for one game; `runs/census_dsm.jsonl`

## Hybrid vs heuristic: held-out test of frozen selling_ddqn_v3 (9 Nov 2026)
288 games on the 8 v3 reserved test seeds, both seats; 0 errors. Loader replay of 3 saved
dev games matched final banks exactly. Paired with the baseline on the same seed and seat;
95% CIs resample whole seeds. fixed_1 / fixed_2 are extra controls, not in the original plan.

| policy | vs team W-T-L | margin gain vs baseline [95% CI] | vs DSM | vs Farmcore |
|---|---|---|---|---|
| baseline (team) | 2-12-2 | 0 | 0-0-16 | 0-0-16 |
| seed_0 (DDQN) | 10-4-2 | +31 [+4, +74] | 0-0-16 | 0-0-16 |
| seed_1 (DDQN) | 16-0-0 | +190 [+128, +249] | 0-0-16 | 0-0-16 |
| seed_2 (DDQN) | 16-0-0 | +220 [+139, +304] | 0-0-16 | 0-0-16 |
| fixed_1 (sell surplus >10) | 16-0-0 | +220 [+139, +305] | 0-0-16 | 0-0-16 |
| fixed_2 (sell all available) | 16-0-0 | +521 [+368, +673] | 0-0-16 | 0-0-16 |

- All three learned replicas reach >= 50% wins vs the heuristic; two win every game.
- seed_2 gives exactly the same results as fixed_1 in every game: it learned that rule.
- The fixed "sell everything" rule beats every learned replica (+521 vs +31..+220).
- Wins are small margins from selling earlier into the shared market; vs DSM/Farmcore the
  change is about zero (fixed_2 vs Farmcore +3,369 but CI [-890, +9,730]).
- The v3 test seeds have now been seen; any new version (v4) needs new reserved test seeds.

## v4 hybrid: market vs no-market, Q-learning vs DDQN, lead-change reward (9 Nov 2026)
Design: each day the policy picks one of 3 selling modes on top of the unchanged team agent
(0 original, 1 sell surplus above 10, 2 sell all available). Reward = daily lead change / 3000
plus +-1 at game end. 9 learners (3 replicas each): DDQN with 29 inputs incl. 14 market
prices/inventories, DDQN with 15 own-farm inputs only, tabular Q-learning on 72 coarse states.
240 training games each (6 of every 8 vs team agent, 1 vs DSM, 1 vs Farmcore). Fresh seeds frozen
in `hybrid_v4/run/manifest.json` before training; final snapshot (ep240) chosen in advance.
Learning curves: `runs/v4_learning_curves.png` (888 games, 12 snapshots x 9 learners).

Held-out test: 576 games, 8 new seeds, both seats, 0 errors. Paired on seed and seat;
95% CIs resample whole seeds. Results vs the team agent (16 games per policy):

| policy | W-T-L | gain vs baseline [95% CI] | minus fixed_2 [95% CI] |
|---|---|---|---|
| baseline (team agent) | 1-14-1 | 0 | |
| fixed_1 (sell surplus) | 13-2-1 | +192 [+77, +333] | -140 [-214, -65] |
| fixed_2 (sell all) | 15-0-1 | +332 [+164, +504] | 0 |
| ddqn_market_0 | 11-2-3 | +53 [+17, +102] | -279 [-466, -113] |
| ddqn_market_1 | 11-2-3 | +238 [+61, +426] | -93 [-182, -22] |
| ddqn_market_2 | 11-2-3 | +26 [+10, +42] | -306 [-477, -146] |
| ddqn_nomarket_0 | 11-0-5 | +183 [+66, +333] | -149 [-243, -69] |
| ddqn_nomarket_1 | 13-0-3 | +69 [+18, +124] | -262 [-444, -97] |
| ddqn_nomarket_2 | 11-0-5 | +221 [+68, +387] | -111 [-184, -44] |
| qlearn_0 | 15-0-1 | +191 [+70, +339] | -141 [-240, -48] |
| qlearn_1 | 13-0-3 | +238 [+74, +423] | -94 [-182, -20] |
| qlearn_2 | 13-0-3 | +264 [+104, +442] | -67 [-138, -6] |

Pooled win rate: DDQN+market 33/48, DDQN no-market 35/48, Q-learning 41/48.

- Every learner wins at least 11 of 16 games vs the team agent on unseen seeds; all 9 gains > 0.
- Every learner is significantly worse than the fixed "sell all" rule (all 9 CIs below 0).
- Market vs no-market: no detectable difference with 3 replicas. Two no-market learners partly
  copy fixed_1 (identical result in 15 and 16 of 48 games; ddqn_market_0 also 15/48); no learner
  copies fixed_2, and no two learners are identical. Learners settle on mixes of the fixed rules.
- Q-learning had the best point estimates vs the team agent, but see Farmcore below.
- Learning curves: the ep020 snapshot is already near final level; no improvement after that.
- vs DSM and Farmcore: 0 wins for every policy (0-0-16 each). DSM gains are within noise.
  Farmcore is not: aggressive selling can cost thousands - qlearn_1 -1,729 [-3,572, -40],
  qlearn_0 -4,788 [-10,421, +3], fixed_2 -4,395 [-10,055, +462]. In v3, fixed_2 vs Farmcore was
  +3,369 on other seeds, so this effect is large and unstable, not zero.
- Dev (4 seeds) was more optimistic than test (+272..+952 vs +26..+332): small-sample noise.
- Conclusion: >= 50% wins is reached vs the heuristic team agent only. Selling choices cannot
  close the ~30k production gap to DSM / Farmcore.

## Turn-0 wheat trick (supervisor point 9) (23 Nov 2026)
The submitted team agent does NOT run the proposal's "buy 70 / sell 70" cycle. Its emitted
turn-0 market is buy 8 wheat, sell 3, buy 1 wheat seed (later layers rewrite the tape's
13 + 30/30 opening); over a whole game this is the only step that both buys and sells wheat.
Variants (only the turn-0 market changes; trackers reconciled): `wheat/wheat_variant.py`
- none: no cycle, buy only the net 5 wheat
- c70: proposal's cycle, buy 70 extra and sell them again in the same turn
288 games: 16 seeds (v4 test + dev + curve) x both seats x team / DSM / Farmcore. 0 errors.

| variant | vs team agent: gain [95% CI], W-T-L | vs DSM | vs Farmcore |
|---|---|---|---|
| none (no cycle) | 0 [0, 0], identical games | +1,259 [-916, +3,310] | 0, identical games |
| c70 (proposal) | -274 [-520, -1], 1-0-31 | +752 [-4,995, +5,666] | 0, identical games |

- The current "sell 3" does nothing vs the team agent or Farmcore (identical games).
- The 70-unit cycle hurts in the mirror match: at turn 0 it costs us 16 coins and saves the
  rival 16 (they buy into the same order slot), and we lose 31 of 32 mirror games.
- vs Farmcore the cycle buys and sells back at the same price: no effect at all.
- vs DSM both changes are inside noise.
- Conclusion: the wheat "market manipulation" gives no consistent advantage; drop it.

## Seat symmetry (affects every table)
Swapping seats gives identical banks in 75-90% of seed pairs (V3test, V4test, WHEAT). So
"16 games" per policy is mostly 8 independent seeds. The CIs are still valid (they resample
whole seeds with both seats together), but W-T-L counts overstate the sample size. Final
evaluation should add seeds rather than rely on seats.

## Standalone RL vs hybrid RL (supervisor's ladder), same v4 protocol
Standalone = learner picks a daily goal (CROP / LIVESTOCK / SELL / INVEST / HOLD) and the simple
executor (`hybrid/qlearning.py`) plays the whole game; no heuristic underneath. Each standalone
learner copies its hybrid twin's training seeds, opponent cycle, seats, reward, hyperparameters,
240 games and test seeds; only the action layer differs (`hybrid_v4/train_sa.py`, `sa_policy.py`).
9 learners x 240 games, 0 failures. Test: final policies, 8 test seeds x 2 seats x 3 opponents.

Mean final margin (mean of 3 replicas, 16 games each):

| algorithm | standalone vs team | hybrid vs team | standalone vs DSM | hybrid vs DSM | standalone vs Farmcore | hybrid vs Farmcore |
|---|---|---|---|---|---|---|
| Double DQN + market | -149,814 | +106 | -177,282 | -33,409 | -152,070 | -28,922 |
| Double DQN, no market | -151,967 | +158 | -172,539 | -33,133 | -153,456 | -28,062 |
| Tabular Q-learning | -169,922 | +231 | -186,693 | -33,274 | -167,291 | -30,272 |

- Standalone: 0 wins in 432 games. Every learner is 120k-157k worse than the team agent in the
  same seat (all 27 CIs far below 0).
- Learning curves are flat (`runs/sa_learning_curves.png`): about -165k vs the team agent at
  game 20 and at game 240. 240 games is not enough for a goal-level learner to find a farm
  economy; the heuristic's structure is what makes the agent competitive.
- Hybrid vs standalone, same algorithm: the gap is ~140k-170k coins in every cell.
- Within standalone, both DQN variants are ~15-20k better than Q-learning vs all opponents
  (point estimates); market inputs make no clear difference (as in v4).
- Answer to the research question at this budget: RL alone does not beat the heuristic; RL on
  top of the heuristic beats it vs the mirror (+26 to +264) but does not beat the simple rule
  fixed_2 (+332), and nothing changes the result vs DSM / Farmcore.
- Caveat: the standalone executor is a simple hand-written one (from the paper's earlier
  comparison); a richer action space or far more training might do better.

## Standalone control: executor with a fixed or random goal (23 Nov 2026)
`hybrid_v4/sa_fixed/goal_*.py`, stage SAfixed, test seeds, both seats, 3 opponents (288 games, 0 errors).
Change vs heuristic (team agent): always HOLD = always SELL (identical games) -149,363; CROP -158,172;
LIVESTOCK -152,856; INVEST -174,494; random allowed goal -163,703. Standalone learners: -144,342 to
-172,675 (families: DDQN market -149,814, DDQN no market -151,967, Q-learning -169,922).
- Only 1 of 9 learners beats "always HOLD"; the best family is level with it; Q-learning is below random.
- So the ~150k gap is the executor, not the RL; learning adds little or nothing at 240 games.
- Pooled family CIs: `python analyze_v4.py families` -> `runs/summary_families.json`.
- Paper tables: `python make_paper_tables.py` writes kaggriculture-paper/results_v4/*.tex.
- Own final banks (vs team agent): HOLD = SELL = exactly 3,000 (start money, never acts), CROP 2,112,
  LIVESTOCK 320, INVEST 1,688, random 4,371, best learner (sa_ddqn_market_1) ~4,358; team agent in
  mirror 99,210 and ~152,000 vs a passive player. The executor (6-tile patch, sells only on SELL days)
  barely earns money, so the standalone comparison tests the executor more than RL.
