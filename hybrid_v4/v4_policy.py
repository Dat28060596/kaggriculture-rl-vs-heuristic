"""v4 hybrid: a daily selling choice on top of the unchanged team agent.

Three selling modes (same as v3):
  0 original          - submit exactly what the team agent chose
  1 surplus_above_10  - also sell the 7 sale products above a 10-unit reserve
  2 sell_available    - also sell all projected stock of the 7 sale products
The team agent still makes every unit, buying and planting decision.

Policy kinds:
  ddqn     - small MLP (Double DQN), inputs either 'market' (29) or 'nomarket' (15) features
  qtable   - tabular Q-learning on a coarse 72-state grid
  forced   - always one mode (fixed rules and the baseline)
"""
import os
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hybrid"))
from selling_policy import ITEMS, ACTIONS, change_sales  # noqa: E402  (v3 code, unchanged)
from experiment_runner import digest, load_policy  # noqa: E402

BASE = Path(os.environ.get("KAGGRICULTURE_TEAM_REPO", "team_repo")) / "kaggriculture_prize_lab/build/antimeta_guarded/main.py"
BASE_HASH = "d34e00accf21c323423af311fc8b787947b1a9aa04cb02da74f3fd4b361311ee"

OWN = ("day", "bank", "bank_lead", "shed_load", "recent_lead_change", "wheat", "fertilizer", "animals",
       *(f"stock_{p}" for p in ITEMS))
MARKET = (*(f"price_{p}" for p in ITEMS), *(f"market_inventory_{p}" for p in ITEMS))
FEATURE_SETS = {"market": OWN + MARKET, "nomarket": OWN}


def lead(obs):
    farms = obs["farms"]
    return farms[obs["player"]]["money"] - farms[1 - obs["player"]]["money"]


def features(obs, previous_lead, feature_set):
    own = obs["farms"][obs["player"]]
    shed, market = obs["private"]["shed"], obs["market"]
    animals = sum(isinstance(t, dict) and "animal" in t for row in own["tiles"] for t in row)
    values = [obs["step"] // 24 / 29, own["money"] / 100000, lead(obs) / 100000,
              sum(shed.values()) / 100,
              0. if previous_lead is None else (lead(obs) - previous_lead) / 10000,
              shed.get("WHEAT", 0) / 100, shed.get("FERTILIZER", 0) / 100, animals / 25,
              *(shed.get(p, 0) / 100 for p in ITEMS)]
    if feature_set == "market":
        values += [*(market["prices"][p] / 100 for p in ITEMS),
                   *(market["inventory"][p] / 10000 for p in ITEMS)]
    if len(values) != len(FEATURE_SETS[feature_set]) or not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid v4 features")
    return tuple(max(-10., min(10., v)) for v in values)


def table_state(obs):
    """Coarse state for tabular Q-learning: 6 day blocks x 4 lead bands x 3 shed bands = 72."""
    day_block = min(5, (obs["step"] // 24) // 5)
    gap = lead(obs)
    lead_band = 0 if gap < -2000 else 1 if gap < 0 else 2 if gap <= 2000 else 3
    load = sum(obs["private"]["shed"].values())
    shed_band = 0 if load < 10 else 1 if load <= 40 else 2
    return f"{day_block}-{lead_band}-{shed_band}"


def mlp(state, layers):
    values = list(state)
    for i, (weights, biases) in enumerate(layers):
        values = [sum(w * x for w, x in zip(row, values)) + b for row, b in zip(weights, biases)]
        if i < len(layers) - 1:
            values = [max(0., v) for v in values]
    return values


def greedy(values):
    return max(range(len(ACTIONS)), key=lambda i: (values[i], -i))


class HybridPolicy:
    """spec: {'kind': 'forced', 'mode': k} | {'kind': 'ddqn', 'features': fs, 'layers': [...]}
             | {'kind': 'qtable', 'table': {state: [q0, q1, q2]}}"""

    def __init__(self, spec):
        if digest(BASE) != BASE_HASH:
            raise ValueError("team agent changed")
        self.base = load_policy(BASE, "v4_team_instance")
        self.spec = spec
        self.day, self.previous_lead, self.last_step, self.mode = None, None, -1, 0
        self.report = {"changed_actions": 0, "calls": 0, **{f"days_{a}": 0 for a in ACTIONS}}

    def state(self, obs):
        if self.spec["kind"] == "qtable":
            return table_state(obs)
        return features(obs, self.previous_lead, self.spec.get("features", "market"))

    def choose(self, obs):
        kind = self.spec["kind"]
        if kind == "forced":
            return self.spec["mode"]
        if kind == "ddqn":
            return greedy(mlp(self.state(obs), self.spec["layers"]))
        if kind == "qtable":
            return greedy(self.spec["table"].get(table_state(obs), [0.0] * len(ACTIONS)))
        raise ValueError(kind)

    def agent(self, obs, configuration=None, mode=None):
        if obs["step"] <= self.last_step:
            raise ValueError("Use a fresh HybridPolicy for each game")
        day = obs["step"] // 24
        if self.day != day:
            self.mode = mode if mode is not None else self.choose(obs)
            self.report["days_" + ACTIONS[self.mode]] += 1
            self.previous_lead = lead(obs)
            self.day = day
        original = self.base.agent(obs, configuration)
        action = original
        if self.mode:
            stock = self.base.projected_shed(original, self.base.FarmView(obs))
            limit = (configuration or {}).get("maxMarketOrdersPerTurn", 10)
            action = change_sales(original, stock, self.mode, limit)
            if action != original:
                self.base._v3_reconcile_trackers(obs, action)  # team agent must see the real action
                self.report["changed_actions"] += 1
        self.last_step = obs["step"]
        self.report["calls"] += 1
        return action


AGENT_TEMPLATE = '''"""Frozen v4 policy {pid}. Generated by train_v4.py."""
import json, sys
from pathlib import Path
sys.path.insert(0, {here!r})
from v4_policy import HybridPolicy
from experiment_runner import digest
_SPEC_PATH = Path({spec!r})
assert digest(_SPEC_PATH) == {sha!r}
_SPEC = json.loads(_SPEC_PATH.read_text())
_INSTANCES = {{}}
def agent(observation, configuration=None):
    player = observation["player"]
    if player not in _INSTANCES or observation["step"] <= _INSTANCES[player].last_step:
        _INSTANCES[player] = HybridPolicy(_SPEC)
    return _INSTANCES[player].agent(observation, configuration)
'''


def export(spec, folder, pid):
    """Write spec JSON + a loader file; return the loader path."""
    import json
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    spec_path = folder / f"{pid}.spec.json"
    spec_path.write_text(json.dumps(spec, allow_nan=False), encoding="utf-8")
    agent_path = folder / f"{pid}.py"
    agent_path.write_text(AGENT_TEMPLATE.format(pid=pid, here=str(HERE), spec=str(spec_path),
                                                sha=digest(spec_path)), encoding="utf-8")
    return agent_path
