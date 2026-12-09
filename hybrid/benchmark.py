from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import statistics
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent

class AttrDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    __setattr__ = dict.__setitem__


def load_engine():
    package = types.ModuleType("kaggle_environments")
    utils = types.ModuleType("kaggle_environments.utils")
    utils.resolve_episode_seed = lambda env: env.info.get("seed", 0)
    package.utils = utils
    sys.modules["kaggle_environments"] = package
    sys.modules["kaggle_environments.utils"] = utils
    spec = importlib.util.spec_from_file_location("kaggriculture_engine", ROOT / "sim" / "kaggriculture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_agent(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "agents" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_config(engine):
    defaults = {
        key: value["default"]
        for key, value in engine.specification["configuration"].items()
        if isinstance(value, dict) and "default" in value
    }
    defaults.update(episodeSteps=720, actTimeout=1, startingMoney=3000)
    return AttrDict(defaults)


def play(engine, config, agents, seed, seats):
    env = AttrDict(configuration=copy.deepcopy(config), info={"seed": seed}, done=False)
    states = [AttrDict(observation=AttrDict(step=0), action={}, status="ACTIVE", reward=0) for _ in range(2)]
    engine.interpreter(states, env)
    timings = [[], []]
    for step in range(719):
        for player in range(2):
            state = states[player]
            state.observation.step = step
            observation = copy.deepcopy(state.observation)
            start = time.perf_counter()
            state.action = agents[seats[player]].agent(observation, env.configuration)
            timings[player].append(time.perf_counter() - start)
        engine.interpreter(states, env)
    balances = [float(state.reward) for state in states]
    return {
        "seed": seed,
        "seats": seats,
        "balances": balances,
        "winner": "tie" if balances[0] == balances[1] else seats[balances.index(max(balances))],
        "steps": 719,
        "mean_action_seconds": [statistics.mean(values) for values in timings],
        "p99_action_seconds": [sorted(values)[math.ceil(0.99 * len(values)) - 1] for values in timings],
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Matched-seed, seat-swapped Kaggriculture benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--output", type=Path, default=ROOT / "results.json")
    args = parser.parse_args()

    engine = load_engine()
    config = make_config(engine)
    agents = {
        "V45": load_agent("agent_v45", "v45.py"),
        "EXP260": load_agent("agent_exp260", "exp260.py"),
    }
    games = []
    for seed in args.seeds:
        for seats in (("V45", "EXP260"), ("EXP260", "V45")):
            result = play(engine, config, agents, seed, seats)
            games.append(result)
            print(json.dumps(result), flush=True)
    payload = {
        "environment": "Kaggriculture 1.32.7",
        "configuration": dict(config),
        "seed_protocol": "each seed run twice with agent seat order reversed",
        "agents": {
            name: {"file": str((ROOT / "agents" / filename).relative_to(ROOT)), "sha256": sha256(ROOT / "agents" / filename)}
            for name, filename in (("V45", "v45.py"), ("EXP260", "exp260.py"))
        },
        "engine_sha256": sha256(ROOT / "sim" / "kaggriculture.py"),
        "games": games,
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    margins = []
    wins = {"V45": 0, "EXP260": 0, "tie": 0}
    final_balances = {"V45": [], "EXP260": []}
    for game in games:
        for player, name in enumerate(game["seats"]):
            final_balances[name].append(game["balances"][player])
        wins[game["winner"]] += 1
    for seed in args.seeds:
        pair = [game for game in games if game["seed"] == seed]
        margins.append(statistics.mean(
            game["balances"][game["seats"].index("V45")] - game["balances"][game["seats"].index("EXP260")]
            for game in pair
        ))
    summary = {
        "games": len(games), "seeds": len(args.seeds), "wins": wins,
        "V45_mean_bank": statistics.mean(final_balances["V45"]),
        "EXP260_mean_bank": statistics.mean(final_balances["EXP260"]),
        "mean_paired_bank_margin_V45_minus_EXP260": statistics.mean(margins),
        "paired_seed_margins": margins,
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY " + json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
