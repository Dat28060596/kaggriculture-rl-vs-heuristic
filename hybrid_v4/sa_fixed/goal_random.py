"""Standalone executor with a fixed daily goal (uniform random over allowed goals); no learning. Control for train_sa.py."""
import random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa_policy import StandalonePolicy, allowed_actions
_INSTANCES = {}
def agent(observation, configuration=None):
    player = observation["player"]
    if player not in _INSTANCES or observation["step"] <= _INSTANCES[player].last_step:
        _INSTANCES[player] = StandalonePolicy({"kind": "fixed"})
        _INSTANCES[player].rng = random.Random(12345 + player)
    p = _INSTANCES[player]
    goal = None
    if goal is None and observation["step"] // 24 != p.day:
        goal = p.rng.choice(allowed_actions(observation, configuration or {}))
    elif goal is None:
        goal = p.goal
    return p.agent(observation, configuration, goal)
