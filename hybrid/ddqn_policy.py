"""Numerical observations and portable Double DQN inference (standard library)."""
import math

from qlearning import ACTIONS, allowed_actions, execute

FEATURES = ("day", "bank", "shed_load", "crops", "animals", "seeds",
            "carrot_price", "egg_price", "bank_lead")
SCHEMA = "kaggriculture-daily-ddqn-v1"


def features(obs):
    farm = obs["farms"][obs["player"]]
    tiles = [t for row in farm["tiles"] for t in row if isinstance(t, dict)]
    private, prices = obs["private"], obs["market"]["prices"]
    values = (obs["day"] / 29, farm["money"] / 6000,
              sum(private["shed"].values()) / 100,
              sum(t.get("kind") == "PLANT" for t in tiles) / 6,
              sum("animal" in t for t in tiles) / 2,
              sum(private["seeds"].values()) / 6,
              prices["CARROT"] / 40, prices["EGG"] / 50,
              (farm["money"] - obs["farms"][1 - obs["player"]]["money"]) / 6000)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite observation feature")
    return tuple(max(-5., min(5., v)) for v in values)


def q_values(state, layers):
    values = state
    for i, (weights, biases) in enumerate(layers):
        values = [sum(w * x for w, x in zip(row, values)) + b for row, b in zip(weights, biases)]
        if i < len(layers) - 1:
            values = [max(0., value) for value in values]
    return values


class Policy:
    def __init__(self, layers):
        self.layers = layers
        self.last_step, self.day, self.goal = -1, None, 4

    def agent(self, observation, configuration=None):
        step = observation["step"]
        if step <= self.last_step:
            self.day = None
        if self.day != observation["day"]:
            values = q_values(features(observation), self.layers)
            self.goal = max(allowed_actions(observation, configuration), key=lambda a: (values[a], -a))
            self.day = observation["day"]
        self.last_step = step
        return execute(observation, configuration or {}, self.goal)
