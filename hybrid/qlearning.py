"""Tabular daily strategy learning with a deterministic Kaggriculture executor.

Original implementation of standard Q-learning; reference repositories and
implementation differences are recorded in qlearning_README.md.
"""
from bisect import bisect_right
import json
import math
import random

ACTIONS = ("CROP", "LIVESTOCK", "SELL", "INVEST", "HOLD")
FEATURES = ("day_group", "bank", "shed_load", "crops", "animals", "seeds",
            "carrot_price", "egg_price", "bank_lead")
SCHEMA = "kaggriculture-daily-q-v1"
PRODUCTS = ("WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON", "EGG", "MILK", "WOOL", "FERTILIZER")
CROPS = {"WHEAT": (10, 2, 4, 6), "CARROT": (20, 2, 3, 4)}


def features(obs):
    farm = obs["farms"][obs["player"]]
    tiles = [tile for row in farm["tiles"] for tile in row if isinstance(tile, dict)]
    prices = obs["market"]["prices"]
    private = obs["private"]
    return (min(5, obs["day"] // 5),
            bisect_right((1000, 3000, 6000, 12000), farm["money"]),
            bisect_right((1, 20, 60), sum(private["shed"].values())),
            bisect_right((1, 3, 6), sum(t.get("kind") == "PLANT" for t in tiles)),
            min(2, sum("animal" in t for t in tiles)),
            bisect_right((1, 5), sum(private["seeds"].values())),
            bisect_right((28, 42), prices["CARROT"]),
            bisect_right((40, 60), prices["EGG"]),
            bisect_right((-100, 100), farm["money"] - obs["farms"][1 - obs["player"]]["money"]))


def allowed_actions(obs, configuration=None):
    """Mask unavailable goals using only the acting player's observation."""
    farm = obs["farms"][obs["player"]]
    private = obs["private"]
    tiles = [t for row in farm["tiles"] for t in row]
    plots = [t for t in tiles if isinstance(t, dict)]
    choices = [4]
    if any(private["shed"].get(p, 0) or any(inv.get(p, 0) for inv in private["inventories"]) for p in PRODUCTS):
        choices.append(2)
    if farm["money"] >= 10 or sum(private["seeds"].values()) or any(t.get("kind") == "PLANT" for t in plots):
        choices.append(0)
    if farm["money"] >= 300 or private["shed"].get("GOOSE", 0) or any(t.get("kind") == "COOP" for t in plots):
        choices.append(1)
    cost_mult = (configuration or {}).get("farmHandCostMult", 1)
    if len(farm["hands"]) < 3 and farm["money"] >= max(1, cost_mult):
        choices.append(3)
    return sorted(choices)


class QTable:
    def __init__(self, seed=0, alpha=.1, gamma=.99, epsilon=1., epsilon_min=.05, decay=.98):
        if not (0 < alpha <= 1 and 0 <= gamma <= 1 and 0 <= epsilon_min <= epsilon <= 1 and 0 < decay <= 1):
            raise ValueError("Invalid Q-learning hyperparameters")
        self.alpha, self.gamma = alpha, gamma
        self.epsilon, self.epsilon_min, self.decay = epsilon, epsilon_min, decay
        self.rng = random.Random(seed)
        self.q = {}
        self.updates = 0

    def choose(self, state, allowed, training=False):
        if not allowed or any(a not in range(len(ACTIONS)) for a in allowed):
            raise ValueError("At least one valid strategic action is required")
        if training and self.rng.random() < self.epsilon:
            return self.rng.choice(allowed)
        row = self.q.get(tuple(state), [0.] * len(ACTIONS))
        best = max(row[a] for a in allowed)
        tied = [a for a in allowed if row[a] == best]
        return self.rng.choice(tied) if training else tied[0]

    def update(self, state, action, reward, next_state, next_allowed, done):
        if action not in range(len(ACTIONS)) or not math.isfinite(reward):
            raise ValueError("Invalid action or non-finite reward")
        row = self.q.setdefault(tuple(state), [0.] * len(ACTIONS))
        if not done and not next_allowed:
            raise ValueError("Nonterminal next state requires an action mask")
        next_row = self.q.get(tuple(next_state), [0.] * len(ACTIONS))
        future = 0. if done else max(next_row[a] for a in next_allowed)
        error = reward + self.gamma * future - row[action]
        row[action] += self.alpha * error
        self.updates += 1
        return error

    def end_episode(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.decay)

    def snapshot(self):
        return {"schema": SCHEMA, "actions": ACTIONS, "features": FEATURES,
                "alpha": self.alpha, "gamma": self.gamma, "epsilon": self.epsilon,
                "epsilon_min": self.epsilon_min, "decay": self.decay,
                "updates": self.updates, "rng_state": self.rng.getstate(),
                "q": {",".join(map(str, key)): row for key, row in sorted(self.q.items())}}

    @classmethod
    def restore(cls, data):
        if data.get("schema") != SCHEMA or tuple(data.get("actions", ())) != ACTIONS or tuple(data.get("features", ())) != FEATURES:
            raise ValueError("Incompatible Q-table schema")
        table = cls(alpha=data["alpha"], gamma=data["gamma"], epsilon=data["epsilon"],
                    epsilon_min=data["epsilon_min"], decay=data["decay"])
        for key, row in data["q"].items():
            state = tuple(map(int, key.split(",")))
            if len(state) != len(FEATURES) or len(row) != len(ACTIONS) or not all(math.isfinite(x) for x in row):
                raise ValueError("Invalid Q-table state or row")
            table.q[state] = list(row)
        version, state, gaussian = data["rng_state"]
        table.rng.setstate((version, tuple(state), gaussian))
        table.updates = int(data["updates"])
        return table


def _distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _move(position, target):
    if position[0] != target[0]:
        return ["EAST" if position[0] < target[0] else "WEST"]
    if position[1] != target[1]:
        return ["SOUTH" if position[1] < target[1] else "NORTH"]
    return ["PASS"]


def execute(obs, configuration, goal):
    """Maintain existing assets and execute one daily economic priority."""
    if goal not in range(len(ACTIONS)):
        raise ValueError("Unknown strategic goal")
    farm = obs["farms"][obs["player"]]
    private = obs["private"]
    board, day = farm["tiles"], obs["day"]
    half = len(board) // 2
    access = [(half - 1, half - 1), (half, half - 1), (half - 1, half), (half, half)]
    cells = [(x, y) for y, row in enumerate(board) for x, tile in enumerate(row) if tile != "LOCKED"]
    # shortcut: a small local production patch and geese only; broaden the executor for stronger baselines.
    patch = sorted(cells, key=lambda pos: (min(_distance(pos, a) for a in access), pos[1], pos[0]))[:6]
    prices = obs["market"]["prices"]
    crop = max(CROPS, key=lambda c: (CROPS[c][3] * prices[c] - CROPS[c][0]) / CROPS[c][2])
    available_seeds = dict(private["seeds"])
    available_shed = dict(private["shed"])
    animals = [(x, y) for x, y in cells if isinstance(board[y][x], dict) and "animal" in board[y][x]]
    empty_coops = [(x, y) for x, y in cells if board[y][x] == {"kind": "COOP"}]
    unfed = [pos for pos in animals if not board[pos[1]][pos[0]]["fed_today"]]
    jobs = []
    for x, y in cells:
        tile = board[y][x]
        if isinstance(tile, dict) and tile.get("kind") == "PLANT":
            first = {"WHEAT": 2, "CARROT": 2, "TOMATO": 8, "STRAWBERRY": 10, "MELON": 10}[tile["crop"]]
            if tile.get("yield_units", 0) and day - tile["planted_day"] >= first:
                jobs.append((1, (x, y), ["HARVEST"]))
            elif not tile["watered_today"]:
                jobs.append((0, (x, y), ["WATER"]))
        elif isinstance(tile, dict) and "animal" in tile:
            if tile.get("yield_units", 0):
                jobs.append((1, (x, y), ["HARVEST"]))
            elif tile["fed_today"] and not tile["cared_today"]:
                jobs.append((3, (x, y), ["CARE"]))
        elif (x, y) in patch and goal in (0, 3) and tile is None:
            jobs.append((5, (x, y), ["PLANT", crop]))
        elif (x, y) in patch and goal in (0, 1, 3) and isinstance(tile, dict) and tile.get("kind") == "WEED":
            jobs.append((4, (x, y), ["DIG"]))
        elif (x, y) in patch and goal == 1 and tile is None and len(animals) + len(empty_coops) < 2:
            jobs.append((5, (x, y), ["BUILD_COOP"]))

    claimed, commands = set(), []
    construction = len(animals) + len(empty_coops)
    for index, pos in enumerate([farm["farmer"], *farm["hands"]]):
        pos = tuple(pos)
        inv = private["inventories"][index]
        nearest_shed = min(access, key=lambda target: (_distance(pos, target), target))
        target, command = pos, ["PASS"]
        goose_targets = [p for p in empty_coops if p not in claimed]
        feed_targets = [p for p in unfed if p not in claimed]
        if inv.get("GOOSE", 0) and goose_targets:
            target = min(goose_targets, key=lambda p: (_distance(pos, p), p))
            command = ["PLACE", "GOOSE"]
        elif inv.get("WHEAT", 0) and feed_targets:
            target = min(feed_targets, key=lambda p: (_distance(pos, p), p))
            command = ["FEED"]
        elif any(q > 0 for q in inv.values()):
            target, command = nearest_shed, ["DROP"]
        elif goal == 1 and goose_targets and available_shed.get("GOOSE", 0):
            target, command = nearest_shed, ["PICKUP", "GOOSE", 1]
            if pos == target:
                available_shed["GOOSE"] -= 1
        elif feed_targets and available_shed.get("WHEAT", 0):
            target, command = nearest_shed, ["PICKUP", "WHEAT", 1]
            if pos == target:
                available_shed["WHEAT"] -= 1
        else:
            candidates = [(priority, p, cmd) for priority, p, cmd in jobs if p not in claimed
                          and (cmd[0] != "PLANT" or available_seeds.get(crop, 0) > 0)
                          and (cmd[0] != "BUILD_COOP" or construction < 2)]
            if candidates:
                _, target, command = min(candidates, key=lambda job: (job[0], _distance(pos, job[1]), job[1]))
                if command[0] == "PLANT" and pos == target:
                    available_seeds[crop] -= 1
                if command[0] == "BUILD_COOP":
                    construction += 1
        if command[0] not in ("PICKUP", "DROP", "PASS"):
            claimed.add(target)
        commands.append(command if pos == target else _move(pos, target))

    market, cash = [], farm["money"]
    if goal == 2:
        market = [["SELL", item, private["shed"].get(item, 0)] for item in PRODUCTS if private["shed"].get(item, 0) > 0]
    if unfed and sum(inv.get("WHEAT", 0) for inv in private["inventories"]) + private["shed"].get("WHEAT", 0) < len(unfed):
        # Market quotes can move during execution; only the simulator determines actual fills.
        if cash >= 2 * prices["WHEAT"] + 1:
            market.append(["BUY_PRODUCT", "WHEAT", 1])
            cash -= 2 * prices["WHEAT"] + 1
    if goal in (0, 3):
        need = min(6, sum(board[y][x] is None for x, y in patch)) - private["seeds"].get(crop, 0)
        quantity = min(max(0, need), int(cash // CROPS[crop][0]))
        if quantity:
            market.append(["BUY_SEED", crop, quantity])
            cash -= quantity * CROPS[crop][0]
    if goal == 1 and empty_coops and private["shed"].get("GOOSE", 0) == 0 and not any(inv.get("GOOSE", 0) for inv in private["inventories"]):
        if cash >= 300 and sum(private["shed"].values()) < configuration.get("shedCapacity", 100):
            market.append(["BUY_ANIMAL", "GOOSE", 1])
            cash -= 300
    if goal == 3 and len(farm["hands"]) < 3:
        a, b = 1, 1
        for _ in range(farm["hires_today"]):
            a, b = b, a + b
        if cash >= a * configuration.get("farmHandCostMult", 1):
            market.append(["HIRE"])
    return {"farmer": commands[0], "hands": commands[1:],
            "market": market[:configuration.get("maxMarketOrdersPerTurn", 10)]}


class StrategicPolicy:
    def __init__(self, table):
        self.table = table
        self.day = None
        self.last_step = -1
        self.goal = 4

    def agent(self, observation, configuration=None):
        configuration = configuration or {}
        step = observation["step"]
        if step <= self.last_step:
            self.day = None
        if self.day != observation["day"]:
            self.goal = self.table.choose(features(observation), allowed_actions(observation, configuration))
            self.day = observation["day"]
        self.last_step = step
        return execute(observation, configuration, self.goal)
