"""Double DQN: online selection, frozen-target evaluation (van Hasselt et al.)."""
import copy
import math
import random
from collections import deque

import torch
from torch import nn

from ddqn_policy import FEATURES, SCHEMA
from qlearning import ACTIONS


def network():
    return nn.Sequential(nn.Linear(len(FEATURES), 64), nn.ReLU(),
                         nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, len(ACTIONS)))


@torch.no_grad()
def double_targets(online, target, next_states, rewards, dones, masks, gamma):
    """Equation (Double DQN), with legal goals and absorbing terminal states."""
    if torch.any(~masks.any(dim=1) & ~dones):
        raise ValueError("Nonterminal successor needs a legal action")
    selected = online(next_states).masked_fill(~masks, -torch.inf).argmax(dim=1, keepdim=True)
    evaluated = target(next_states).gather(1, selected).squeeze(1)
    return rewards + gamma * torch.where(dones, torch.zeros_like(evaluated), evaluated)


class DoubleDQN:
    def __init__(self, seed=0, device="cpu", learning_rate=.001, gamma=.99,
                 batch_size=64, capacity=20000, warmup=256, target_interval=250,
                 epsilon=1., epsilon_min=.05, decay=.98):
        if (not 0 < learning_rate or not math.isfinite(learning_rate) or not 0 <= gamma <= 1
                or not 0 <= epsilon_min <= epsilon <= 1 or not 0 < decay <= 1
                or batch_size < 1 or capacity < batch_size or not batch_size <= warmup <= capacity
                or target_interval < 1):
            raise ValueError("Invalid Double DQN hyperparameters")
        self.parameters = dict(learning_rate=learning_rate, gamma=gamma, batch_size=batch_size,
                               capacity=capacity, warmup=warmup, target_interval=target_interval,
                               epsilon_min=epsilon_min, decay=decay)
        self.device = torch.device(device)
        # Initialization and replay sampling have independent, reproducible RNGs.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.online = network().to(self.device)
        self.target = copy.deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate, foreach=False)
        self.replay = deque(maxlen=capacity)
        self.rng, self.epsilon = random.Random(seed), epsilon
        self.steps, self.updates = 0, 0

    def choose(self, state, allowed, training=False):
        if not allowed or any(a not in range(len(ACTIONS)) for a in allowed):
            raise ValueError("At least one legal strategic goal is required")
        if training and self.rng.random() < self.epsilon:
            return self.rng.choice(allowed)
        with torch.no_grad():
            row = self.online(torch.tensor(state, dtype=torch.float32, device=self.device)).tolist()
        return max(allowed, key=lambda a: (row[a], -a))

    def observe(self, state, action, reward, next_state, next_allowed, done):
        if (len(state) != len(FEATURES) or len(next_state) != len(FEATURES)
                or not all(math.isfinite(x) for x in (*state, *next_state, reward))
                or action not in range(len(ACTIONS)) or any(a not in range(len(ACTIONS)) for a in next_allowed)
                or (not done and not next_allowed)):
            raise ValueError("Invalid replay transition")
        self.replay.append((tuple(state), action, reward, tuple(next_state), bool(done),
                            tuple(a in next_allowed for a in range(len(ACTIONS)))))
        self.steps += 1
        if len(self.replay) < self.parameters["warmup"]:
            return None
        batch = self.rng.sample(list(self.replay), self.parameters["batch_size"])
        states, actions, rewards, successors, dones, masks = zip(*batch)
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        successors = torch.tensor(successors, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.bool, device=self.device)
        masks = torch.tensor(masks, dtype=torch.bool, device=self.device)
        targets = double_targets(self.online, self.target, successors, rewards, dones, masks, self.parameters["gamma"])
        predictions = self.online(states).gather(1, actions[:, None]).squeeze(1)
        # Gather trains only the played action; this is equivalent to zero errors on other outputs.
        loss = nn.functional.mse_loss(predictions, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite Double DQN loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10., error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.parameters["target_interval"] == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()

    def end_episode(self):
        self.epsilon = max(self.parameters["epsilon_min"], self.epsilon * self.parameters["decay"])

    def layers(self):
        return [(layer.weight.detach().cpu().tolist(), layer.bias.detach().cpu().tolist())
                for layer in self.online if isinstance(layer, nn.Linear)]

    def snapshot(self):
        return {"schema": SCHEMA, "features": FEATURES, "actions": ACTIONS,
                "parameters": self.parameters, "epsilon": self.epsilon,
                "online": self.online.state_dict(), "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(), "replay": list(self.replay),
                "rng_state": self.rng.getstate(), "steps": self.steps, "updates": self.updates}

    @classmethod
    def restore(cls, data, device="cpu"):
        if (data.get("schema") != SCHEMA or tuple(data.get("features", ())) != FEATURES
                or tuple(data.get("actions", ())) != ACTIONS):
            raise ValueError("Incompatible Double DQN checkpoint")
        learner = cls(device=device, epsilon=data["epsilon"], **data["parameters"])
        learner.online.load_state_dict(data["online"])
        learner.target.load_state_dict(data["target"])
        learner.optimizer.load_state_dict(data["optimizer"])
        learner.replay.extend(data["replay"])
        learner.rng.setstate(data["rng_state"])
        learner.steps, learner.updates = data["steps"], data["updates"]
        return learner
