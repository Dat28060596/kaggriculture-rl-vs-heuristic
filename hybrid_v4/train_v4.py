"""Train the v4 hybrid learners (Double DQN with/without market inputs, tabular Q-learning).

  python train_v4.py --prepare          freeze manifest + fresh seeds (once)
  python train_v4.py --train            train all learners in parallel (resumable)
  python train_v4.py --learner ID       train one learner (resumable)

Each training game runs in a fresh process (DSM / Farmcore cannot be loaded twice in one
process). Learner state is checkpointed after every game.
"""
import argparse
import concurrent.futures
import copy
import hashlib
import importlib.util
import json
import os
import random
import re
import secrets
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CAMPAIGN))
import benchmark  # noqa: E402  (campaign copy: engine loader)
from v4_policy import ACTIONS, FEATURE_SETS, HybridPolicy, export, lead, table_state  # noqa: E402
from experiment_runner import digest, load_policy  # noqa: E402

RUN = HERE / "run"
MANIFEST = RUN / "manifest.json"
OPPONENT_PATHS = {"original": str(HybridPolicy.__init__.__globals__["BASE"]),
                  "dsm": str(CAMPAIGN / "dsm_agent.py"), "farmcore": str(CAMPAIGN / "farmcore_agent.py")}
CYCLE = ["original"] * 6 + ["dsm", "farmcore"]
EPISODES = 240
SNAPSHOT_EVERY = 20
LEARNERS = ([{"id": f"ddqn_market_{r}", "kind": "ddqn", "features": "market", "replica": r} for r in range(3)]
            + [{"id": f"ddqn_nomarket_{r}", "kind": "ddqn", "features": "nomarket", "replica": r} for r in range(3)]
            + [{"id": f"qlearn_{r}", "kind": "qtable", "replica": r} for r in range(3)])
DDQN = {"learning_rate": .0003, "gamma": .99, "batch_size": 64, "capacity": 20000, "warmup": 128,
        "target_interval": 100, "epsilon": 1., "epsilon_min": .05, "decay": .98}
QL = {"alpha": .1, "gamma": .99, "epsilon": 1., "epsilon_min": .05, "decay": .98}
SOURCES = ["v4_policy.py", "train_v4.py", "../hybrid/selling_policy.py", "../hybrid/ddqn.py",
           "../hybrid/experiment_runner.py", "../benchmark.py", "../sim/kaggriculture.py"]


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def known_seeds():
    """Every integer of 5+ digits in earlier result/config files counts as already used."""
    roots = [CAMPAIGN / "runs", CAMPAIGN.parent / "kaggriculture-experiment-artifacts",
             CAMPAIGN.parent / "kaggriculture-paper",
             Path(os.environ.get("KAGGRICULTURE_TEAM_REPO", "team_repo")) / "kaggriculture_prize_lab/configs",
             Path(os.environ.get("KAGGRICULTURE_TEAM_REPO", "team_repo")) / "kaggriculture_prize_lab/results"]
    found, files = set(), 0
    for root in roots:
        if not root.exists():
            continue
        for pattern in ("*.json", "*.jsonl", "*.job"):
            for path in root.rglob(pattern):
                files += 1
                try:
                    found.update(int(x) for x in re.findall(r"(?<![\d.])\d{5,10}(?![\d.])",
                                                            path.read_text(encoding="utf-8", errors="ignore")))
                except OSError:
                    pass
    return found, files


def prepare():
    if MANIFEST.exists():
        raise SystemExit("manifest already frozen")
    RUN.mkdir(parents=True, exist_ok=True)
    forbidden, files = known_seeds()

    def take(n):
        out = []
        while len(out) < n:
            v = secrets.randbelow(2**31 - 1)
            if v not in forbidden:
                forbidden.add(v)
                out.append(v)
        return out

    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "design": "Daily selling mode on top of the unchanged team agent (modes: " + ", ".join(ACTIONS) + ").",
        "learners": LEARNERS, "episodes": EPISODES, "snapshot_every": SNAPSHOT_EVERY,
        "opponent_cycle": CYCLE, "seat_rule": "(episode + episode // 8) % 2",
        "reward": "daily change in (own bank - rival bank) / 3000, plus terminal +1 win / 0 tie / -1 loss",
        "features": {k: list(v) for k, v in FEATURE_SETS.items()},
        "qtable_state": "6 day blocks x 4 lead bands (<-2000, <0, <=2000, >2000) x 3 shed bands (<10, <=40, >40)",
        "ddqn": DDQN, "qlearning": QL, "device": "cpu",
        "training_seeds": {l["id"]: take(EPISODES) for l in LEARNERS},
        "seeds": {"curve": take(4), "development": take(4), "test": take(8)},
        "scanned_files": files,
        "base_sha256": digest(Path(OPPONENT_PATHS["original"])),
        "opponent_sha256": {k: digest(Path(v)) for k, v in OPPONENT_PATHS.items()},
        "source_sha256": {s: digest((HERE / s).resolve()) for s in SOURCES},
        "protocol": {
            "curve": "Every 20 episodes each learner's greedy policy plays the team agent on the 4 curve seeds, both seats.",
            "development": "Final policies, baseline and fixed rules play team / DSM / Farmcore on the 4 development seeds, both seats. Reported only; no learner is dropped or selected.",
            "test": "Run once after development: same policies on the 8 test seeds, both seats, vs team / DSM / Farmcore. All replicas reported. Score = points and bank margin minus the baseline on the same seed and seat; 95% CI resamples whole seeds.",
            "comparison": "Learned arms are compared with the fixed rules (fixed_1 surplus_above_10, fixed_2 sell_available) on the same games.",
        },
    }
    write_json(MANIFEST, manifest)
    print(f"manifest frozen; {len(forbidden)} excluded integers from {files} files")


def check_sources(manifest):
    for s, h in manifest["source_sha256"].items():
        if digest((HERE / s).resolve()) != h:
            raise RuntimeError(f"source changed since freeze: {s}")
    if digest(Path(OPPONENT_PATHS["original"])) != manifest["base_sha256"]:
        raise RuntimeError("team agent changed")


# ---------------------------------------------------------------- learners
def ddqn_backend(feature_set):
    spec = importlib.util.spec_from_file_location("v4_ddqn_backend", HERE.parent / "hybrid" / "ddqn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ACTIONS, module.FEATURES, module.SCHEMA = ACTIONS, FEATURE_SETS[feature_set], f"v4-{feature_set}"
    return module


class QTable:
    def __init__(self, seed, p):
        self.p, self.rng, self.epsilon, self.table, self.updates = p, random.Random(seed), p["epsilon"], {}, 0

    def values(self, s):
        return self.table.setdefault(s, [0.0] * len(ACTIONS))

    def choose(self, s, training):
        if training and self.rng.random() < self.epsilon:
            return self.rng.randrange(len(ACTIONS))
        v = self.values(s)
        return max(range(len(ACTIONS)), key=lambda i: (v[i], -i))

    def observe(self, s, a, r, s2, done):
        target = r if done else r + self.p["gamma"] * max(self.values(s2))
        q = self.values(s)
        q[a] += self.p["alpha"] * (target - q[a])
        self.updates += 1

    def end_episode(self):
        self.epsilon = max(self.p["epsilon_min"], self.epsilon * self.p["decay"])

    def dump(self):
        return {"table": self.table, "epsilon": self.epsilon, "rng": repr(self.rng.getstate()),
                "updates": self.updates}

    @classmethod
    def load(cls, seed, p, data):
        q = cls(seed, p)
        q.table, q.epsilon, q.updates = data["table"], data["epsilon"], data["updates"]
        q.rng.setstate(eval(data["rng"]))  # own file, written by dump()
        return q


# ---------------------------------------------------------------- one game
def play_episode(learner_cfg, episode, manifest):
    """Play training game number `episode` for one learner and update it (runs in its own process)."""
    import torch
    torch.set_num_threads(1)
    lid = learner_cfg["id"]
    folder = RUN / lid
    folder.mkdir(parents=True, exist_ok=True)
    seed_base = 1000 + learner_cfg["replica"] * 17 + (0 if learner_cfg["kind"] == "qtable" else
                                                       (1 if learner_cfg.get("features") == "market" else 2))
    ckpt = folder / ("checkpoint.pt" if learner_cfg["kind"] == "ddqn" else "checkpoint.json")
    history_path = folder / "history.json"
    history = json.loads(history_path.read_text())["history"] if history_path.exists() else []
    if len(history) != episode:
        raise RuntimeError(f"{lid}: expected episode {len(history)}, got {episode}")

    if learner_cfg["kind"] == "ddqn":
        module = ddqn_backend(learner_cfg["features"])
        if ckpt.exists():
            learner = module.DoubleDQN.restore(torch.load(ckpt, map_location="cpu", weights_only=False), "cpu")
        else:
            learner = module.DoubleDQN(seed=seed_base, device="cpu", **DDQN)
        pick = lambda s, train: learner.choose(s, list(range(len(ACTIONS))), training=train)  # noqa: E731
        learn = lambda s, a, r, s2, d: learner.observe(s, a, r, s2, [] if d else list(range(len(ACTIONS))), d)  # noqa: E731
    else:
        learner = (QTable.load(seed_base, QL, json.loads(ckpt.read_text())) if ckpt.exists()
                   else QTable(seed_base, QL))
        pick = lambda s, train: learner.choose(s, train)  # noqa: E731
        learn = learner.observe

    opponent = CYCLE[episode % len(CYCLE)]
    seat = (episode + episode // 8) % 2
    game_seed = manifest["training_seeds"][lid][episode]
    engine = benchmark.load_engine()
    config = benchmark.make_config(engine)
    env = benchmark.AttrDict(configuration=copy.deepcopy(config), info={"seed": game_seed}, done=False)
    states = [benchmark.AttrDict(observation=benchmark.AttrDict(step=0), action={}, status="ACTIVE", reward=0)
              for _ in range(2)]
    engine.interpreter(states, env)
    spec = ({"kind": "ddqn", "features": learner_cfg["features"], "layers": []}
            if learner_cfg["kind"] == "ddqn" else {"kind": "qtable", "table": {}})
    own = HybridPolicy(spec)  # executes the chosen mode; learner chooses it
    rival = load_policy(Path(OPPONENT_PATHS[opponent]), "v4_training_rival")

    started = time.perf_counter()
    turn, total, choices, losses = 0, 0.0, [0] * len(ACTIONS), []
    obs = states[seat].observation
    obs.step = 0
    state = own.state(obs)
    start_lead = 0.0
    while turn < 719:
        mode = pick(state, True)
        choices[mode] += 1
        day_start_lead = lead(states[seat].observation) if turn else 0.0
        while True:
            for p, s in enumerate(states):
                s.observation.step = turn
                s.action = (own.agent(s.observation, config, mode) if p == seat
                            else rival.agent(s.observation, config))
            engine.interpreter(states, env)
            turn += 1
            if turn % 24 == 0 or turn == 719:
                break
        obs = states[seat].observation
        obs.step = turn
        done = turn == 719
        now = lead(obs)
        reward = (now - day_start_lead) / 3000
        if done:
            reward += 1 if now > 0 else -1 if now < 0 else 0
        own.previous_lead = day_start_lead
        successor = own.state(obs)
        loss = learn(state, mode, reward, successor, done)
        if loss is not None:
            losses.append(loss)
        total += reward
        state = successor
    banks = [float(s.reward) for s in states]
    learner.end_episode()

    history.append({"episode": episode + 1, "seed": game_seed, "opponent": opponent, "seat": seat,
                    "bank": banks[seat], "opponent_bank": banks[1 - seat], "margin": banks[seat] - banks[1 - seat],
                    "reward": total, "choices": choices, "epsilon": learner.epsilon,
                    "mean_loss": statistics.mean(losses) if losses else None,
                    "changed_actions": own.report["changed_actions"],
                    "seconds": time.perf_counter() - started})
    if learner_cfg["kind"] == "ddqn":
        tmp = ckpt.with_suffix(".tmp")
        torch.save(learner.snapshot(), tmp)
        tmp.replace(ckpt)
        layers = learner.layers()
    else:
        write_json(ckpt, learner.dump())
    write_json(history_path, {"learner": learner_cfg, "history": history})
    if (episode + 1) % SNAPSHOT_EVERY == 0 or episode + 1 == EPISODES:
        snap = ({"kind": "ddqn", "features": learner_cfg["features"], "layers": layers}
                if learner_cfg["kind"] == "ddqn" else {"kind": "qtable", "table": learner.table})
        export(snap, folder / "snapshots", f"ep{episode + 1:03d}")
    return history[-1]


def train_learner(lid, manifest):
    cfg = next(l for l in LEARNERS if l["id"] == lid)
    folder = RUN / lid
    log = (RUN / f"{lid}.log").open("a", buffering=1)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    while True:
        hp = folder / "history.json"
        done = len(json.loads(hp.read_text())["history"]) if hp.exists() else 0
        if done >= EPISODES:
            break
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--episode", lid, str(done)],
                                cwd=HERE, env=env, capture_output=True, text=True, timeout=900)
        if result.returncode != 0:
            log.write(f"episode {done} FAILED\n{result.stderr[-3000:]}\n")
            raise RuntimeError(f"{lid} episode {done} failed; see {lid}.log")
        log.write(result.stdout)
    log.close()
    return lid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--learner")
    ap.add_argument("--only", nargs="*", help="with --train: subset of learner ids")
    ap.add_argument("--episode", nargs=2)
    args = ap.parse_args()
    if args.prepare:
        prepare()
        return
    manifest = json.loads(MANIFEST.read_text())
    check_sources(manifest)
    if args.episode:
        lid, ep = args.episode[0], int(args.episode[1])
        cfg = next(l for l in LEARNERS if l["id"] == lid)
        h = play_episode(cfg, ep, manifest)
        print(json.dumps({k: h[k] for k in ("episode", "opponent", "seat", "margin", "reward", "choices",
                                            "epsilon")}), flush=True)
        return
    if args.learner:
        train_learner(args.learner, manifest)
        return
    if args.train:
        ids = args.only or [l["id"] for l in LEARNERS]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
            for f in concurrent.futures.as_completed([pool.submit(train_learner, i, manifest) for i in ids]):
                print("finished", f.result(), flush=True)


if __name__ == "__main__":
    main()
