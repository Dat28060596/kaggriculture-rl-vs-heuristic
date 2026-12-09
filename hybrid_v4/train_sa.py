"""Train the standalone learners under the exact v4 protocol (supervisor ablation).

Same as train_v4.py except the action layer: 5 daily goals run by the simple executor instead
of 3 selling modes on top of the team agent. Each standalone learner reuses the training game
seeds, opponent cycle, seats, reward, hyperparameters, episode count and evaluation seeds of
its v4 hybrid twin (sa_ddqn_market_1 <-> ddqn_market_1, ...).

  python train_sa.py --prepare
  python train_sa.py --train
"""
import argparse
import concurrent.futures
import copy
import importlib.util
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CAMPAIGN))
import benchmark  # noqa: E402
from sa_policy import GOALS, StandalonePolicy, allowed_actions, export  # noqa: E402
from v4_policy import FEATURE_SETS, lead  # noqa: E402
from experiment_runner import digest, load_policy  # noqa: E402
import train_v4 as V4  # noqa: E402  (constants only: CYCLE, EPISODES, DDQN, QL, opponents)

RUN = HERE / "run_sa"
MANIFEST = RUN / "manifest.json"
LEARNERS = ([{"id": f"sa_ddqn_market_{r}", "kind": "ddqn", "features": "market", "replica": r,
              "twin": f"ddqn_market_{r}"} for r in range(3)]
            + [{"id": f"sa_ddqn_nomarket_{r}", "kind": "ddqn", "features": "nomarket", "replica": r,
                "twin": f"ddqn_nomarket_{r}"} for r in range(3)]
            + [{"id": f"sa_qlearn_{r}", "kind": "qtable", "replica": r, "twin": f"qlearn_{r}"} for r in range(3)])
SOURCES = ["sa_policy.py", "train_sa.py", "v4_policy.py", "train_v4.py", "../hybrid/qlearning.py",
           "../hybrid/ddqn.py", "../hybrid/experiment_runner.py", "../benchmark.py", "../sim/kaggriculture.py"]


def prepare():
    if MANIFEST.exists():
        raise SystemExit("manifest already frozen")
    RUN.mkdir(parents=True, exist_ok=True)
    v4 = json.loads(V4.MANIFEST.read_text())
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "design": "Standalone RL: daily goal (" + ", ".join(GOALS) + ") run by the simple executor; "
                  "no heuristic underneath. Identical protocol to the v4 hybrid twin.",
        "learners": LEARNERS, "episodes": V4.EPISODES, "snapshot_every": V4.SNAPSHOT_EVERY,
        "opponent_cycle": V4.CYCLE, "seat_rule": v4["seat_rule"], "reward": v4["reward"],
        "features": v4["features"], "qtable_state": v4["qtable_state"],
        "action_mask": "qlearning.allowed_actions (goals with no resource support are excluded)",
        "ddqn": V4.DDQN, "qlearning": V4.QL, "device": "cpu",
        "training_seeds": {l["id"]: v4["training_seeds"][l["twin"]] for l in LEARNERS},
        "seeds": v4["seeds"], "v4_manifest_sha256": digest(V4.MANIFEST),
        "opponent_sha256": {k: digest(Path(v)) for k, v in V4.OPPONENT_PATHS.items()},
        "source_sha256": {s: digest((HERE / s).resolve()) for s in SOURCES},
        "protocol": "Learning curve every 20 games vs the team agent on the v4 curve seeds; final ep240 "
                    "policies tested once on the v4 test seeds vs team / DSM / Farmcore, both seats.",
    }
    V4.write_json(MANIFEST, manifest)
    print("standalone manifest frozen")


def check_sources(manifest):
    for s, h in manifest["source_sha256"].items():
        if digest((HERE / s).resolve()) != h:
            raise RuntimeError(f"source changed since freeze: {s}")


class MaskedQTable(V4.QTable):
    def values(self, s):
        return self.table.setdefault(s, [0.0] * len(GOALS))

    def choose(self, s, allowed, training):
        if training and self.rng.random() < self.epsilon:
            return self.rng.choice(allowed)
        v = self.values(s)
        return max(allowed, key=lambda i: (v[i], -i))

    def observe(self, s, a, r, s2, next_allowed, done):
        nxt = self.values(s2)
        target = r if done else r + self.p["gamma"] * max(nxt[i] for i in next_allowed)
        q = self.values(s)
        q[a] += self.p["alpha"] * (target - q[a])
        self.updates += 1


def ddqn_backend(feature_set):
    spec = importlib.util.spec_from_file_location("sa_ddqn_backend", CAMPAIGN / "hybrid" / "ddqn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ACTIONS, module.FEATURES, module.SCHEMA = GOALS, FEATURE_SETS[feature_set], f"sa-{feature_set}"
    return module


def play_episode(cfg, episode, manifest):
    import torch
    torch.set_num_threads(1)
    lid = cfg["id"]
    folder = RUN / lid
    folder.mkdir(parents=True, exist_ok=True)
    seed_base = 1000 + cfg["replica"] * 17 + (0 if cfg["kind"] == "qtable" else
                                              (1 if cfg.get("features") == "market" else 2))
    ckpt = folder / ("checkpoint.pt" if cfg["kind"] == "ddqn" else "checkpoint.json")
    history_path = folder / "history.json"
    history = json.loads(history_path.read_text())["history"] if history_path.exists() else []
    if len(history) != episode:
        raise RuntimeError(f"{lid}: expected episode {len(history)}, got {episode}")

    if cfg["kind"] == "ddqn":
        module = ddqn_backend(cfg["features"])
        learner = (module.DoubleDQN.restore(torch.load(ckpt, map_location="cpu", weights_only=False), "cpu")
                   if ckpt.exists() else module.DoubleDQN(seed=seed_base, device="cpu", **V4.DDQN))
        pick = lambda s, allowed, train: learner.choose(s, allowed, training=train)  # noqa: E731
        learn = lambda s, a, r, s2, nxt, d: learner.observe(s, a, r, s2, [] if d else nxt, d)  # noqa: E731
    else:
        learner = (MaskedQTable.load(seed_base, V4.QL, json.loads(ckpt.read_text())) if ckpt.exists()
                   else MaskedQTable(seed_base, V4.QL))
        pick = lambda s, allowed, train: learner.choose(s, allowed, train)  # noqa: E731
        learn = learner.observe

    opponent = V4.CYCLE[episode % len(V4.CYCLE)]
    seat = (episode + episode // 8) % 2
    game_seed = manifest["training_seeds"][lid][episode]
    engine = benchmark.load_engine()
    config = benchmark.make_config(engine)
    env = benchmark.AttrDict(configuration=copy.deepcopy(config), info={"seed": game_seed}, done=False)
    states = [benchmark.AttrDict(observation=benchmark.AttrDict(step=0), action={}, status="ACTIVE", reward=0)
              for _ in range(2)]
    engine.interpreter(states, env)
    spec = ({"kind": "ddqn", "features": cfg["features"], "layers": []} if cfg["kind"] == "ddqn"
            else {"kind": "qtable", "table": {}})
    own = StandalonePolicy(spec)
    rival = load_policy(Path(V4.OPPONENT_PATHS[opponent]), "sa_training_rival")

    started = time.perf_counter()
    turn, total, choices, losses = 0, 0.0, [0] * len(GOALS), []
    obs = states[seat].observation
    obs.step = 0
    state = own.state(obs)
    allowed = allowed_actions(obs, config)
    while turn < 719:
        goal = pick(state, allowed, True)
        choices[goal] += 1
        day_start_lead = lead(states[seat].observation) if turn else 0.0
        while True:
            for p, s in enumerate(states):
                s.observation.step = turn
                s.action = (own.agent(s.observation, config, goal) if p == seat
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
        nxt = allowed_actions(obs, config)
        loss = learn(state, goal, reward, successor, nxt, done)
        if loss is not None:
            losses.append(loss)
        total += reward
        state, allowed = successor, nxt
    banks = [float(s.reward) for s in states]
    learner.end_episode()

    history.append({"episode": episode + 1, "seed": game_seed, "opponent": opponent, "seat": seat,
                    "bank": banks[seat], "opponent_bank": banks[1 - seat], "margin": banks[seat] - banks[1 - seat],
                    "reward": total, "choices": choices, "epsilon": learner.epsilon,
                    "mean_loss": statistics.mean(losses) if losses else None,
                    "seconds": time.perf_counter() - started})
    if cfg["kind"] == "ddqn":
        tmp = ckpt.with_suffix(".tmp")
        torch.save(learner.snapshot(), tmp)
        tmp.replace(ckpt)
        layers = learner.layers()
    else:
        V4.write_json(ckpt, learner.dump())
    V4.write_json(history_path, {"learner": cfg, "history": history})
    if (episode + 1) % V4.SNAPSHOT_EVERY == 0 or episode + 1 == V4.EPISODES:
        snap = ({"kind": "ddqn", "features": cfg["features"], "layers": layers} if cfg["kind"] == "ddqn"
                else {"kind": "qtable", "table": learner.table})
        export(snap, folder / "snapshots", f"ep{episode + 1:03d}")
    return history[-1]


def train_learner(lid):
    folder = RUN / lid
    log = (RUN / f"{lid}.log").open("a", buffering=1)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    while True:
        hp = folder / "history.json"
        done = len(json.loads(hp.read_text())["history"]) if hp.exists() else 0
        if done >= V4.EPISODES:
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
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--episode", nargs=2)
    args = ap.parse_args()
    if args.prepare:
        prepare()
        return
    manifest = json.loads(MANIFEST.read_text())
    check_sources(manifest)
    if args.episode:
        cfg = next(l for l in LEARNERS if l["id"] == args.episode[0])
        h = play_episode(cfg, int(args.episode[1]), manifest)
        print(json.dumps({k: h[k] for k in ("episode", "opponent", "seat", "margin", "reward", "choices",
                                            "epsilon")}), flush=True)
        return
    if args.train:
        ids = args.only or [l["id"] for l in LEARNERS]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
            for f in concurrent.futures.as_completed([pool.submit(train_learner, i) for i in ids]):
                print("finished", f.result(), flush=True)


if __name__ == "__main__":
    main()
