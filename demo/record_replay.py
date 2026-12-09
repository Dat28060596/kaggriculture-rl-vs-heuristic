"""Record one Kaggriculture game between two of our agents and save a Kaggle-style replay page.

The game runs on the same engine as every experiment (sim/kaggriculture.py). The replay
uses the Kaggle replay format (env.toJSON()) and is shown in Kaggle's own Kaggriculture
visualizer from kaggle-environments 1.32.7 (Apache-2.0), the same viewer kaggle.com uses.

    python demo/record_replay.py --a team --b hybrid_ql --seed 1891325777 --out demo/out/x.html
          --visualizer <kaggle_environments>/envs/kaggriculture/visualizer/default/dist/index.html

Run one game per process: some agents load modules with clashing names.
"""
import argparse
import copy
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import benchmark  # noqa: E402

TEAM_REPO = Path(os.environ.get("KAGGRICULTURE_TEAM_REPO", ROOT / "team_repo"))
AGENTS = {
    "team": ("Heuristic (team)", TEAM_REPO / "kaggriculture_prize_lab/build/antimeta_guarded/main.py"),
    "hybrid_ql": ("Hybrid Q-learning", ROOT / "hybrid_v4/run/qlearn_2/snapshots/ep240.py"),
    "hybrid_ddqn": ("Hybrid DDQN", ROOT / "hybrid_v4/run/ddqn_nomarket_0/snapshots/ep240.py"),
    "sell_all": ("Rule: sell all (fixed_2)", ROOT / "hybrid_v4/fixed/fixed_2.py"),
    "standalone_ddqn": ("Standalone DDQN", ROOT / "hybrid_v4/run_sa/sa_ddqn_market_0/snapshots/ep240.py"),
    "dsm": ("DSM (3rd place)", ROOT / "dsm_agent.py"),
    "farmcore": ("Farmcore", ROOT / "farmcore_agent.py"),
}


def load(key, slot):
    spec = importlib.util.spec_from_file_location(f"demo_agent_{slot}_{key}", AGENTS[key][1])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plain(x):
    return json.loads(json.dumps(x, default=lambda o: dict(o) if isinstance(o, dict) else str(o)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, choices=AGENTS)
    p.add_argument("--b", required=True, choices=AGENTS)
    p.add_argument("--seed", type=int, default=1891325777)
    p.add_argument("--visualizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    engine = benchmark.load_engine()
    config = benchmark.make_config(engine)
    agents = [load(args.a, 0), load(args.b, 1)]
    shared = {k for k, v in engine.specification["observation"].items() if isinstance(v, dict) and v.get("shared")}

    env = benchmark.AttrDict(configuration=copy.deepcopy(config), info={"seed": args.seed}, done=False)
    states = [benchmark.AttrDict(observation=benchmark.AttrDict(step=0), action={}, status="ACTIVE", reward=0)
              for _ in range(2)]

    steps = []

    def snapshot():
        row = []
        for i, s in enumerate(states):
            obs = plain(s.observation)
            if i > 0:
                obs = {k: v for k, v in obs.items() if k not in shared}
            row.append({"action": plain(s.action), "reward": s.reward, "info": {},
                        "observation": obs, "status": s.status})
        steps.append(row)

    engine.interpreter(states, env)
    snapshot()
    for step in range(config.episodeSteps - 1):
        for i in range(2):
            states[i].observation.step = step
            states[i].action = agents[i].agent(copy.deepcopy(states[i].observation), env.configuration)
        engine.interpreter(states, env)
        snapshot()
        if step % 60 == 0:
            print(f"step {step}: banks {[round(float(s.reward)) for s in states]}", flush=True)
    for s in steps[-1]:
        s["status"] = "DONE"

    spec = engine.specification
    names = [AGENTS[args.a][0], AGENTS[args.b][0]]
    environment = {
        "id": f"demo-{args.a}-vs-{args.b}-{args.seed}", "name": spec["name"], "title": spec.get("title", "Kaggriculture"),
        "description": spec.get("description", ""), "version": spec.get("version", ""), "module_version": "1.32.7",
        "configuration": plain(config),
        "specification": {k: spec.get(k) for k in ("action", "agents", "configuration", "info", "observation", "reward")},
        "steps": steps, "rewards": [s["reward"] for s in steps[-1]], "statuses": ["DONE", "DONE"],
        "schema_version": 1, "info": {"seed": args.seed, "TeamNames": names},
    }
    window_kaggle = {"debug": False, "playing": True, "step": 0, "controls": True,
                     "environment": environment, "logs": []}
    html = args.visualizer.read_text(encoding="utf-8")
    snippet = f"<script>window.kaggle = {json.dumps(window_kaggle, separators=(',', ':'))};</script>"
    i = html.lower().find("</head>")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html[:i] + snippet + html[i:], encoding="utf-8")
    (args.out.with_suffix(".json")).write_text(json.dumps(environment, separators=(",", ":")), encoding="utf-8")
    banks = [round(float(s.reward)) for s in states]
    print(json.dumps({"players": names, "final_banks": banks, "out": str(args.out)}))


if __name__ == "__main__":
    main()
