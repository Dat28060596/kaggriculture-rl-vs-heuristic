"""Route sweep: force the team agent's day-6 route choice and play DSM / Farmcore.

Each game runs in its own fresh process (DSM and Farmcore cannot share one).
The original team agent file is loaded read-only and checked by hash; only its
route lookup tables are replaced in memory, so every other rule stays the same.

Usage:
  python route_sweep.py --stage A --workers 16
  python route_sweep.py --verify            # replay saved games with the default route
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import benchmark  # noqa: E402

TEAM_PATH = Path(os.environ.get("KAGGRICULTURE_TEAM_REPO", "team_repo")) / "kaggriculture_prize_lab/build/antimeta_guarded/main.py"
TEAM_SHA = "d34e00accf21c323423af311fc8b787947b1a9aa04cb02da74f3fd4b361311ee"
ENGINE_SHA = "bc8a54879ef02c7ea64b8b333d6a976f0ea65c4949149d01f463f23bccee653e"
OPPONENTS = {"dsm": ROOT / "dsm_agent.py", "farmcore": ROOT / "farmcore_agent.py", "original": TEAM_PATH}
SWEEP_OPPONENTS = ("dsm", "farmcore")
V3_TEST_SEEDS = [1891325777, 296634279, 1094650509, 516493862,
                 1429247736, 1513418796, 2118188641, 1400062427]

# Development seeds from team_improvement_v1 (already used for development).
# Its 32 test seeds and the paper's 64 test seeds are NOT used here.
DEV_SEEDS = [1436029121, 26086019, 1141849995, 1435760726,
             1145334199, 1469958170, 153324367, 136592911]
ALL_ROUTES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] + list(range(100, 129))
ALL_ROUTES.remove(102)  # not present in the agent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Always(dict):
    """Lookup table that returns one fixed route for every key."""

    def __init__(self, route):
        super().__init__()
        self.route = route

    def get(self, key, default=None):
        return self.route


def force_route(team, route):
    team._R108_SHOP_ROUTES = Always(route)
    team._R110_OLD_SHOPS = Always(route)
    team._V92_TABLE = Always(route)
    team._V93_ROUTE_BY_RIVAL = {}


def play(job: dict) -> dict:
    team_path = Path(job.get("candidate") or TEAM_PATH)
    if sha(ROOT / "sim" / "kaggriculture.py") != ENGINE_SHA:
        raise RuntimeError("engine changed")
    if team_path == TEAM_PATH and sha(TEAM_PATH) != TEAM_SHA:
        raise RuntimeError("team agent changed")
    engine = benchmark.load_engine()
    config = benchmark.make_config(engine)
    config.update({"episodeSteps": 720, "startingMoney": 3000})
    env = benchmark.AttrDict(configuration=copy.deepcopy(config), info={"seed": job["seed"]}, done=False)
    states = [benchmark.AttrDict(observation=benchmark.AttrDict(step=0), action={}, status="ACTIVE", reward=0)
              for _ in range(2)]
    engine.interpreter(states, env)

    team = load(team_path, "candidate")
    if job["route"] is not None:
        force_route(team, job["route"])
    opponent = load(OPPONENTS[job["opponent"]], "opponent")
    seat = job["seat"]
    players = [team, opponent] if seat == 0 else [opponent, team]
    used_route = None
    daily = []
    started = time.perf_counter()
    for step in range(719):
        for player, state in enumerate(states):
            state.observation.step = step
            state.action = players[player].agent(state.observation, env.configuration)
        engine.interpreter(states, env)
        if step == 600:
            try:
                used_route = team._IMPL.chassis.players.get(seat, {}).get("route")
            except AttributeError:
                used_route = None
        if step % 24 == 23:
            farms = states[0].observation.farms
            daily.append([farms[seat]["money"], farms[1 - seat]["money"]])
    banks = [float(s.reward) for s in states]
    own, rival = banks[seat], banks[1 - seat]
    return {**job, "team_bank": own, "opp_bank": rival, "margin": own - rival,
            "outcome": "win" if own > rival else "loss" if own < rival else "tie",
            "used_route": used_route, "daily_money": daily,
            "seconds": time.perf_counter() - started, "error": None}


def key(job: dict) -> str:
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:24]


def execute(job: dict, work: Path, timeout: float) -> dict:
    out = work / f"{key(job)}.json"
    if out.exists():
        prior = json.loads(out.read_text(encoding="utf-8"))
        if not prior.get("error"):
            return prior
    jpath = work / f"{key(job)}.job"
    jpath.write_text(json.dumps(job), encoding="utf-8")
    # One maths thread per game: otherwise each process starts 32 OpenBLAS
    # threads and parallel games run out of memory.
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    try:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(jpath), str(out)],
                       check=True, timeout=timeout, cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, text=True)
        return json.loads(out.read_text(encoding="utf-8"))
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError) as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            msg += " | " + exc.stderr[-1500:]
        rec = {**job, "error": msg}
        out.write_text(json.dumps(rec), encoding="utf-8")
        return rec


def jobs_for(stage: str, routes_arg) -> list[dict]:
    if stage == "verify":
        return [{"route": None, "opponent": o, "seed": 26086019, "seat": 0} for o in ("dsm", "farmcore")]
    if stage == "A":
        # Every route plus the default, 4 seeds, one seat each (seat alternates by seed).
        routes = [None] + ALL_ROUTES
        return [{"route": r, "opponent": o, "seed": s, "seat": i % 2}
                for r in routes for o in SWEEP_OPPONENTS for i, s in enumerate(DEV_SEEDS[:4])]
    if stage == "B":
        routes = [None] + [int(r) for r in routes_arg]
        return [{"route": r, "opponent": o, "seed": s, "seat": seat}
                for r in routes for o in SWEEP_OPPONENTS for s in DEV_SEEDS for seat in (0, 1)]
    if stage in ("V3check", "V3test"):
        pol = ROOT / "hybrid" / "policies"
        cand = {"baseline": str(TEAM_PATH), **{p: str(pol / f"{p}.py") for p in
                ("seed_0", "seed_1", "seed_2", "fixed_1", "fixed_2")}}
        if stage == "V3check":
            seed = 1500852727  # v3 development seed, seat 0
            return [{"route": None, "label": c, "candidate": cand[c], "opponent": o, "seed": seed, "seat": 0}
                    for c, o in (("seed_1", "dsm"), ("seed_2", "original"), ("fixed_2", "original"))]
        # v3 reserved test seeds; planned set = baseline + 3 replicas; fixed rules added as extra controls.
        return [{"route": None, "label": c, "candidate": cand[c], "opponent": o, "seed": s, "seat": seat}
                for c in cand for o in ("original", "dsm", "farmcore") for s in V3_TEST_SEEDS for seat in (0, 1)]
    if stage in ("V4curve", "V4dev", "V4test"):
        v4 = ROOT / "hybrid_v4"
        man = json.loads((v4 / "run" / "manifest.json").read_text(encoding="utf-8"))
        fixed = {"baseline": str(TEAM_PATH),
                 "fixed_1": str(v4 / "fixed" / "fixed_1.py"), "fixed_2": str(v4 / "fixed" / "fixed_2.py")}
        if stage == "V4curve":
            cand = dict(fixed)
            for l in man["learners"]:
                for snap in sorted((v4 / "run" / l["id"] / "snapshots").glob("ep*.py")):
                    cand[f"{l['id']}@{snap.stem}"] = str(snap)
            return [{"route": None, "label": c, "candidate": p, "opponent": "original", "seed": s, "seat": seat}
                    for c, p in cand.items() for s in man["seeds"]["curve"] for seat in (0, 1)]
        cand = dict(fixed)
        for l in man["learners"]:
            final = v4 / "run" / l["id"] / "snapshots" / f"ep{man['episodes']:03d}.py"
            if not final.exists():
                raise FileNotFoundError(final)
            cand[l["id"]] = str(final)
        split = "development" if stage == "V4dev" else "test"
        return [{"route": None, "label": c, "candidate": p, "opponent": o, "seed": s, "seat": seat}
                for c, p in cand.items() for o in ("original", "dsm", "farmcore")
                for s in man["seeds"][split] for seat in (0, 1)]
    if stage in ("SAcurve", "SAtest"):
        # Standalone learners, same seeds as v4; results share the v4 folders (reference games are cached).
        v4 = ROOT / "hybrid_v4"
        man = json.loads((v4 / "run_sa" / "manifest.json").read_text(encoding="utf-8"))
        base = [j for j in jobs_for("V4curve" if stage == "SAcurve" else "V4test", routes_arg)
                if j["label"] in ("baseline", "fixed_1", "fixed_2")]
        cand = {}
        for l in man["learners"]:
            snaps = sorted((v4 / "run_sa" / l["id"] / "snapshots").glob("ep*.py"))
            if stage == "SAcurve":
                cand.update({f"{l['id']}@{s.stem}": str(s) for s in snaps})
            else:
                final = v4 / "run_sa" / l["id"] / "snapshots" / f"ep{man['episodes']:03d}.py"
                if not final.exists():
                    raise FileNotFoundError(final)
                cand[l["id"]] = str(final)
        opps = ("original",) if stage == "SAcurve" else ("original", "dsm", "farmcore")
        split = "curve" if stage == "SAcurve" else "test"
        return base + [{"route": None, "label": c, "candidate": p, "opponent": o, "seed": s, "seat": seat}
                       for c, p in cand.items() for o in opps for s in man["seeds"][split] for seat in (0, 1)]
    if stage == "SAfixed":
        # Control for the standalone learners: the same executor with a fixed (or random) daily goal.
        v4 = ROOT / "hybrid_v4"
        man = json.loads((v4 / "run_sa" / "manifest.json").read_text(encoding="utf-8"))
        cand = {f"sa_{p.stem}": str(p) for p in sorted((v4 / "sa_fixed").glob("goal_*.py"))}
        return [{"route": None, "label": c, "candidate": p, "opponent": o, "seed": s, "seat": seat}
                for c, p in cand.items() for o in ("original", "dsm", "farmcore")
                for s in man["seeds"]["test"] for seat in (0, 1)]
    if stage == "WHEAT":
        # Supervisor point 9: does the turn-0 wheat cycle help against different opponents?
        man = json.loads((ROOT / "hybrid_v4" / "run" / "manifest.json").read_text(encoding="utf-8"))
        seeds = man["seeds"]["test"] + man["seeds"]["development"] + man["seeds"]["curve"]
        cand = {"baseline": str(TEAM_PATH), "wheat_none": str(ROOT / "wheat" / "wheat_none.py"),
                "wheat_c70": str(ROOT / "wheat" / "wheat_c70.py")}
        return [{"route": None, "label": c, "candidate": p, "opponent": o, "seed": s, "seat": seat}
                for c, p in cand.items() for o in ("original", "dsm", "farmcore") for s in seeds for seat in (0, 1)]
    if stage == "C":
        # Every other build in the team repo, default routing, same 4 seeds as stage A.
        builds = TEAM_PATH.parent.parent
        paths = sorted(str(p / "main.py") for p in builds.iterdir()
                       if (p / "main.py").is_file() and p.name != "antimeta_guarded")
        return [{"route": None, "candidate": c, "opponent": o, "seed": s, "seat": i % 2}
                for c in paths for o in SWEEP_OPPONENTS for i, s in enumerate(DEV_SEEDS[:4])]
    raise ValueError(stage)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="A")
    ap.add_argument("--routes", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--worker", nargs=2)
    args = ap.parse_args()
    if args.worker:
        job = json.loads(Path(args.worker[0]).read_text(encoding="utf-8"))
        try:
            rec = play(job)
        except BaseException as exc:  # record the failure, keep the sweep going
            rec = {**job, "error": f"{type(exc).__name__}: {exc}"}
        Path(args.worker[1]).write_text(json.dumps(rec), encoding="utf-8")
        return
    stage = "verify" if args.verify else args.stage
    work = ROOT / "runs" / f"stage_{ {'SAcurve': 'V4curve', 'SAtest': 'V4test', 'SAfixed': 'V4test'}.get(stage, stage) }"
    work.mkdir(parents=True, exist_ok=True)
    jobs = jobs_for(stage, args.routes)
    print(f"stage {stage}: {len(jobs)} games, {args.workers} workers", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(execute, j, work, args.timeout) for j in jobs]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            r = f.result()
            results.append(r)
            print(f"{i}/{len(jobs)} route={r['route']} {r['opponent']} seed={r['seed']} seat={r['seat']} "
                  f"margin={r.get('margin', 'ERR')} {r.get('error') or ''}"[:300], flush=True)
    (ROOT / "runs" / f"stage_{stage}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
