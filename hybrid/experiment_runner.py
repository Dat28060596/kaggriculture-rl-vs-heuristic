"""Resumable fresh-process match runner for a frozen local experiment manifest."""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import importlib.util
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import benchmark


ROOT = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_policy(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load policy: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "agent", None)):
        raise TypeError(f"No callable agent in {path}")
    return module


def play(job: dict) -> dict:
    engine = benchmark.load_engine()
    config = benchmark.make_config(engine)
    config.update(job["configuration"])
    env = benchmark.AttrDict(configuration=copy.deepcopy(config), info={"seed": job["seed"]}, done=False)
    states = [benchmark.AttrDict(observation=benchmark.AttrDict(step=0), action={}, status="ACTIVE", reward=0)
              for _ in range(2)]
    engine.interpreter(states, env)

    candidate_path, opponent_path = Path(job["candidate_path"]), Path(job["opponent_path"])
    if digest(candidate_path) != job["candidate_sha256"] or digest(opponent_path) != job["opponent_sha256"]:
        raise RuntimeError("Policy hash changed after manifest freeze")
    modules = [load_policy(candidate_path, "candidate"), load_policy(opponent_path, "opponent")]
    seat = job["candidate_seat"]
    modules_by_player = [modules[seat], modules[1 - seat]]
    callback_ms = [[], []]
    started = time.perf_counter()
    for step in range(719):
        for player, state in enumerate(states):
            state.observation.step = step
            began = time.perf_counter()
            state.action = modules_by_player[player].agent(state.observation, env.configuration)
            callback_ms[player].append(1000 * (time.perf_counter() - began))
        engine.interpreter(states, env)

    banks = [float(state.reward) for state in states]
    own, rival = banks[seat], banks[1 - seat]
    outcome = "win" if own > rival else "loss" if own < rival else "tie"
    return {
        **job,
        "statuses": [state.status for state in states],
        "steps": 719,
        "candidate_bank": own,
        "opponent_bank": rival,
        "margin": own - rival,
        "outcome": outcome,
        "points": {"win": 1.0, "tie": 0.5, "loss": 0.0}[outcome],
        "game_seconds": time.perf_counter() - started,
        "candidate_mean_callback_ms": statistics.mean(callback_ms[seat]),
        "candidate_p99_callback_ms": sorted(callback_ms[seat])[math.ceil(.99 * len(callback_ms[seat])) - 1],
        "runner_error": None,
    }


def run_child(job_path: Path, result_path: Path) -> None:
    try:
        record = play(json.loads(job_path.read_text(encoding="utf-8")))
    except BaseException as exc:
        record = {**json.loads(job_path.read_text(encoding="utf-8")),
                  "runner_error": f"{type(exc).__name__}: {exc}"}
    result_path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")


def execute(job: dict, work: Path, timeout: float) -> dict:
    key = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    job_path, result_path = work / f"{key}.job.json", work / f"{key}.result.json"
    if result_path.exists():
        prior = json.loads(result_path.read_text(encoding="utf-8"))
        if not prior.get("runner_error"):
            return prior
    job_path.write_text(json.dumps(job, sort_keys=True), encoding="utf-8")
    try:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker-job", str(job_path),
                        "--worker-result", str(result_path)], check=True, timeout=timeout,
                       cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        return json.loads(result_path.read_text(encoding="utf-8"))
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            error += f"; stderr={exc.stderr[-2000:]}"
        record = {**job, "runner_error": error}
        result_path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
        return record


def validate_manifest(path: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("engine_sha256") != digest(ROOT / "sim" / "kaggriculture.py"):
        raise ValueError("Pinned engine hash mismatch")
    seeds = manifest["seeds"]
    if len(seeds) != 64 or len(seeds) != len(set(seeds)):
        raise ValueError("Expected exactly 64 unique reserved evaluation seeds")
    jobs = []
    for opponent in manifest["opponents"]:
        opponent_path = Path(opponent["path"]).resolve()
        if digest(opponent_path) != opponent["sha256"]:
            raise ValueError(f"Opponent hash mismatch: {opponent['id']}")
        candidate_path = Path(manifest["candidate"]["path"]).resolve()
        if digest(candidate_path) != manifest["candidate"]["sha256"]:
            raise ValueError("Candidate hash mismatch")
        for seed in seeds:
            for seat in (0, 1):
                jobs.append({"candidate": manifest["candidate"]["id"],
                             "candidate_path": str(candidate_path),
                             "candidate_sha256": manifest["candidate"]["sha256"],
                             "opponent": opponent["id"], "opponent_path": str(opponent_path),
                             "opponent_sha256": opponent["sha256"], "opponent_family": opponent["family"],
                             "seed": seed, "candidate_seat": seat,
                             "configuration": manifest["configuration"],
                             "engine_sha256": manifest["engine_sha256"]})
    return manifest, jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--worker-job", type=Path)
    parser.add_argument("--worker-result", type=Path)
    args = parser.parse_args()
    if args.worker_job:
        run_child(args.worker_job, args.worker_result)
        return
    if not args.manifest or not args.output or args.workers < 1 or args.timeout <= 0:
        parser.error("--manifest and --output are required; workers and timeout must be positive")

    manifest, jobs = validate_manifest(args.manifest.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    work = args.output.parent / (args.output.stem + "_jobs")
    work.mkdir(exist_ok=True)
    done = set()
    if args.output.exists():
        lines = args.output.read_text(encoding="utf-8").splitlines()
        if lines:
            metadata = json.loads(lines[0])
            if metadata.get("record_type") != "metadata" or metadata.get("manifest") != manifest:
                raise ValueError("Output file belongs to a different frozen manifest")
        for line in lines[1:]:
            try:
                prior = json.loads(line)
                if prior.get("record_type") == "match":
                    done.add(hashlib.sha256(json.dumps({k: prior[k] for k in (
                        "candidate", "candidate_path", "candidate_sha256", "opponent", "opponent_path",
                        "opponent_sha256", "opponent_family", "seed", "candidate_seat", "configuration",
                        "engine_sha256")}, sort_keys=True).encode()).hexdigest())
            except (json.JSONDecodeError, KeyError):
                continue
    mode = "a" if args.output.exists() else "w"
    with args.output.open(mode, encoding="utf-8", buffering=1) as output:
        if mode == "w":
            output.write(json.dumps({"record_type": "metadata", "manifest": manifest,
                                     "planned_matches": len(jobs)}, sort_keys=True) + "\n")
        pending = [job for job in jobs if hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
                   not in done]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(execute, job, work, args.timeout) for job in pending]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                row = future.result()
                row["record_type"] = "match"
                output.write(json.dumps(row, sort_keys=True) + "\n")
                print(f"{index}/{len(pending)} {row['opponent']} seed={row['seed']} seat={row['candidate_seat']} "
                      f"outcome={row.get('outcome', 'ERROR')}", flush=True)


if __name__ == "__main__":
    main()
