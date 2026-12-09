"""Adapter for the unchanged Farmcore Kaggle Models v1 submission package.

Farmcore team / B3tMy3x, CC BY 4.0. See farmcore_sources.json and the retained
vendor licenses. This adapter supplies local interpreter import aliases only.
"""
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import benchmark

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "vendor" / "farmcore-agent-v1"


def _load():
    provenance = json.loads((ROOT / "farmcore_sources.json").read_text(encoding="utf-8"))
    for name, expected in provenance["package_sha256"].items():
        if hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Farmcore package changed: {name}")
    engine = benchmark.load_engine()
    if hashlib.sha256((ROOT / "sim" / "kaggriculture.py").read_bytes()).hexdigest() != provenance["engine_sha256"]:
        raise ValueError("Farmcore adapter engine changed")
    parent = sys.modules["kaggle_environments"]
    for tail in ("envs", "envs.kaggriculture"):
        full = "kaggle_environments." + tail
        module = types.ModuleType(full)
        module.__path__ = []
        sys.modules[full] = module
        setattr(parent, tail.split(".")[-1], module)
        parent = module
    sys.modules["kaggle_environments.envs.kaggriculture.kaggriculture"] = engine
    parent.kaggriculture = engine
    # The upstream package imports its own modules by their unqualified names.
    for name in (p.stem for p in PACKAGE.glob("*.py") if p.stem != "main"):
        if name in sys.modules:
            raise RuntimeError(f"Load Farmcore in a fresh process: module collision {name}")
    sys.path.insert(0, str(PACKAGE))
    spec = importlib.util.spec_from_file_location("farmcore_published_package", PACKAGE / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PACKAGE = _load()


def agent(observation, configuration=None):
    return _PACKAGE.agent(observation, configuration)
