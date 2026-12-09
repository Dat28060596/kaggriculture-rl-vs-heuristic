"""Hash-verifying adapter for team DSM's published third-place sub126 agent."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "vendor" / "dsm-third-place" / "submission" / "sub126"


def _load():
    provenance = json.loads((ROOT / "dsm_sources.json").read_text(encoding="utf-8"))
    for name, expected in provenance["package_sha256"].items():
        if hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"DSM package changed: {name}")
    for name in (path.stem for path in PACKAGE.glob("*.py") if path.stem != "main"):
        if name in sys.modules:
            raise RuntimeError(f"Load DSM in a fresh process: module collision {name}")
    sys.path.insert(0, str(PACKAGE))
    spec = importlib.util.spec_from_file_location("dsm_published_sub126", PACKAGE / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PACKAGE = _load()


def agent(observation, configuration=None):
    return _PACKAGE.agent(observation, configuration)
