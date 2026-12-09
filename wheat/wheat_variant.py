"""Turn-0 wheat market variants of the unchanged team agent (supervisor point 9).

Only the step-0 market list is rewritten; every later action comes from the team agent.
The team agent's trackers are told about the rewritten action, as in the v3/v4 hybrids.

  none : remove every turn-0 wheat SELL and buy only the net wheat (same wheat kept, no cycle)
  c70  : add the proposal's cycle - buy 70 more wheat and sell those 70 again in the same turn
"""
import os
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hybrid"))
from experiment_runner import digest  # noqa: E402

BASE = Path(os.environ.get("KAGGRICULTURE_TEAM_REPO", "team_repo")) / "kaggriculture_prize_lab/build/antimeta_guarded/main.py"
BASE_HASH = "d34e00accf21c323423af311fc8b787947b1a9aa04cb02da74f3fd4b361311ee"
CYCLE = 70


def _qty(market, op):
    return sum(o[2] for o in market if len(o) > 2 and o[0] == op and o[1] == "WHEAT")


def rewrite(market, variant):
    """Return the new turn-0 market list."""
    bought, sold = _qty(market, "BUY_PRODUCT"), _qty(market, "SELL")
    rest = [list(o) for o in market if not (len(o) > 2 and o[1] == "WHEAT" and o[0] in ("BUY_PRODUCT", "SELL"))]
    if variant == "none":
        net = max(0, bought - sold)
        return ([["BUY_PRODUCT", "WHEAT", net]] if net else []) + rest
    if variant == "c70":
        return [["BUY_PRODUCT", "WHEAT", bought + CYCLE], ["SELL", "WHEAT", sold + CYCLE]] + rest
    raise ValueError(variant)


class Variant:
    def __init__(self, variant):
        if digest(BASE) != BASE_HASH:
            raise ValueError("team agent changed")
        spec = importlib.util.spec_from_file_location(f"wheat_base_{variant}", BASE)
        self.base = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.base)
        self.variant = variant
        self.log = []

    def agent(self, obs, configuration=None):
        action = self.base.agent(obs, configuration)
        if obs["step"] == 0:
            new = dict(action, market=rewrite(action.get("market", []), self.variant))
            self.log.append({"original": action.get("market", []), "rewritten": new["market"]})
            if new != action:
                self.base._v3_reconcile_trackers(obs, new)
            action = new
        return action
