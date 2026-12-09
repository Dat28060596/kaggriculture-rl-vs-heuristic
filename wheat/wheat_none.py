"""Team agent with turn-0 wheat variant 'none' (see wheat_variant.py)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wheat_variant import Variant

_INSTANCES = {}


def agent(observation, configuration=None):
    player = observation["player"]
    if player not in _INSTANCES or observation["step"] == 0:
        _INSTANCES[player] = Variant("none")
    return _INSTANCES[player].agent(observation, configuration)
