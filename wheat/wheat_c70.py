"""Team agent with turn-0 wheat variant 'c70' (see wheat_variant.py)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wheat_variant import Variant

_INSTANCES = {}


def agent(observation, configuration=None):
    player = observation["player"]
    if player not in _INSTANCES or observation["step"] == 0:
        _INSTANCES[player] = Variant("c70")
    return _INSTANCES[player].agent(observation, configuration)
