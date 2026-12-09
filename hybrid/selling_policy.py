"""Daily selling choices around the unchanged team controller."""
import copy
import math
from pathlib import Path

from ddqn_policy import q_values
from experiment_runner import digest, load_policy

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'repro_sources/team/main.py'
BASE_HASH = 'd34e00accf21c323423af311fc8b787947b1a9aa04cb02da74f3fd4b361311ee'
ITEMS = ('CARROT', 'TOMATO', 'STRAWBERRY', 'MELON', 'EGG', 'MILK', 'WOOL')
ACTIONS = ('original', 'surplus_above_10', 'sell_available')
SCHEMA = 'team-selling-ddqn-v1'
FEATURES = ('day', 'bank', 'bank_lead', 'shed_load', 'recent_bank_change',
            'wheat', 'fertilizer', 'animals',
            *(f'stock_{p}' for p in ITEMS), *(f'price_{p}' for p in ITEMS),
            *(f'market_inventory_{p}' for p in ITEMS))


def features(obs, previous_bank=None):
    own = obs['farms'][obs['player']]
    other = obs['farms'][1-obs['player']]
    shed, market = obs['private']['shed'], obs['market']
    animals = sum(isinstance(t, dict) and 'animal' in t for row in own['tiles'] for t in row)
    values = (obs['day']/29, own['money']/100000, (own['money']-other['money'])/100000,
              sum(shed.values())/100,
              0. if previous_bank is None else (own['money']-previous_bank)/10000,
              shed.get('WHEAT', 0)/100, shed.get('FERTILIZER', 0)/100, animals/25,
              *(shed.get(p, 0)/100 for p in ITEMS),
              *(market['prices'][p]/100 for p in ITEMS),
              *(market['inventory'][p]/10000 for p in ITEMS))
    if len(values) != len(FEATURES) or not all(math.isfinite(v) for v in values):
        raise ValueError('Invalid selling features')
    return tuple(max(-10., min(10., v)) for v in values)


def change_sales(action, projected, strategy, limit=10):
    if strategy not in range(len(ACTIONS)):
        raise ValueError('Unknown selling strategy')
    if strategy == 0:
        return action
    result = copy.deepcopy(action)
    orders = result.setdefault('market', [])
    reserve = 10 if strategy == 1 else 0
    for item in ITEMS:
        # Do not introduce a simultaneous purchase/sale cycle.
        if any(o[:2] == ['BUY_PRODUCT', item] for o in orders if isinstance(o, list)):
            continue
        sales = [o for o in orders[:limit] if isinstance(o, list) and len(o) >= 3 and o[:2] == ['SELL', item]]
        requested = sum(max(0, int(o[2])) for o in sales)
        extra = max(0, int(projected.get(item, 0))-reserve-requested)
        if extra and sales:
            sales[0][2] += extra
        elif extra and len(orders) < limit:
            orders.append(['SELL', item, extra])
    return result


class SellingPolicy:
    def __init__(self, layers=None, forced=None):
        if digest(BASE) != BASE_HASH:
            raise ValueError('Original team source changed')
        self.base = load_policy(BASE, 'selling_team_instance')
        self.layers, self.forced = layers, forced
        self.day, self.previous_bank, self.last_step = None, None, -1
        self.strategy = 0
        self.report = {'changed_actions': 0, 'entry_errors': 0, 'calls': 0,
                       **{f'days_{a}': 0 for a in ACTIONS}}

    def state(self, obs):
        return features(obs, self.previous_bank)

    def agent(self, obs, configuration=None, strategy=None):
        if obs['step'] <= self.last_step:
            raise ValueError('Use a fresh SellingPolicy for each episode')
        if self.day != obs['day']:
            if strategy is not None:
                self.strategy = strategy
            elif self.forced is not None:
                self.strategy = self.forced
            else:
                values = q_values(self.state(obs), self.layers)
                self.strategy = max(range(len(ACTIONS)), key=lambda i: (values[i], -i))
            self.report['days_' + ACTIONS[self.strategy]] += 1
            self.previous_bank = obs['farms'][obs['player']]['money']
            self.day = obs['day']
        original = self.base.agent(obs, configuration)
        action = original
        if self.strategy:
            stock = self.base.projected_shed(original, self.base.FarmView(obs))
            action = change_sales(original, stock, self.strategy,
                                  (configuration or {}).get('maxMarketOrdersPerTurn', 10))
            if action != original:
                # The controller must observe the action that will actually be submitted.
                self.base._v3_reconcile_trackers(obs, action)
                self.report['changed_actions'] += 1
        self.last_step = obs['step']
        self.report['calls'] += 1
        self.report['entry_errors'] = self.base._PL_REPORT['entry_errors']
        return action


def export_policy(path, layers=None, forced=None):
    import json
    payload = {'schema': SCHEMA, 'features': FEATURES, 'actions': ACTIONS,
               'layers': layers, 'forced': forced}
    model = path.with_suffix('.model.json')
    model.write_text(json.dumps(payload, allow_nan=False), encoding='utf-8')
    path.write_text(
        'import json, sys\nfrom pathlib import Path\n'
        f'sys.path.insert(0, {str(ROOT)!r})\n'
        'from selling_policy import SellingPolicy, SCHEMA, FEATURES, ACTIONS\n'
        f'_MODEL_PATH = Path({str(model.resolve())!r})\n'
        f'from experiment_runner import digest\nassert digest(_MODEL_PATH) == {digest(model)!r}\n'
        '_MODEL = json.loads(_MODEL_PATH.read_text())\n'
        'assert _MODEL["schema"] == SCHEMA and tuple(_MODEL["features"]) == FEATURES\n'
        'assert tuple(_MODEL["actions"]) == ACTIONS\n'
        '_INSTANCES = {}\n_PL_REPORT = {}\n'
        'def agent(observation, configuration=None):\n'
        '    player = observation["player"]\n'
        '    if player not in _INSTANCES or observation["step"] <= _INSTANCES[player].last_step:\n'
        '        _INSTANCES[player] = SellingPolicy(_MODEL["layers"], _MODEL["forced"])\n'
        '    policy = _INSTANCES[player]\n'
        '    action = policy.agent(observation, configuration)\n'
        '    _PL_REPORT.update(policy.report)\n'
        '    return action\n', encoding='utf-8')
    return {'id': path.parent.name, 'path': str(path.resolve()), 'sha256': digest(path),
            'model_path': str(model.resolve()), 'model_sha256': digest(model)}
