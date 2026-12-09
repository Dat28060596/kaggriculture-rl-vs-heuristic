"""Play one team-vs-opponent game and print each side's farm at the end of every day."""
import copy
import json
import sys
from collections import Counter

import route_sweep as rs


def census(farm):
    c = Counter()
    for row in farm["tiles"]:
        for t in row:
            if t == "LOCKED" or t is None:
                continue
            if isinstance(t, dict):
                if t.get("kind") == "PLANT":
                    c[t["crop"]] += 1
                elif "animal" in t:
                    c[t["animal"]] += 1
                else:
                    c[t["kind"]] += 1
    return c


def main(opponent="dsm", seed=26086019, seat=0):
    engine = rs.benchmark.load_engine()
    config = rs.benchmark.make_config(engine)
    env = rs.benchmark.AttrDict(configuration=copy.deepcopy(config), info={"seed": seed}, done=False)
    states = [rs.benchmark.AttrDict(observation=rs.benchmark.AttrDict(step=0), action={}, status="ACTIVE", reward=0)
              for _ in range(2)]
    engine.interpreter(states, env)
    team = rs.load(rs.TEAM_PATH, "candidate")
    opp = rs.load(rs.OPPONENTS[opponent], "opponent")
    players = [team, opp] if seat == 0 else [opp, team]
    out = []
    max_hands = [0, 0]
    for step in range(719):
        for p, s in enumerate(states):
            s.observation.step = step
            s.action = players[p].agent(s.observation, env.configuration)
        engine.interpreter(states, env)
        farms = states[0].observation.farms
        for p in range(2):
            max_hands[p] = max(max_hands[p], len(farms[p]["hands"]))
        if step % 24 == 22:  # just before end of day
            day = step // 24
            row = {"day": day}
            for name, p in (("team", seat), (opponent, 1 - seat)):
                f = farms[p]
                row[name] = {"money": f["money"], "hands": max_hands[p], "land": len(f["unlocked_quadrants"]),
                             **census(f)}
            row["prices"] = dict(states[0].observation.market["prices"])
            max_hands = [0, 0]
            out.append(row)
            print(json.dumps(row), flush=True)
    print("final", [s.reward for s in states])


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["dsm"]))
