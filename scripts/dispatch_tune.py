"""Choose the settings of the dispatch rules on six tuning days. Never touches the final days.

    python scripts/dispatch_tune.py       resumes; writes results/dispatch_tuning.json

How a setting is chosen: highest mean on-time rate over the 18 region-days; settings within half a
percentage point of the best count as equal, then the shortest mean delivery time decides.
"""
from __future__ import annotations

import sys

from common import RESULTS, read_json, rounded, save_json
from lastmile import policies, sim
from lastmile.sim import Weights
from worlds import REGIONS, TUNE_DAYS, world

OUT = RESULTS / "dispatch_tuning.json"
PROMISE = 240.0
LATE = (0.0, 2.0, 5.0)


def settings():
    """name -> (family, policy, minutes between decisions, weight of lateness)"""
    out = {}
    for in_order in (False, True):
        out[f"recorded{' in order' * in_order}"] = ("recorded" + " in order" * in_order, policies.rule("recorded", in_order=in_order), 0, 2.0)
        out[f"fewest{' in order' * in_order}"] = ("fewest" + " in order" * in_order, policies.rule("fewest", in_order=in_order), 0, 2.0)
    for name in ("nearest", "same_way"):
        for room in (1, 2, 4, 8):
            out[f"{name} room={room}"] = (name, policies.rule(name, room), 0, 2.0)
    for name in ("soonest", "cheapest"):
        for late in LATE:
            out[f"{name} late={late:g}"] = (name, policies.rule(name), 0, late)
    for again in (False, True):
        for every in (1, 5, 10, 15, 20, 30):
            for late in LATE:
                family = "together again" if again else "together"
                out[f"{family} every={every} late={late:g}"] = (family, policies.together(again=again), every, late)
    return out


def pick(rows: dict[str, dict]) -> str:
    top = max(r["on_time"] for r in rows.values())
    return min((k for k, r in rows.items() if r["on_time"] >= top - 0.005), key=lambda k: rows[k]["minutes"])


def main() -> int:
    done = read_json(OUT)["settings"] if OUT.exists() else {}
    for name, (family, policy, every, late) in settings().items():
        if name in done:
            continue
        rows = []
        for r in REGIONS:
            for d in TUNE_DAYS:
                w = world(r, d, PROMISE, weights=Weights(late=late))
                rows.append(sim.measure(w, sim.run(w, policy, every)))
        done[name] = {"family": family, "every": every, "late": late,
                      **{k: sum(m[k] for m in rows) / len(rows) for k in ("on_time", "minutes", "km", "busy_sd")}}
        print(name, rounded(done[name], 3), flush=True)
        save_json(OUT, {"promise": PROMISE, "days": TUNE_DAYS, "regions": REGIONS, "settings": rounded(done), "chosen": {}})
    chosen = {}
    for family in dict.fromkeys(v["family"] for v in done.values()):
        chosen[family] = pick({k: v for k, v in done.items() if v["family"] == family})
    now = [chosen[f] for f in ("nearest", "fewest", "soonest", "same_way", "cheapest")]
    wait = [chosen[f] for f in ("together", "together again")]
    save_json(OUT, {"promise": PROMISE, "days": TUNE_DAYS, "regions": REGIONS, "settings": rounded(done), "chosen": chosen,
                    "best_at_once": pick({k: done[k] for k in now}), "best_together": pick({k: done[k] for k in wait})})
    print(read_json(OUT)["chosen"], read_json(OUT)["best_at_once"], read_json(OUT)["best_together"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
