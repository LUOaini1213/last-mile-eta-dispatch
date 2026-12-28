"""Three made-up days for the page: routes under three rules. Writes results/page_routes.json.

    python scripts/page_data.py
Nothing here is a real parcel. Places and times are drawn at random (made_up below, seeds 1 to 3, not selected);
only the speed and the spread of the stop times are the averages measured in the records (results/sim_params.json).
"""
from __future__ import annotations

import math
import sys

import numpy as np

from common import RESULTS, read_json, save_json
from dispatch_final import chosen, record
from lastmile import sim
from lastmile.check import check_day
from lastmile.sim import STATION, Weights, World

EXAMPLES = ((1, 240, 13), (2, 110, 7), (3, 100, 7))         # seed, parcels, couriers
SLOTS = ((480, 600), (600, 720), (720, 900), (900, 1080))



def made_up(seed: int, n: int, couriers: int) -> dict:
    """Housing areas scattered within 5 km of a point 7 km from the station, some busier than others; most parcels come
    in two waves in the morning, a few through the day. The distances are like those in the three real regions."""
    rng = np.random.default_rng(seed)
    turn, areas = rng.uniform(0, 2 * np.pi), 4 * couriers
    far, way = 5 * np.sqrt(rng.random(areas)), rng.uniform(0, 2 * np.pi, areas)
    busy = rng.exponential(1.0, areas)
    at = rng.choice(areas, n, p=busy / busy.sum())
    x = 7 * np.cos(turn) + far[at] * np.cos(way[at]) + rng.normal(0, 0.15, n)
    y = 7 * np.sin(turn) + far[at] * np.sin(way[at]) + rng.normal(0, 0.15, n)
    wave = rng.choice(3, n, p=[0.5, 0.3, 0.2])
    t = np.where(wave == 0, rng.integers(530, 590, n), np.where(wave == 1, rng.integers(630, 680, n), rng.integers(480, 1080, n)))
    order = np.argsort(t, kind="stable")
    return {"t": [int(v) for v in t[order]], "xy": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(x[order], y[order])],
            "u": rng.random(n), "couriers": couriers}


def world(day: dict, promise: float, weights: Weights) -> World:
    p = read_json(RESULTS / "sim_params.json")
    stop = [float(v) for v in np.interp(day["u"], np.linspace(0, 1, 101), p["stop_quantiles"])]
    return World(t=[float(v) for v in day["t"]], x=[a for a, _ in day["xy"]], y=[b for _, b in day["xy"]], station=(0.0, 0.0),
                 couriers=day["couriers"], promise=promise, per_km=p["minutes_per_straight_km"], load=p["load_minutes"], stop=stop,
                 stop_guess=p["stop_mean"], road_factor=p["road_factor"], weights=weights)


def main() -> int:
    t = read_json(RESULTS / "dispatch_tuning.json")
    fam = lambda key: t["settings"][t[key]]["family"]
    rules, out = ["fewest", fam("best_at_once"), fam("best_together")], []
    for example in EXAMPLES:
        day, item = made_up(*example), {"rules": {}}
        for family in rules:
            make, every, late = chosen()[family]
            w = world(day, t["promise"], Weights(late=late))
            res = sim.run(w, make([]), every)
            m = sim.measure(w, res)
            if check_day(record(w, res, m)):
                raise SystemExit("a route on the page does not pass the checker")
            done = {s: f for log in res["log"] for s, _, _, f in log if s != STATION}
            slots = []
            for lo, hi in SLOTS:
                took = [done[i] - w.t[i] for i in done if lo <= w.t[i] < hi]
                km = [0.0] * w.couriers
                for k, log in enumerate(res["log"]):
                    pos = w.station
                    for s, leave, _, _ in log:
                        if lo <= leave < hi:
                            km[k] += math.dist(pos, w.place(s)) * w.road_factor
                        pos = w.place(s)
                slots.append({"parcels": len(took), "on_time": sum(v <= w.promise for v in took) / max(len(took), 1),
                              "minutes": sum(took) / max(len(took), 1), "km": sum(km) / len(km)})
            item["rules"][family] = {"log": [[[s, round(a), round(f)] for s, a, _, f in log] for log in res["log"]],
                                     "day": {k: m[k] for k in ("on_time", "minutes", "km", "busy_sd")}, "slots": slots}
        out.append({**item, "t": day["t"], "xy": day["xy"], "couriers": day["couriers"]})
    round4 = lambda o: round(o, 4) if isinstance(o, float) else {k: round4(v) for k, v in o.items()} if isinstance(o, dict) else \
        [round4(v) for v in o] if isinstance(o, list) else o
    save_json(RESULTS / "page_routes.json", round4({"rules": rules, "slots": SLOTS, "promise": t["promise"], "examples": out}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
