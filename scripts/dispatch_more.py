"""Does the lead of deciding together depend on the days or on the luck of the stop times? Settings unchanged.

    python scripts/dispatch_more.py       resumes; writes results/dispatch_more.json

Other luck: the same 30 region-days with four other draws of the stop times. Other days: the 28 days of the final
period that the main comparison left out, three regions each.
"""
from __future__ import annotations

import sys

import numpy as np

from common import LOCAL, RESULTS, read_json, rounded, save_json
from dispatch_final import chosen, interval, record
from lastmile import sim
from lastmile.check import check_day
from lastmile.data import SPLIT
from lastmile.sim import Weights
from worlds import FINAL_DAYS, REGIONS, world

DRAWS = (11, 12, 13, 14)
PART = LOCAL / "dispatch_more_part.json"


def main() -> int:
    t = read_json(RESULTS / "dispatch_tuning.json")
    pair = [t["settings"][t[k]]["family"] for k in ("best_together", "best_at_once")]
    rest = [d for d in range(SPLIT["final"][0], SPLIT["final"][1] + 1) if d not in FINAL_DAYS]
    cells = {f"draw {s}": [(r, d, s) for r in REGIONS for d in FINAL_DAYS] for s in DRAWS}
    cells["other days"] = [(r, d, 1) for r in REGIONS for d in rest]
    done = read_json(PART) if PART.exists() else {}
    for name, days in cells.items():
        if name in done:
            continue
        rows, wrong = [], 0
        for r, d, stops in days:
            row = {"region": r, "day": d}
            for family in pair:
                make, every, late = chosen()[family]
                w = world(r, d, t["promise"], weights=Weights(late=late), stops=stops)
                res = sim.run(w, make([]), every)
                m = sim.measure(w, res)
                wrong += bool(check_day(record(w, res, m)))
                row[family] = {k: m[k] for k in ("on_time", "minutes", "parcels")}
            rows.append(row)
        done[name] = {"rows": rows, "wrong": wrong}
        save_json(PART, done)
        print(name, [round(float(np.mean([q[f]["on_time"] for q in rows])), 4) for f in pair], wrong, flush=True)
    a, b = pair
    out = {"together": a, "at_once": b, "cases": {}}
    for name, v in done.items():
        d = {k: np.array([q[a][k] - q[b][k] for q in v["rows"]]) for k in ("on_time", "minutes")}
        out["cases"][name] = {"region_days": len(v["rows"]), "parcels": int(sum(q[a]["parcels"] for q in v["rows"])), "wrong": v["wrong"],
                              a: float(np.mean([q[a]["on_time"] for q in v["rows"]])), b: float(np.mean([q[b]["on_time"] for q in v["rows"]])),
                              "on_time": {"mean": float(d["on_time"].mean()), "interval": interval(d["on_time"])},
                              "minutes": {"mean": float(d["minutes"].mean()), "interval": interval(d["minutes"])}}
    save_json(RESULTS / "dispatch_more.json", rounded(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
