"""How much does the integer programme matter in the chosen rule? The final days once more, base case.

    python scripts/ip_share.py            writes results/ip_share.json

Counts the decisions with at most five parcels (those go to the programme) and plays the same days with the
quick method for every decision.
"""
from __future__ import annotations

import sys

import numpy as np

from common import RESULTS, read_json, rounded, save_json
from dispatch_final import interval
from lastmile import policies, sim
from lastmile.sim import Weights
from worlds import FINAL_DAYS, REGIONS, world


def main() -> int:
    t = read_json(RESULTS / "dispatch_tuning.json")
    best = t["settings"][t["best_together"]]
    again, seen, moments, rows = best["family"].endswith("again"), [], 0, {"both": [], "quick only": []}
    for r in REGIONS:
        for d in FINAL_DAYS:
            for name, small in (("both", 5), ("quick only", 0)):
                w = world(r, d, t["promise"], weights=Weights(late=best["late"]))
                res = sim.run(w, policies.together(small, again, seen if small else None), best["every"])
                moments += len(set(res["decided"])) if small else 0
                rows[name].append(sim.measure(w, res))
    diff = np.array([a["on_time"] - b["on_time"] for a, b in zip(rows["both"], rows["quick only"])])
    out = {"decisions": moments, "by_programme": len(seen), "one_parcel": sum(n == 1 for n, _, _ in seen),
           "on_time": float(np.mean([m["on_time"] for m in rows["both"]])), "on_time_quick_only": float(np.mean([m["on_time"] for m in rows["quick only"]])),
           "difference": {"mean": float(diff.mean()), "interval": interval(diff)}}
    save_json(RESULTS / "ip_share.json", rounded(out))
    print(rounded(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
