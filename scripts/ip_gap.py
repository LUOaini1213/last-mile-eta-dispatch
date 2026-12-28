"""How far is the quick method from the integer programme? Moments taken from the tuning days.

    python scripts/ip_gap.py              writes results/ip_gap.json

At a random busy moment the couriers already have work. The next 4, 6 or 8 parcels are then given out twice:
by the integer programme over all groups, and by the quick method (place, then move single parcels).
Also: the best one-parcel-at-a-time rule on the same moments.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from common import RESULTS, read_json, rounded, save_json
from lastmile import policies, sim
from lastmile.sim import Weights
from worlds import REGIONS, TUNE_DAYS, world

MOMENTS = 24


def crew_at(w, n: int, now: float):
    """Replay the day up to parcel n with the simple rule, then stop the clock."""
    crew = [sim.Courier(k, w) for k in range(w.couriers)]
    rule = policies.rule("cheapest")
    for i in range(n):
        for c in crew:
            sim.advance(w, c, w.t[i])
        rule(w, crew, [i], w.t[i])
    for c in crew:
        sim.advance(w, c, now)
    return crew


def main() -> int:
    t = read_json(RESULTS / "dispatch_tuning.json")
    late = t["settings"][t["best_together"]]["late"]
    rng, out = np.random.default_rng(0), {}
    for size in (4, 6, 8):
        rows = []
        for m in range(MOMENTS):
            r, d = REGIONS[m % len(REGIONS)], TUNE_DAYS[int(rng.integers(len(TUNE_DAYS)))]
            w = world(r, d, t["promise"], weights=Weights(late=late))
            n = int(rng.integers(len(w.t) // 4, len(w.t) - size))
            now = w.t[n + size - 1]
            crew, todo = crew_at(w, n, now), list(range(n, n + size))
            t0 = time.time()
            _, best, quick = policies.exact(w, crew, todo, now)
            seconds = time.time() - t0
            before = sum(sim.plan_cost(w, c, c.plan, now)[0] for c in crew)
            policies.rule("cheapest")(w, crew, todo, now)
            single = sum(sim.plan_cost(w, c, c.plan, now)[0] for c in crew) - before
            rows.append((best, quick, single, seconds))
        a = np.array(rows)
        out[str(size)] = {"moments": MOMENTS, "columns_per_courier": 2 ** size - 1, "exact": a[:, 0].mean(),
                          "quick_extra": a[:, 1].sum() / a[:, 0].sum() - 1, "quick_same": int((a[:, 1] <= a[:, 0] + 1e-6).sum()),
                          "quick_worst": float((a[:, 1] / a[:, 0]).max() - 1), "one_by_one_extra": a[:, 2].sum() / a[:, 0].sum() - 1,
                          "seconds": a[:, 3].mean()}
        print(size, rounded(out[str(size)], 4), flush=True)
    save_json(RESULTS / "ip_gap.json", rounded(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
