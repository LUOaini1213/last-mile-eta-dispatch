"""Minutes per kilometre and minutes per stop, estimated from the training days only.

    python scripts/sim_params.py          writes results/sim_params.json
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from common import LOCAL, RESULTS, read_json, rounded, save_json
from lastmile.data import stations

LOAD_MINUTES = 5.0          # assumption: one visit to the station takes this long, however many parcels are picked up


def median_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """a, b that minimise sum |y - a - b x|, solved as a linear programme."""
    n = len(x)
    from scipy.sparse import csc_matrix, eye, hstack
    a = hstack([csc_matrix(np.c_[np.ones(n), x]), eye(n), -eye(n)], format="csc")
    r = linprog(np.r_[0, 0, np.ones(2 * n)], A_eq=a, b_eq=y, bounds=[(None, None)] * 2 + [(0, None)] * (2 * n), method="highs")
    return float(r.x[0]), float(r.x[1])


def main() -> int:
    df = pd.read_pickle(LOCAL / "yt.pkl")
    s = df[(df.split == "train") & (df.d > df.a) & (df.d // 1440 == df.day)].sort_values(["courier", "day", "d", "order_id"])
    g = s.groupby(["courier", "day"])
    gap, km = g.d.diff(), np.hypot(g.x.diff(), g.y.diff())
    ok = gap.notna() & (gap <= 60) & (km <= 5)
    gap, km = gap[ok].to_numpy(), km[ok].to_numpy()
    pick = np.random.default_rng(0).choice(len(gap), 20000, replace=False)
    stop, per_km = median_line(km[pick], gap[pick])
    left = np.clip(gap[km <= 0.5] - per_km * km[km <= 0.5], 2, 60)
    factor = read_json(RESULTS / "detour.json")["factor"]
    used = sorted(int(r) for r in df[df.split == "final"].region.value_counts().index)
    st = stations(df)
    out = {"pairs": int(ok.sum()), "pairs_in_regression": len(pick), "median_stop": stop, "minutes_per_straight_km": per_km,
           "road_factor": factor, "road_km_h": 60 * factor / per_km, "load_minutes": LOAD_MINUTES,
           "stop_mean": float(left.mean()), "stop_quantiles": [float(v) for v in np.quantile(left, np.linspace(0, 1, 101))],
           "stations": {str(r): st[r] for r in used if r in st}}
    save_json(RESULTS / "sim_params.json", rounded(out, 3))
    print({k: v for k, v in rounded(out, 3).items() if k not in ("stop_quantiles", "stations")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
