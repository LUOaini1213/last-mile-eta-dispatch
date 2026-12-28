"""Small made-up data for the tests; nothing here comes from the real records."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))

from lastmile.data import DAY, split_of  # noqa: E402
from lastmile.sim import World  # noqa: E402


def parcels(days: int = 40, couriers: int = 4, seed: int = 0) -> pd.DataFrame:
    """Records with the columns that data.load returns."""
    rng, rows, order = np.random.default_rng(seed), [], 0
    for c in range(couriers):
        for day in range(days):
            waves = [day * DAY + 480 + int(rng.integers(0, 90)), day * DAY + 780 + int(rng.integers(0, 60))]
            clock = waves[0] + 20
            for w in waves:
                clock = max(clock, w + 10)
                for _ in range(int(rng.integers(3, 8))):
                    clock += int(rng.integers(6, 20))
                    late = clock + (DAY if rng.random() < 0.02 else 0)
                    rows.append((order, c % 2, c, int(rng.integers(0, 12)), int(rng.integers(0, 3)), float(w), float(late),
                                 rng.normal(0, 2), rng.normal(0, 2), 0.1, -0.2))
                    order += 1
    df = pd.DataFrame(rows, columns=["order_id", "region", "courier", "aoi", "aoi_type", "a", "d", "x", "y", "ax", "ay"])
    df["cx"], df["cy"] = 3.0 * df.region, 0.0
    df["day"] = (df.a // DAY).astype(int)
    df["split"] = split_of(df.day.to_numpy())
    return df.sort_values(["courier", "a", "order_id"]).reset_index(drop=True)


def small_world(n: int = 12, couriers: int = 3, seed: int = 0, **kw) -> World:
    rng = np.random.default_rng(seed)
    base = dict(t=sorted(float(v) for v in rng.integers(480, 700, n)), x=rng.normal(0, 3, n).tolist(), y=rng.normal(0, 3, n).tolist(),
                station=(0.0, 0.0), couriers=couriers, promise=120.0, per_km=4.0, load=5.0, stop=rng.uniform(4, 16, n).tolist(),
                stop_guess=10.0, road_factor=1.5, recorded=[int(v) for v in rng.integers(0, couriers, n)])
    return World(**{**base, **kw})


def as_record(w: World, result: dict, claimed: dict) -> dict:
    return {"t": w.t, "x": w.x, "y": w.y, "station": w.station, "promise": w.promise, "per_km": w.per_km, "load": w.load, "stop": w.stop,
            "road_factor": w.road_factor, "pace": w.pace, "shifts": w.shifts, "log": result["log"], "left": len(result["left"]), "claimed": claimed}
