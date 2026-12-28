"""Real days turned into simulation input."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from common import LOCAL, RESULTS, read_json
from lastmile.data import DAY
from lastmile.sim import Weights, World

REGIONS = (111, 86, 140)                       # the three busiest regions of Yantai
TUNE_DAYS = tuple(range(112, 146, 6))          # 6 days, 21 August to 20 September
FINAL_DAYS = tuple(range(147, 184, 4))         # 10 days, 25 September to 31 October


@functools.lru_cache(maxsize=1)
def records() -> pd.DataFrame:
    df = pd.read_pickle(LOCAL / "yt.pkl")
    return df[["order_id", "region", "courier", "a", "d", "day", "x", "y", "split"]]


@functools.lru_cache(maxsize=1)
def params() -> dict:
    return read_json(RESULTS / "sim_params.json")


def draws(region: int, day: int, n: int, stops: int = 1) -> list[float]:
    """True minutes at each address, drawn from the measured distribution; the same for every rule."""
    u = np.random.default_rng([region, day, stops]).random(n)
    return [float(v) for v in np.interp(u, np.linspace(0, 1, 101), params()["stop_quantiles"])]


def world(region: int, day: int, promise: float, error: str = "none", couriers: int | None = None,
          shifts: list | None = None, weights: Weights = Weights(), stops: int = 1) -> World:
    df = records()
    s = df[(df.region == region) & (df.day == day)].sort_values(["a", "order_id"])
    p = params()
    who = sorted(s.courier.unique())
    k = couriers or (len(shifts) if shifts else len(who))
    pace = None
    if error == "each":                         # everybody has an own pace, the dispatcher uses the average
        pace = [float(v) for v in np.random.default_rng([region, day, 2]).uniform(0.8, 1.2, k)]
    return World(t=[float(v) for v in s.a - day * DAY], x=s.x.tolist(), y=s.y.tolist(), station=tuple(p["stations"][str(region)]),
                 couriers=k, promise=promise, per_km=p["minutes_per_straight_km"], load=p["load_minutes"],
                 stop=draws(region, day, len(s), stops), stop_guess=p["stop_mean"], road_factor=p["road_factor"],
                 guess={"low": 0.8, "high": 1.2}.get(error, 1.0), pace=pace,
                 recorded=[who.index(c) for c in s.courier] if k == len(who) and not shifts else None, shifts=shifts, weights=weights)
