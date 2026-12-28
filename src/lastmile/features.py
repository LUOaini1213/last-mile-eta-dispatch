"""What is known about a parcel at the end of the minute in which it was accepted.

Nothing here may depend on anything that happens later. tests/test_features.py and
scripts/leak_check.py change every later delivery time and check that no feature moves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DAY

WINDOW = 28                                    # days of history, ending with the day before
NUMERIC = ["minute", "on_hand", "same_minute", "done_today", "since_first", "since_last", "dist", "nearer",
           "gap_to_next", "same_area", "c_dur", "c_count", "ca_dur", "ca_count", "ca_clock_left", "a_dur", "r_dur",
           "near_left", "near_weight"]
CATEGORY = ["courier", "region", "aoi_type", "hour", "weekday"]
NEAR = (0.15, 28, 30)                          # km, days, minutes; best on the tuning days, see scripts/eta_tune.py


def state_now(df: pd.DataFrame) -> pd.DataFrame:
    """The courier's own day so far. df must be sorted by courier and accept time."""
    n = len(df)
    out = {k: np.full(n, np.nan) for k in ("on_hand", "same_minute", "done_today", "since_first", "since_last",
                                           "dist", "nearer", "gap_to_next", "same_area")}
    a, d, x, y, ax, ay, aoi = (v.to_numpy() for v in (df.a, df.d, df.x + df.cx, df.y + df.cy, df.ax + df.cx, df.ay + df.cy, df.aoi))
    for idx in df.groupby(["courier", "day"], sort=False).indices.values():
        ta, td = a[idx], d[idx]
        known = ta[None, :] <= ta[:, None]                     # row i sees parcel j: accepted by now
        done = known & (td[None, :] <= ta[:, None])            # and already delivered by now
        hand = known & ~done
        np.fill_diagonal(hand, True)
        out["on_hand"][idx] = hand.sum(1)
        out["same_minute"][idx] = (ta[None, :] == ta[:, None]).sum(1)
        out["done_today"][idx] = done.sum(1)
        out["since_first"][idx] = ta - ta.min()
        last = np.where(done, td[None, :], -np.inf).max(1)
        out["since_last"][idx] = np.where(np.isfinite(last), ta - last, np.nan)
        px, py = x[idx], y[idx]
        to_all = np.hypot(px[None, :] - ax[idx][:, None], py[None, :] - ay[idx][:, None])
        own = np.diagonal(to_all)
        out["dist"][idx] = own
        out["nearer"][idx] = (hand & (to_all < own[:, None])).sum(1)
        apart = np.hypot(px[None, :] - px[:, None], py[None, :] - py[:, None])
        others = hand.copy()
        np.fill_diagonal(others, False)
        near = np.where(others, apart, np.inf).min(1)
        out["gap_to_next"][idx] = np.where(np.isfinite(near), near, np.nan)
        out["same_area"][idx] = (others & (aoi[idx][None, :] == aoi[idx][:, None])).sum(1)
    return pd.DataFrame(out, index=df.index)


def history(df: pd.DataFrame, keys: list[str], value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and count of value over the last WINDOW days, today not included, for each parcel's key."""
    ok = (df.d > df.a) & (df.d // DAY == df.day)               # finished on its own day, so known the next morning
    t = pd.DataFrame({**{k: df[k] for k in keys}, "day": df.day, "v": np.where(ok, value, 0.0), "n": ok.astype(float)})
    g = t.groupby(keys + ["day"], sort=True)[["v", "n"]].sum().reset_index()
    code = g.groupby(keys, sort=False).ngroup().to_numpy()
    day, v, cnt = g.day.to_numpy(), np.r_[0.0, g.v.cumsum()], np.r_[0.0, g.n.cumsum()]
    stamp = code * 100_000 + day                               # one increasing number line for all keys
    lo = np.searchsorted(stamp, stamp - WINDOW, "left")
    lo = np.maximum(lo, np.searchsorted(code, code, "left"))
    hi = np.searchsorted(stamp, stamp, "left")
    total, count = v[hi] - v[lo], cnt[hi] - cnt[lo]
    g["mean"], g["count"] = np.where(count > 0, total / np.maximum(count, 1), np.nan), count
    m = df[keys + ["day"]].merge(g[keys + ["day", "mean", "count"]], on=keys + ["day"], how="left")
    return m["mean"].to_numpy(), m["count"].to_numpy()


def nearby(df: pd.DataFrame, km: float, days: float, minutes: float, only: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The clock time at which this courier reached places near this address over the last WINDOW days, today not
    included: weighted median, and how much similar history there is (log of the total weight). A past parcel counts
    less the farther away it was, the longer ago, and the more its accept time differs from this one."""
    mid, weight = np.full(len(df), np.nan), np.full(len(df), np.nan)
    x, y, day = (df.x + df.cx).to_numpy(), (df.y + df.cy).to_numpy(), df.day.to_numpy()
    scan, clock = (df.a % DAY).to_numpy(float), (df.d % DAY).to_numpy(float)
    ok = ((df.d > df.a) & (df.d // DAY == df.day)).to_numpy()
    want = np.ones(len(df), bool) if only is None else only
    for idx in df.groupby("courier", sort=False).indices.values():
        for today in np.unique(day[idx[want[idx]]]):
            new = idx[(day[idx] == today) & want[idx]]
            old = idx[(day[idx] < today) & (day[idx] >= today - WINDOW) & ok[idx]]
            if not len(old):
                continue
            old = old[np.argsort(clock[old], kind="stable")]
            power = -(np.hypot(x[new][:, None] - x[old], y[new][:, None] - y[old]) / km + (today - day[old]) / days
                      + np.abs(scan[new][:, None] - scan[old]) / minutes)
            top = power.max(1, keepdims=True)
            run = np.cumsum(np.exp(power - top), 1)
            mid[new] = clock[old][(run >= run[:, -1:] / 2).argmax(1)]
            weight[new] = np.maximum(np.log(run[:, -1]) + top[:, 0], -10)          # -10: nothing similar at all
    return mid, weight


def build(df: pd.DataFrame) -> pd.DataFrame:
    f = state_now(df)
    dur, clock = (df.d - df.a).to_numpy(), (df.d % DAY).to_numpy()
    f["minute"] = df.a % DAY
    f["hour"] = (f.minute // 60).astype(int)
    f["weekday"] = df.day % 7                                  # position in the week; which weekday is not known
    for c in ("courier", "region", "aoi_type"):
        f[c] = df[c]
    f["c_dur"], c_n = history(df, ["courier"], dur)
    f["c_count"] = c_n / WINDOW
    f["ca_dur"], f["ca_count"] = history(df, ["courier", "aoi"], dur)
    f["ca_clock_left"] = history(df, ["courier", "aoi"], clock)[0] - f.minute
    f["a_dur"], _ = history(df, ["aoi"], dur)
    f["r_dur"], _ = history(df.assign(hour=f.hour), ["region", "hour"], dur)
    mid, f["near_weight"] = nearby(df, *NEAR)
    f["near_left"] = mid - f.minute
    return f[NUMERIC + CATEGORY]
