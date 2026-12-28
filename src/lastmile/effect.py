"""How many minutes does one more parcel in the hand add? Two ways, both from observed data only.

Neither is an experiment. Both compare parcels that look alike in what is recorded; whatever is not recorded
(rain, helpers, a second job) can still make them differ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NUMBERS = ["minute", "dist", "since_first", "ca_clock_left"]      # known at accept time and not a result of the load


def waves(f: pd.DataFrame, y: np.ndarray, pause: float = 30.0) -> pd.DataFrame:
    """One row per wave. Parcels are scanned one after the other, so the count in the hand at the first scan says
    little; a wave is everything a courier accepts without a break of more than `pause` minutes, its load is the
    hand at the last scan, its outcome the mean minutes of its parcels."""
    t = f[["courier", "hour", "weekday", "aoi_type", "on_hand", "day", *NUMBERS]].assign(y=y).dropna(subset=["dist"])
    t["ca_clock_left"] = t.ca_clock_left.fillna(t.ca_clock_left.mean())
    t = t.sort_values(["courier", "day", "minute", "on_hand"])
    new = (t.groupby(["courier", "day"]).minute.diff().fillna(1e9) > pause).cumsum()
    g = t.groupby(new)
    out = g[["courier", "day", "hour", "weekday", "minute", "since_first"]].first()
    return out.assign(aoi_type=g.aoi_type.first(), dist=g.dist.mean(), ca_clock_left=g.ca_clock_left.mean(), on_hand=g.on_hand.last(),
                      y=g.y.mean()).reset_index(drop=True)


def within(v: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Subtract the mean of the group from every column."""
    n = np.bincount(group)
    return np.stack([c - (np.bincount(group, c) / np.maximum(n, 1))[group] for c in v.T], 1)


def regression(t: pd.DataFrame) -> dict:
    """Least squares inside the same courier and hour, with distance, clock, week and place type held fixed."""
    group = t.groupby(["courier", "hour"]).ngroup().to_numpy()
    dummies = [(t[c] == v).to_numpy(float) for c in ("weekday", "aoi_type") for v in sorted(t[c].unique())[1:]]
    nums = [t[c].to_numpy(float) for c in NUMBERS]
    x = np.stack([t.on_hand.to_numpy(float), *nums, *[v ** 2 / 1000 for v in nums], *dummies], 1)
    x, y = within(x, group), within(t[["y"]].to_numpy(float), group)[:, 0]
    keep = x.std(0) > 1e-9
    x = x[:, keep]
    inv = np.linalg.pinv(x.T @ x)
    b = inv @ (x.T @ y)
    e = y - x @ b
    who = t.groupby("courier").ngroup().to_numpy()                        # waves of one courier are not independent
    s = np.stack([np.bincount(who, x[:, j] * e) for j in range(x.shape[1])], 1)
    se = float(np.sqrt((inv @ (s.T @ s) @ inv)[0, 0]))
    return {"minutes_per_parcel": float(b[0]), "interval": [float(b[0] - 1.96 * se), float(b[0] + 1.96 * se)], "waves": len(t)}


def matching(t: pd.DataFrame, rng: np.random.Generator, draws: int = 2000) -> dict:
    """Pair a wave with a full hand (more than the usual for this courier and hour) with the most similar wave
    of the same courier and hour with a light hand. Extra minutes divided by extra parcels. A light wave can be the
    partner of several full ones, so whole couriers are drawn again for the interval."""
    z = t[NUMBERS].to_numpy(float)
    z = (z - z.mean(0)) / (z.std(0) + 1e-9)
    dy, dh, who = [], [], []
    code = t.groupby("courier").ngroup().to_numpy()
    for idx in t.groupby(["courier", "hour"]).indices.values():
        if len(idx) < 10:
            continue
        hand = t.on_hand.to_numpy(float)[idx]
        mid = np.median(hand)
        full, light = idx[hand > mid], idx[hand <= mid]
        if len(full) < 3 or len(light) < 3:
            continue
        gap = ((z[full][:, None, :] - z[light][None, :, :]) ** 2).sum(2)
        j = gap.argmin(1)
        ok = gap[np.arange(len(full)), j] < 0.5                            # nothing similar enough: leave it out
        a, b = full[ok], light[j[ok]]
        dy.append(t.y.to_numpy(float)[a] - t.y.to_numpy(float)[b])
        dh.append(t.on_hand.to_numpy(float)[a] - t.on_hand.to_numpy(float)[b])
        who.append(code[a])
    dy, dh, who = np.concatenate(dy), np.concatenate(dh), np.concatenate(who)
    g = pd.DataFrame({"d": who, "y": dy, "h": dh}).groupby("d")[["y", "h"]].sum().to_numpy()
    s = g[rng.integers(0, len(g), (draws, len(g)))].sum(1)
    return {"minutes_per_parcel": float(dy.sum() / dh.sum()), "interval": [float(v) for v in np.quantile(s[:, 0] / s[:, 1], [.025, .975])],
            "pairs": len(dy), "more_parcels": float(dh.mean())}


def naive(t: pd.DataFrame) -> float:
    """Slope with nothing held fixed."""
    h = t.on_hand - t.on_hand.mean()
    return float((h * t.y).sum() / (h ** 2).sum())


def made_up(t: pd.DataFrame, effect: float, hidden: float, rng: np.random.Generator) -> pd.DataFrame:
    """Same couriers, hours and distances, but the hand and the minutes are generated: the answer is known.
    hidden > 0 adds something nobody recorded (a bad day) that fills hands and slows delivery at the same time."""
    out = t.copy()
    skill = dict(zip(sorted(t.courier.unique()), rng.normal(0, 1, t.courier.nunique())))
    s = t.courier.map(skill).to_numpy()
    days = t.groupby(["courier", "day"]).ngroup().to_numpy()
    bad = rng.normal(0, 1, days.max() + 1)[days]
    hand = 10 - 3 * s + 0.01 * (600 - t.minute) + 0.4 * t.dist + hidden * 2 * bad + rng.normal(0, 3, len(t))
    out["on_hand"] = np.maximum(1, np.round(hand))
    out["y"] = 80 - 25 * s + 0.15 * (900 - t.minute) + 3 * t.dist + effect * out.on_hand + hidden * 20 * bad + rng.normal(0, 40, len(t))
    return out
