"""Try settings on the tuning days (18 Aug to 23 Sep). Never reads a parcel of the final days.

    python scripts/eta_tune.py            resumes; every setting is stored as soon as it is done
"""
from __future__ import annotations

import itertools
import sys
import time

import numpy as np
import pandas as pd

from common import LOCAL, RESULTS, read_json, rounded, save_json
from lastmile import eta, features
from lastmile.data import DAY

OUT = RESULTS / "eta_tuning.json"


def part(city: str, split: str) -> tuple[pd.DataFrame, "pd.Series"]:
    """Parcels of one period that arrived on their own day, with the minutes they took."""
    df = pd.read_pickle(LOCAL / f"{city}.pkl")
    y = df.d - df.a
    s = df[(df.split == split) & (y > 0) & (df.d // DAY == df.day)].reset_index(drop=True)
    return s, (s.d - s.a).to_numpy(float)


COURIER_TABLE = [["courier", "hour"], ["region", "hour"], ["region"]]


def near_grid(done: dict) -> None:
    """How far, how long ago and how different in accept time a past parcel may be. The best one is features.NEAR."""
    df = pd.read_pickle(LOCAL / "yt.pkl")
    f, y = part("yt", "train")
    ft, yt = part("yt", "tune")
    table = eta.MedianTable(COURIER_TABLE).fit(f, y)
    rows = ((df.split == "tune") & (df.d > df.a) & (df.d // DAY == df.day)).to_numpy()
    for km, days, minutes in itertools.product((0.05, 0.15, 0.4), (7, 14, 28), (30, 60, 120)):
        name = f"nearby km={km} days={days} minutes={minutes}"
        if name in done:
            continue
        t0, h = time.time(), eta.Habit(table, "near_left")
        h.spread = (0.0, 0.0)
        r = eta.score(yt, h.predict(ft.assign(near_left=features.nearby(df, km, days, minutes, rows)[0][rows] - ft.minute)))
        done[name] = rounded({"mae": r["mae"], "within30": r["within30"], "seconds": time.time() - t0})
        save_json(OUT, done)
        print(name, done[name], flush=True)


def grid():
    yield "table region hour", lambda: eta.MedianTable([["region", "hour"], ["region"]])
    yield "table courier hour", lambda: eta.MedianTable(COURIER_TABLE)
    yield "habit", lambda: eta.Habit(eta.MedianTable(COURIER_TABLE))
    for s, n in itertools.product((1, 100, 10000), (0, 30)):
        yield f"linear shrink={s} rounds={n}", lambda s=s, n=n: eta.Linear(s, n)
    for leaves, least in itertools.product((31, 127, 255), (50, 300)):
        yield f"trees leaves={leaves} least={least}", lambda a=leaves, b=least: eta.Trees(a, b)
    for hidden, dim, rate, drop in (((64, 32), 8, 2e-3, .1), ((128, 64), 8, 2e-3, .1), ((128, 64), 16, 1e-3, .2),
                                    ((64, 32), 16, 5e-3, .1), ((256, 64), 16, 1e-3, .3)):
        yield f"network hidden={hidden[0]},{hidden[1]} courier={dim} rate={rate} drop={drop}", \
            lambda h=hidden, d=dim, r=rate, q=drop: eta.Network(h, d, r, q)


def main() -> int:
    done = read_json(OUT) if OUT.exists() else {}
    near_grid(done)
    f, y = part("yt", "train")
    ft, yt = part("yt", "tune")
    for name, make in grid():
        if name in done:
            continue
        t0, m = time.time(), make()
        if isinstance(m, eta.Trees):
            m.fit(f, y, ft, yt, levels=(0.5,))
            p = m.predict(ft)[:, [0, 0, 0]]
        elif isinstance(m, eta.Network):
            p = m.fit(f, y, ft, yt).predict(ft)
        else:
            p = m.fit(f, y).predict(ft)
        r = eta.score(yt, p)
        done[name] = rounded({"mae": r["mae"], "within30": r["within30"], "seconds": time.time() - t0})
        save_json(OUT, done)
        print(name, done[name], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
