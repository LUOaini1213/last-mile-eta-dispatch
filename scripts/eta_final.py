"""The run on the final days (24 Sep to 31 Oct), settings taken from results/eta_tuning.json.

This is the second one: after the first, a check found a stronger simple rule. It was added as a rule and as
information for the models, everything was tuned again on the tuning days, and this was run once more. The first
results are kept in results/eta_first_run.json.

    python scripts/eta_final.py            stops if the result is already there
    python scripts/eta_final.py --recheck  runs again and only compares with the stored numbers
"""
from __future__ import annotations

import re
import sys
import time

import numpy as np
import pandas as pd

from common import LOCAL, RESULTS, commit, read_json, rounded, save_json
from eta_tune import COURIER_TABLE, part
from lastmile import eta
from lastmile.data import DAY

OUT = RESULTS / "eta_final.json"
SEEDS = range(5)
SLOTS = [("9 点前", 0, 540), ("9 点到 10 点", 540, 600), ("10 点到 11 点", 600, 660), ("11 点到 13 点", 660, 780), ("13 点以后", 780, 1440)]
HANDS = [("1 到 3 件", 1, 4), ("4 到 8 件", 4, 9), ("9 到 15 件", 9, 16), ("16 件以上", 16, 999)]


def best(prefix: str) -> str:
    rows = {k: v["mae"] for k, v in read_json(RESULTS / "eta_tuning.json").items() if k.startswith(prefix)}
    return min(rows, key=rows.get)


def build(kind: str, seed: int = 0):
    """A fresh model with the settings that did best on the tuning days."""
    v = [float(s) for s in re.findall(r"[\d.]+(?:e-?\d+)?", best(kind))]
    if kind == "linear":
        return eta.Linear(v[0], int(v[1]))
    if kind == "trees":
        return eta.Trees(int(v[0]), int(v[1]), seed=seed)
    return eta.Network((int(v[0]), int(v[1])), int(v[2]), v[3], v[4], seed=seed)


def groups(f: pd.DataFrame, y: np.ndarray, p: np.ndarray, add: float) -> dict:
    out = {"slot": {}, "hand": {}, "courier": {}, "period": {}}
    for name, lo, hi in SLOTS:
        out["slot"][name] = (f.minute >= lo) & (f.minute < hi)
    for name, lo, hi in HANDS:
        out["hand"][name] = (f.on_hand >= lo) & (f.on_hand < hi)
    out["courier"] = {"训练段里有的快递员": f.known, "训练段里没有的快递员": ~f.known}
    out["period"] = {"9 月 24 日到 30 日": f.day <= 152, "10 月 1 日到 7 日": (f.day >= 153) & (f.day <= 159), "10 月 8 日到 31 日": f.day >= 160}
    return {g: {k: eta.score(y[m.to_numpy()], p[m.to_numpy()], add) for k, m in v.items() if m.sum() > 0} for g, v in out.items()}


def by_day_interval(day: np.ndarray, diff: np.ndarray, times: int = 2000) -> list[float]:
    """95% interval of the mean difference when whole days are drawn again with replacement."""
    g = pd.DataFrame({"day": day, "v": diff}).groupby("day").v.agg(["sum", "size"]).to_numpy(float)
    pick = np.random.default_rng(0).integers(0, len(g), (times, len(g)))
    s = g[pick].sum(1)
    return [float(v) for v in np.quantile(s[:, 0] / s[:, 1], [0.025, 0.975])]


def run_city(city: str) -> dict:
    f, y = part(city, "train")
    ft, yt = part(city, "tune")
    fe, ye = part(city, "final")
    fe["known"] = fe.courier.isin(f.courier.unique())
    whole = pd.read_pickle(LOCAL / f"{city}.pkl")
    rest = whole[(whole.split == "final") & (whole.d > whole.a) & (whole.d // DAY != whole.day)].reset_index(drop=True)
    yr = (rest.d - rest.a).to_numpy(float)
    made = {"table": [eta.MedianTable([["region", "hour"], ["region"]]).fit(f, y)],
            "table_courier": [eta.MedianTable(COURIER_TABLE).fit(f, y)],
            "habit": [eta.Habit(eta.MedianTable(COURIER_TABLE)).fit(f, y)],
            "nearby": [eta.Habit(eta.MedianTable(COURIER_TABLE), "near_left").fit(f, y)],
            "linear": [build("linear").fit(f, y)],
            "trees": [build("trees", s).fit(f, y, ft, yt) for s in SEEDS],
            "network": [build("network", s).fit(f, y, ft, yt) for s in SEEDS]}
    out, keep = {"parcels": len(ye), "not_same_day": len(yr), "methods": {}}, {}
    for name, models in made.items():
        rows = []
        for m in models:
            pt, pe = m.predict(ft), m.predict(fe)
            add = eta.stretch(yt, pt[:, 0], pt[:, 2])
            plain, wide = eta.score(ye, pe), eta.score(ye, pe, add)
            late = eta.score(yr, m.predict(rest), add) if len(yr) else None
            n = len(ye) + len(yr)
            rows.append({"mae": plain["mae"], "within30": plain["within30"], "cover_plain": plain["cover"], "width_plain": plain["width"],
                         "added": add, "cover": wide["cover"], "width": wide["width"], "bias": float(np.mean(pe[:, 1] - ye)),
                         "mae_with_overnight": (plain["mae"] * len(ye) + late["mae"] * len(yr)) / n if late else plain["mae"],
                         "cover_with_overnight": (wide["cover"] * len(ye) + late["cover"] * len(yr)) / n if late else wide["cover"]})
            keep.setdefault(name, []).append((pe, add))
        out["methods"][name] = {"runs": rows, "mean": {k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
                                "low": {k: min(r[k] for r in rows) for k in rows[0]}, "high": {k: max(r[k] for r in rows) for k in rows[0]}}
        print(city, name, rounded(out["methods"][name]["mean"], 3), flush=True)
    err = {k: np.mean([np.abs(p[:, 1] - ye) for p, _ in v], 0) for k, v in keep.items()}
    out["difference"] = {f"{a} - {b}": {"mean": float((err[a] - err[b]).mean()), "interval": by_day_interval(fe.day.to_numpy(), err[a] - err[b])}
                         for a, b in (("nearby", "habit"), ("linear", "nearby"), ("trees", "nearby"), ("network", "nearby"), ("trees", "linear"), ("network", "trees"))}
    first = {k: v[0] for k, v in keep.items()}
    out["groups"] = {k: groups(fe, ye, *first[k]) for k in ("nearby", "linear", "trees", "network")}
    bins = np.arange(-300, 301, 30)
    out["errors"] = {k: {"from": bins[:-1].tolist(), "share": [float(v) for v in np.histogram(np.clip(p[:, 1] - ye, -299, 299), bins)[0] / len(ye)]}
                     for k, (p, _) in first.items()}
    near = lambda p: [float(np.median(ye[(p >= lo) & (p < lo + 60)])) if ((p >= lo) & (p < lo + 60)).sum() > 50 else None for lo in range(0, 600, 60)]
    out["true_median_by_guess"] = {k: near(p[:, 1]) for k, (p, _) in first.items()}
    return out


def main() -> int:
    if OUT.exists() and "--recheck" not in sys.argv:
        print("the final run has been done; use --recheck to repeat it for comparison")
        return 1
    t0 = time.time()
    settings = {k: best(k) for k in ("linear", "trees", "network")}
    out = {"settings": settings, "commit": commit(), "when": time.strftime("%Y-%m-%d %H:%M"), "cities": {c: run_city(c) for c in ("yt", "jl")}}
    out["seconds"] = round(time.time() - t0)
    out = rounded(out)
    if "--recheck" in sys.argv and OUT.exists():
        old, rows = read_json(OUT), []
        for c in out["cities"]:
            for m, v in out["cities"][c]["methods"].items():
                rows.append({"city": c, "method": m, "stored": old["cities"][c]["methods"][m]["mean"]["mae"], "now": v["mean"]["mae"]})
        save_json(RESULTS / "eta_recheck.json", {"commit": commit(), "when": out["when"], "rows": rows,
                                                "largest_difference": max(abs(r["stored"] - r["now"]) for r in rows)})
        print(read_json(RESULTS / "eta_recheck.json"))
        return 0
    save_json(OUT, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
