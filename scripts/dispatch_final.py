"""All dispatch rules on the final days, with the settings chosen on the tuning days.

    python scripts/dispatch_final.py             resumes; writes results/dispatch_final.json
    python scripts/dispatch_final.py --recheck   plays the base case again and compares every day with the stored one

Cases: exact average times; the dispatcher's times 20% too low, 20% too high; every courier with an own pace
between 0.8 and 1.2 that the dispatcher does not know; the promise 3 or 5 hours instead of 4; 20% fewer couriers.
"""
from __future__ import annotations

import re
import sys

import numpy as np

from common import RESULTS, commit, read_json, rounded, save_json
from lastmile import policies, sim
from lastmile.check import check_day
from lastmile.sim import Weights
from worlds import FINAL_DAYS, REGIONS, world

OUT = RESULTS / "dispatch_final.json"
RUNS = RESULTS / "dispatch_runs.json"
CASES = {"base": (None, "none", 1.0), "low": (None, "low", 1.0), "high": (None, "high", 1.0), "each": (None, "each", 1.0),
         "promise3": (180.0, "none", 1.0), "promise5": (300.0, "none", 1.0), "fewer": (None, "none", 0.8)}
KEYS = ("on_time", "minutes", "p90", "km", "busy_sd", "busy")


def chosen() -> dict[str, tuple]:
    """family -> (policy maker, minutes between decisions, late weight)"""
    t, out = read_json(RESULTS / "dispatch_tuning.json"), {}
    for family, name in t["chosen"].items():
        r = t["settings"][name]
        if family.startswith("together"):
            make = lambda seen, a=family.endswith("again"): policies.together(again=a, seen=seen)
        else:
            room = re.search(r"room=(\d+)", name)
            make = lambda seen, f=family, q=room: policies.rule(f.replace(" in order", ""), int(q[1]) if q else float("inf"), "in order" in f)
        out[family] = (make, r["every"], r["late"])
    return out


def record(w, res, m):
    return {"t": w.t, "x": w.x, "y": w.y, "station": w.station, "promise": w.promise, "per_km": w.per_km, "load": w.load, "stop": w.stop,
            "road_factor": w.road_factor, "pace": w.pace, "shifts": w.shifts, "log": res["log"], "left": len(res["left"]), "claimed": m}


def interval(d: np.ndarray, times: int = 5000) -> list[float]:
    """95% interval of the mean when region-days are drawn again with replacement."""
    pick = np.random.default_rng(0).integers(0, len(d), (times, len(d)))
    return [float(v) for v in np.quantile(d[pick].mean(1), [0.025, 0.975])]


def summarise(runs: dict) -> dict:
    t = read_json(RESULTS / "dispatch_tuning.json")
    now, wait = t["settings"][t["best_at_once"]]["family"], t["settings"][t["best_together"]]["family"]
    out = {"promise": t["promise"], "region_days": len(REGIONS) * len(FINAL_DAYS), "best_at_once": now, "best_together": wait, "cases": {}}
    for case in CASES:
        rows = {k.split("|")[1]: v for k, v in runs.items() if k.startswith(case + "|")}
        if not rows:
            continue
        table = {f: {k: float(np.mean([m[k] for m in v["days"]])) for k in KEYS} for f, v in rows.items()}
        diff = {}
        for other in (now, "together") if now != "together" else (now,):
            if other == wait:
                continue
            diff[other] = {}
            for k in ("on_time", "minutes", "km"):
                d = np.array([a[k] - b[k] for a, b in zip(rows[wait]["days"], rows[other]["days"])])
                diff[other][k] = {"mean": float(d.mean()), "interval": interval(d)}
            diff[other]["days_better"] = int(sum(a["minutes"] < b["minutes"] for a, b in zip(rows[wait]["days"], rows[other]["days"])))
        out["cases"][case] = {"table": table, "together_minus": diff}
    out["parcels"] = int(sum(m["parcels"] for m in runs[f"base|{now}"]["days"]))
    out["checked"] = {"days": sum(len(v["days"]) for v in runs.values()), "wrong": sum(v["wrong"] for v in runs.values())}
    seen = [s for k, v in runs.items() if k.startswith("base|together") for s in v["seen"] if s[0] >= 2]
    out["small_decisions"] = {"count": len(seen), "same": sum(q <= b + 1e-6 for _, b, q in seen),
                              "extra": float(sum(q for _, _, q in seen) / max(sum(b for _, b, _ in seen), 1e-9) - 1)}
    return out


def recheck() -> int:
    promise, runs = read_json(RESULTS / "dispatch_tuning.json")["promise"], read_json(RUNS)["runs"]
    days = different = 0
    for family, (make, every, late) in chosen().items():
        for old in runs[f"base|{family}"]["days"]:
            w = world(old["region"], old["day"], promise, weights=Weights(late=late))
            m = rounded(sim.measure(w, sim.run(w, make([]), every)), 6)
            days, different = days + 1, different + any(m[k] != old[k] for k in KEYS)
        print(family, days, different, flush=True)
    save_json(RESULTS / "dispatch_recheck.json", {"commit": commit(), "days": days, "different": different})
    return int(different > 0)


def main() -> int:
    if "--recheck" in sys.argv:
        return recheck()
    promise = read_json(RESULTS / "dispatch_tuning.json")["promise"]
    runs = read_json(RUNS)["runs"] if RUNS.exists() else {}
    for case, (own, error, share) in CASES.items():
        for family, (make, every, late) in chosen().items():
            key = f"{case}|{family}"
            if key in runs or (case == "fewer" and family.startswith("recorded")):
                continue
            rows, seen, wrong = [], [], 0
            for r in REGIONS:
                for d in FINAL_DAYS:
                    w = world(r, d, own or promise, error, weights=Weights(late=late))
                    if share < 1:
                        w = world(r, d, own or promise, error, max(2, round(w.couriers * share)), weights=Weights(late=late))
                    res = sim.run(w, make(seen), every)
                    m = sim.measure(w, res)
                    problems = check_day(record(w, res, m))
                    if problems:
                        print(key, r, d, problems[:3], flush=True)
                    wrong += bool(problems)
                    rows.append({"region": r, "day": d, "couriers": w.couriers, **m})
            runs[key] = rounded({"days": rows, "wrong": wrong, "seen": seen if case == "base" else []}, 6)
            save_json(RUNS, {"commit": commit(), "runs": runs})
            print(key, {k: round(float(np.mean([m[k] for m in rows])), 3) for k in KEYS}, "wrong", wrong, flush=True)
    save_json(OUT, rounded(summarise(runs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
