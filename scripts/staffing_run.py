"""Shifts from past volumes, then the same days in the simulation.

    python scripts/staffing_run.py tune     choose how full the plan may be, on the tuning days
    python scripts/staffing_run.py one      choose the best single shift for everybody, on the tuning days
    python scripts/staffing_run.py late     the same, but one or two people come later: how many, from when, on the tuning days
    python scripts/staffing_run.py final    the final days; writes results/staffing.json

Volumes: average parcels per hour of day over the four weeks before the first simulated day.
Minutes of work per parcel: measured in the simulation of the tuning days with the chosen dispatch rule.
"""
from __future__ import annotations

import math
import sys

import numpy as np

from common import RESULTS, commit, read_json, rounded, save_json
from dispatch_final import chosen, interval, record
from lastmile import sim, staffing
from lastmile.check import check_day
from lastmile.data import DAY
from lastmile.sim import Weights
from worlds import FINAL_DAYS, REGIONS, TUNE_DAYS, records, world

OPENS, CLOSES = 8, 20
USES = (0.6, 0.7, 0.8, 0.9, 1.0)
TARGET = 0.9                                    # wanted on-time rate when choosing how full the plan may be
TUNE_OUT, OUT = RESULTS / "staffing_tuning.json", RESULTS / "staffing.json"


def volumes(region: int, first_day: int) -> np.ndarray:
    """Mean parcels accepted per open hour; what comes before opening counts for the first hour."""
    df = records()
    s = df[(df.region == region) & (df.day >= first_day - 28) & (df.day < first_day)]
    hour = np.clip((s.a % DAY // 60).to_numpy(int), OPENS, CLOSES - 1)
    return np.bincount(hour - OPENS, minlength=CLOSES - OPENS) / s.day.nunique()


def policy():
    t = read_json(RESULTS / "dispatch_tuning.json")
    family = t["settings"][t["best_together"]]["family"]
    make, every, late = chosen()[family]
    return family, make, every, late


def minutes_per_parcel(region: int) -> float:
    _, make, every, late = policy()
    busy = parcels = 0.0
    for d in TUNE_DAYS:
        w = world(region, d, 240.0, weights=Weights(late=late))
        m = sim.measure(w, sim.run(w, make([]), every))
        busy, parcels = busy + m["busy"] * w.couriers, parcels + m["parcels"]
    return busy / parcels


def play(region: int, days, team, promise: float) -> tuple[list[dict], int]:
    _, make, every, late = policy()
    rows, wrong = [], 0
    for d in days:
        w = world(region, d, promise, shifts=[s.minutes() for s in team], weights=Weights(late=late))
        res = sim.run(w, make([]), every)
        m = sim.measure(w, res)
        wrong += bool(check_day(record(w, res, m)))
        paid = sum(s.paid for s in team) + m["overtime"] / 60
        rows.append({"region": region, "day": d, "on_time": m["on_time"], "minutes": m["minutes"], "left": m["left"], "paid": paid,
                     "overtime": m["overtime"] / 60})
    return rows, wrong


def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def tune() -> None:
    types = staffing.shift_types(OPENS, CLOSES)
    each = {r: minutes_per_parcel(r) for r in REGIONS}
    table = {}
    for use in USES:
        rows = []
        for r in REGIONS:
            count, _ = staffing.plan(volumes(r, TUNE_DAYS[0]) * each[r], types, use, opens=OPENS, closes=CLOSES)
            rows += play(r, TUNE_DAYS, staffing.team_of(count, types), 240.0)[0]
        table[str(use)] = {k: mean(rows, k) for k in ("on_time", "minutes", "paid")}
        print(use, table[str(use)], flush=True)
    good = [u for u in USES if table[str(u)]["on_time"] >= TARGET]
    save_json(TUNE_OUT, rounded({"minutes_per_parcel": each, "target": TARGET, "table": table, "chosen": max(good) if good else min(USES)}))


def one() -> None:
    """Everybody on the same shift: which one is best, with at least as many hours as the plan?"""
    t, types = read_json(TUNE_OUT), staffing.shift_types(OPENS, CLOSES)
    hours = {r: staffing.plan(volumes(r, TUNE_DAYS[0]) * t["minutes_per_parcel"][str(r)], types, t["chosen"], opens=OPENS, closes=CLOSES)[1] for r in REGIONS}
    table = {}
    for s in types:
        if s.length == 4 or s.start > 11:
            continue
        rows = []
        for r in REGIONS:
            rows += play(r, TUNE_DAYS, [s] * math.ceil(hours[r] / s.paid), 240.0)[0]
        table[f"{s.start}-{s.start + s.length}"] = {"start": s.start, "length": s.length, "break": s.pause, **{k: mean(rows, k) for k in ("on_time", "minutes", "paid")}}
        print(table[f"{s.start}-{s.start + s.length}"], flush=True)
    save_json(TUNE_OUT, rounded({**t, "one_shift": table, "one_shift_chosen": max(table, key=lambda k: table[k]["on_time"])}))


def most(count: int, first: staffing.Shift, late: int, start: int) -> list[staffing.Shift]:
    """Everybody on one shift, except `late` people who begin at `start` and work just as long."""
    return [first] * (count - late) + [staffing.Shift(start, first.length, first.pause and start + first.pause - first.start)] * late


def late() -> None:
    t, types = read_json(TUNE_OUT), staffing.shift_types(OPENS, CLOSES)
    v = t["one_shift"][t["one_shift_chosen"]]
    first, table = staffing.Shift(v["start"], v["length"], v["break"]), {}
    for n in (1, 2):
        for start in (13, 14):
            rows = []
            for r in REGIONS:
                hours = staffing.plan(volumes(r, TUNE_DAYS[0]) * t["minutes_per_parcel"][str(r)], types, t["chosen"], opens=OPENS, closes=CLOSES)[1]
                rows += play(r, TUNE_DAYS, most(math.ceil(hours / first.paid), first, n, start), 240.0)[0]
            table[f"{n} from {start}"] = {"late": n, "start": start, **{k: mean(rows, k) for k in ("on_time", "minutes", "paid")}}
            print(n, start, table[f"{n} from {start}"], flush=True)
    save_json(TUNE_OUT, rounded({**t, "late_shift": table, "late_shift_chosen": max(table, key=lambda k: table[k]["on_time"])}))


def final() -> None:
    t = read_json(TUNE_OUT)
    types = staffing.shift_types(OPENS, CLOSES)
    out = {"commit": commit(), "use": t["chosen"], "dispatch": policy()[0], "regions": {}, "rows": {"planned": [], "one": [], "late": [], "flat": []}}
    v = t["one_shift"][t["one_shift_chosen"]]
    single = staffing.Shift(v["start"], v["length"], v["break"])
    wrong = 0
    for r in REGIONS:
        vol = volumes(r, FINAL_DAYS[0])
        count, hours = staffing.plan(vol * t["minutes_per_parcel"][str(r)], types, t["chosen"], opens=OPENS, closes=CLOSES)
        team = staffing.team_of(count, types)
        rows, bad = play(r, FINAL_DAYS, team, 240.0)
        wrong += bad
        level = math.ceil(hours / (CLOSES - OPENS))
        flats = {}
        for n in range(level, level + 7):                        # how many would the flat plan need to be as good?
            level_team, flat_hours = staffing.flat(n, OPENS, CLOSES)
            got, bad = play(r, FINAL_DAYS, level_team, 240.0)
            wrong += bad
            flats[n] = {"hours": flat_hours, "on_time": mean(got, "on_time"), "minutes": mean(got, "minutes"), "paid": mean(got, "paid"), "left": mean(got, "left")}
            if n == level:
                out["rows"]["flat"] += got
            elif flats[n]["on_time"] >= mean(rows, "on_time"):
                break
        people = math.ceil(hours / single.paid)
        same, bad = play(r, FINAL_DAYS, [single] * people, 240.0)
        wrong += bad
        out["rows"]["one"] += same
        w = t["late_shift"][t["late_shift_chosen"]]
        later, bad = play(r, FINAL_DAYS, most(people, single, w["late"], w["start"]), 240.0)
        wrong += bad
        out["rows"]["late"] += later
        out["rows"]["planned"] += rows
        out["regions"][str(r)] = {
            "volume": vol.tolist(), "shifts": [{"start": s.start, "end": s.start + s.length, "break": s.pause, "couriers": c}
                                               for c, s in zip(count, types) if c],
            "on_duty": staffing.on_duty(team, OPENS, CLOSES), "hours": hours, "one_people": people, "one": {k: mean(same, k) for k in ("on_time", "minutes", "paid", "left", "overtime")},
            "late": {k: mean(later, k) for k in ("on_time", "minutes", "paid", "left", "overtime")}, "flat_level": level, "flat_hours": level * (CLOSES - OPENS),
            "planned": {k: mean(rows, k) for k in ("on_time", "minutes", "paid", "left", "overtime")}, "flat": flats}
        print(r, rounded(out["regions"][str(r)], 3), flush=True)
    a = out["rows"]["planned"]
    out["all"] = {n: {k: mean(v, k) for k in ("on_time", "minutes", "paid", "left", "overtime")} for n, v in out["rows"].items()}
    for name, other in (("difference", "flat"), ("difference_one", "one"), ("difference_late", "late")):
        b = out["rows"][other]
        out[name] = {k: {"mean": mean(a, k) - mean(b, k), "interval": interval(np.array([p[k] - q[k] for p, q in zip(a, b)]))}
                     for k in ("on_time", "minutes", "paid", "left")}
    out["wrong"] = wrong
    save_json(OUT, rounded(out))


if __name__ == "__main__":
    {"tune": tune, "one": one, "late": late, "final": final}[sys.argv[1]]()
