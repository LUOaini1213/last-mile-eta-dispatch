"""Who gets the parcel. Every rule uses the same way of ordering the stops unless it says otherwise.

A policy is called with the couriers on duty, the parcels to hand out and the time; it changes the couriers' plans.
"""
from __future__ import annotations

import itertools
import math

from . import sim
from .sim import STATION, World, give, insert, plan_cost, take_back


def one_by_one(choose, order=insert):
    """Hand out parcels at once, in the order they came in. choose(w, crew, i, now) returns a courier."""
    def policy(w: World, crew, parcels, now):
        for i in parcels:
            c = choose(w, crew, i, now)
            give(c, order(w, c, c.plan, i, now)[1], now)
    return policy


# ---------------------------------------------------------------- the simple rules

def recorded(w, crew, i, now):
    return next(c for c in crew if c.k == w.recorded[i])


def not_full(crew, room: float):
    """Couriers with at most `room` parcels more than the average hand. Without this limit the two rules that
    only look at places would pile everything on a few people."""
    mean = sum(c.on_hand() for c in crew) / len(crew)
    return [c for c in crew if c.on_hand() <= mean + room]


def nearest(w, crew, i, now, room=math.inf):
    return min(not_full(crew, room), key=lambda c: (round(math.dist(c.pos, w.station), 3), c.on_hand(), c.k))


def fewest(w, crew, i, now):
    return min(crew, key=lambda c: (c.on_hand(), math.dist(c.pos, w.station), c.k))


def soonest(w, crew, i, now):
    return min(crew, key=lambda c: (plan_cost(w, c, insert(w, c, c.plan, i, now)[1], now)[1][i], c.on_hand(), c.k))


def same_way(w, crew, i, now, room=math.inf):
    here = (w.x[i], w.y[i])
    def gap(c):
        spots = [w.place(s) for s in c.plan if s != STATION]
        if c.pos != w.station:
            spots.append(c.pos)
        return min((math.dist(here, p) for p in spots), default=math.dist(here, w.station))
    return min(not_full(crew, room), key=lambda c: (gap(c), c.on_hand(), c.k))


def cheapest(w, crew, i, now):
    return min(crew, key=lambda c: (insert(w, c, c.plan, i, now)[0] - plan_cost(w, c, c.plan, now)[0], c.on_hand(), c.k))


# ---------------------------------------------------------------- deciding several parcels together

def regret(w: World, crew, parcels, now, polish: int = 2) -> dict[int, list[int]]:
    """New plans by courier. Each time place the parcel that would lose most by not getting its best courier.
    Afterwards move single parcels to better places, a few rounds."""
    plans = {c.k: list(c.plan) for c in crew}
    cost = {c.k: plan_cost(w, c, plans[c.k], now)[0] for c in crew}
    by = {c.k: c for c in crew}
    left = list(parcels)
    table = {i: {c.k: insert(w, c, plans[c.k], i, now) for c in crew} for i in left}
    while left:
        def loss(i):
            v = sorted(table[i][k][0] - cost[k] for k in plans)
            return (v[1] - v[0] if len(v) > 1 else 0.0, -v[0], -i)
        i = max(left, key=loss)
        k = min(plans, key=lambda k: (table[i][k][0] - cost[k], k))
        cost[k], plans[k] = table[i][k]
        left.remove(i)
        for j in left:
            table[j][k] = insert(w, by[k], plans[k], j, now)
    for _ in range(polish):
        moved = False
        for i in parcels:
            k = next(k for k in plans if i in plans[k])
            rest = without(plans[k], i, by[k].aboard)
            c0 = plan_cost(w, by[k], rest, now)[0]
            gain = cost[k] - c0
            best = min(((insert(w, by[q], rest if q == k else plans[q], i, now), q) for q in plans),
                       key=lambda r: r[0][0] - (c0 if r[1] == k else cost[r[1]]))
            (v, plan), q = best
            if v - (c0 if q == k else cost[q]) < gain - 1e-6:
                plans[k], cost[k] = rest, c0
                plans[q], cost[q] = plan, v
                moved = True
        if not moved:
            break
    return plans


def without(plan: list[int], i: int, aboard: set[int]) -> list[int]:
    """The plan minus one parcel; the call at the station goes too if nothing is waiting there any more."""
    rest = [s for s in plan if s != i]
    if STATION in rest and all(s == STATION or s in aboard for s in rest):
        rest.remove(STATION)
    return rest


def groups_cost(w: World, c, group, now) -> tuple[float, list[int]]:
    """Add a group of parcels to one courier, the cheapest next parcel first."""
    plan, left, v = list(c.plan), list(group), 0.0
    while left:
        (v, plan), i = min(((insert(w, c, plan, i, now), i) for i in left), key=lambda r: (r[0][0], r[1]))
        left.remove(i)
    return v, plan


def choose_groups(columns: list[tuple[int, tuple[int, ...], float]]) -> list[int]:
    """Integer programme: pick columns (courier, group, extra cost) so that every parcel is in exactly one
    picked group and every courier gets at most one group, at least total cost. Returns picked positions."""
    import highspy
    import numpy as np
    parcels = sorted({i for _, g, _ in columns for i in g})
    couriers = sorted({k for k, _, _ in columns})
    row_p = {i: r for r, i in enumerate(parcels)}
    row_c = {k: len(parcels) + r for r, k in enumerate(couriers)}
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 1e-6)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = len(columns), len(parcels) + len(couriers)
    lp.col_cost_ = np.array([v for _, _, v in columns], float)
    lp.col_lower_, lp.col_upper_ = np.zeros(len(columns)), np.ones(len(columns))
    lp.row_lower_ = np.r_[np.ones(len(parcels)), np.zeros(len(couriers))]
    lp.row_upper_ = np.ones(lp.num_row_)
    start, index = [0], []
    for k, g, _ in columns:
        index += [row_p[i] for i in g] + [row_c[k]]
        start.append(len(index))
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_ = np.array(start), np.array(index)
    lp.a_matrix_.value_ = np.ones(len(index))
    lp.integrality_ = [highspy.HighsVarType.kInteger] * len(columns)
    h.passModel(lp)
    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"no optimal assignment: {h.getModelStatus()}")
    return [j for j, v in enumerate(h.getSolution().col_value) if v > 0.5]


def exact(w: World, crew, parcels, now) -> tuple[dict[int, list[int]], float, float]:
    """All groups for all couriers, best combination by integer programming.
    Also returns the extra cost of that combination and of the heuristic."""
    base = {c.k: plan_cost(w, c, c.plan, now)[0] for c in crew}
    quick = regret(w, crew, parcels, now)
    columns, plans = [], []
    for c in crew:
        for size in range(1, len(parcels) + 1):
            for g in itertools.combinations(parcels, size):
                v, plan = groups_cost(w, c, g, now)
                columns.append((c.k, g, v - base[c.k]))
                plans.append(plan)
        added = tuple(i for i in parcels if i in quick[c.k])
        if added:                                                 # the heuristic's own plan is one more candidate
            columns.append((c.k, added, plan_cost(w, c, quick[c.k], now)[0] - base[c.k]))
            plans.append(quick[c.k])
    picked = choose_groups(columns)
    out = {c.k: list(c.plan) for c in crew}
    for j in picked:
        out[columns[j][0]] = plans[j]
    quick_cost = sum(plan_cost(w, c, quick[c.k], now)[0] - base[c.k] for c in crew)
    return out, sum(columns[j][2] for j in picked), quick_cost


def together(small: int = 5, again: bool = False, seen: list | None = None):
    """Decide all waiting parcels at once: integer programme up to `small` parcels, the heuristic above that.
    again=True also takes back parcels that nobody has picked up yet. seen collects (parcels, exact, heuristic)."""
    def policy(w: World, crew, parcels, now):
        todo = list(parcels)
        if again:
            for c in crew:
                todo += take_back(c)
            todo.sort()
        if len(todo) <= small:
            plans, best, quick = exact(w, crew, todo, now)
            if seen is not None:
                seen.append((len(todo), best, quick))
        else:
            plans = regret(w, crew, todo, now)
        for c in crew:
            if plans[c.k] != c.plan:
                give(c, plans[c.k], now)
    return policy


def rule(name: str, room: float = math.inf, in_order: bool = False):
    """A rule by name; in_order=True puts every new parcel at the end of the route instead of the best place."""
    choose = {"recorded": recorded, "fewest": fewest, "soonest": soonest, "cheapest": cheapest,
              "nearest": lambda *a: nearest(*a, room=room), "same_way": lambda *a: same_way(*a, room=room)}[name]
    return one_by_one(choose, sim.append if in_order else insert)
