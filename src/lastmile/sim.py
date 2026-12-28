"""One region, one day, replayed minute by minute: parcels appear, a rule hands them out, couriers drive.

The dispatcher plans with estimated times. What then happens uses the true ones.
Every parcel waits at the station; a courier has to call there after getting a new parcel, before delivering it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

STATION = -1


@dataclass(frozen=True)
class Weights:
    """Cost of a plan in minutes: waiting of all parcels + late * minutes after the promise + work of the courier."""
    late: float = 2.0
    work: float = 1.0
    overtime: float = 3.0


@dataclass
class World:
    t: list[float]                                  # accept time of each parcel, rising
    x: list[float]                                  # address, km
    y: list[float]
    station: tuple[float, float]
    couriers: int
    promise: float                                  # minutes from accept to the latest good delivery
    per_km: float                                   # minutes per straight kilometre
    load: float                                     # minutes for one visit to the station
    stop: list[float]                               # true minutes at each address
    stop_guess: float                               # what the dispatcher expects at every address
    road_factor: float = 1.0                        # road kilometres per straight kilometre, for reporting distances
    guess: float = 1.0                              # the dispatcher's times = true average times * guess
    pace: list[float] | None = None                 # true speed of each courier, 1.2 = needs 20% longer; unknown to the dispatcher
    recorded: list[int] | None = None               # who really delivered it
    shifts: list[tuple] | None = None               # (start, end, break start or None); the break lasts an hour
    weights: Weights = field(default_factory=Weights)

    def place(self, stop: int) -> tuple[float, float]:
        return self.station if stop == STATION else (self.x[stop], self.y[stop])


class Courier:
    def __init__(self, k: int, w: World):
        self.k = k
        self.pos = w.station
        self.free = self.free_guess = w.shifts[k][0] if w.shifts else 0.0
        self.plan: list[int] = []                   # stops still ahead; at most one of them is the station
        self.aboard: set[int] = set()               # parcels already picked up
        self.loading_until = -1.0                   # at the station right now, until this time
        self.log: list[tuple] = []                  # (stop, leave, arrive, finish)

    def on_hand(self) -> int:
        return sum(s != STATION for s in self.plan)


def pause(w: World, k: int, when: float) -> float:
    """Work that would start inside the break starts after it."""
    if w.shifts and w.shifts[k][2] is not None and w.shifts[k][2] <= when < w.shifts[k][2] + 60:
        return w.shifts[k][2] + 60
    return when


def advance(w: World, c: Courier, now: float) -> None:
    """Drive on until the first moment not before now at which the courier could still change plans."""
    slow = w.pace[c.k] if w.pace else 1.0
    while c.plan:
        leave = pause(w, c.k, c.free)
        if leave >= now:
            break
        s = c.plan.pop(0)
        to = w.place(s)
        drive = math.dist(c.pos, to) * w.per_km
        inside = w.load if s == STATION else w.stop[s]
        arrive = leave + drive * slow
        finish = arrive + inside * slow
        guess_inside = w.load if s == STATION else w.stop_guess
        c.free_guess = leave + (drive + guess_inside) * w.guess
        c.free, c.pos = finish, to
        c.log.append((s, leave, arrive, finish))
        if s == STATION:
            c.loading_until = finish
            c.aboard.update(j for j in c.plan if j != STATION)
        else:
            c.aboard.discard(s)


def starts_at(w: World, c: Courier, now: float) -> float:
    """When the dispatcher believes the courier will be free."""
    return max(now, c.free_guess) if c.free > now else now


def plan_cost(w: World, c: Courier, plan: list[int], now: float) -> tuple[float, dict[int, float]]:
    """Cost of driving this plan as the dispatcher sees it, and the expected delivery time of each parcel."""
    if not plan:
        return 0.0, {}
    clock = begin = starts_at(w, c, now)
    (px, py), cost, done, wt = c.pos, 0.0, {}, w.weights
    per_km, stop, load = w.per_km * w.guess, w.stop_guess * w.guess, w.load * w.guess
    breaks = w.shifts is not None and w.shifts[c.k][2] is not None
    for s in plan:
        if breaks:
            clock = pause(w, c.k, clock)
        if s == STATION:
            qx, qy = w.station
            clock += math.sqrt((qx - px) ** 2 + (qy - py) ** 2) * per_km + load
        else:
            qx, qy = w.x[s], w.y[s]
            clock += math.sqrt((qx - px) ** 2 + (qy - py) ** 2) * per_km + stop
            done[s] = clock
            took = clock - w.t[s]
            cost += took + (wt.late * (took - w.promise) if took > w.promise else 0.0)
        px, py = qx, qy
    cost += wt.work * (clock - begin)
    if w.shifts:
        end = w.shifts[c.k][1]
        cost += wt.overtime * max(0.0, clock - max(end, begin))
    return cost, done


def options(c: Courier, plan: list[int], i: int, now: float) -> list[list[int]]:
    """Every plan that results from adding parcel i, respecting 'station first'."""
    n = len(plan)
    if c.loading_until > now and STATION not in plan:           # still at the station: the parcel can be handed over
        return [plan[:p] + [i] + plan[p:] for p in range(n + 1)]
    if STATION not in plan:
        return [plan[:p] + [STATION, i] + plan[p:] for p in range(n + 1)]
    s = plan.index(STATION)
    out = [plan[:p] + [i] + plan[p:] for p in range(s + 1, n + 1)]
    rest = plan[:s] + plan[s + 1:]
    return out + [rest[:p] + [STATION, i] + rest[p:] for p in range(s)]       # or call at the station earlier


def insert(w: World, c: Courier, plan: list[int], i: int, now: float) -> tuple[float, list[int]]:
    """Cheapest way to add parcel i to a plan: (cost of the new plan, the new plan)."""
    best = (math.inf, plan)
    for q in options(c, plan, i, now):
        v = plan_cost(w, c, q, now)[0]
        if v < best[0] - 1e-9:
            best = (v, q)
    return best


def append(w: World, c: Courier, plan: list[int], i: int, now: float) -> tuple[float, list[int]]:
    """First come, first served: the new parcel goes to the end."""
    q = plan + ([i] if STATION in plan or c.loading_until > now else [STATION, i])
    return plan_cost(w, c, q, now)[0], q


def give(c: Courier, plan: list[int], now: float) -> None:
    """Hand a new plan to a courier."""
    if not c.plan and plan and c.free < now:                    # was idle: starts from now
        c.free = c.free_guess = now
    c.plan = list(plan)
    if c.loading_until > now and STATION not in c.plan:
        c.aboard.update(c.plan)


def take_back(c: Courier) -> list[int]:
    """Remove the parcels that were handed out but not picked up yet; returns them."""
    back = [s for s in c.plan if s != STATION and s not in c.aboard]
    if back:
        c.plan = [s for s in c.plan if s in c.aboard]
    return back


def on_duty(w: World, c: Courier, now: float) -> bool:
    return not w.shifts or w.shifts[c.k][0] <= now < w.shifts[c.k][1]


def run(w: World, policy, every: float = 0.0) -> dict:
    """Play the day. every = 0: decide at each accept time; otherwise decide every so many minutes."""
    team = [Courier(k, w) for k in range(w.couriers)]
    n, waiting, i, now = len(w.t), [], 0, 0.0
    moments = sorted({float(t) if not every else math.ceil(t / every) * every for t in w.t})
    decided = [math.nan] * n
    while moments:
        now = moments.pop(0)
        while i < n and w.t[i] <= now:
            waiting.append(i)
            i += 1
        for c in team:
            advance(w, c, now)
        crew = [c for c in team if on_duty(w, c, now)]
        if waiting and crew:
            for j in waiting:
                decided[j] = now
            policy(w, crew, waiting, now)
            waiting = []
        elif waiting:                                            # nobody on duty yet: try again when the next shift starts
            later = [s[0] for s in w.shifts if s[0] > now]
            if later and (not moments or moments[0] > min(later)):
                moments.insert(0, float(min(later)))
    for c in team:
        advance(w, c, math.inf)
    return {"log": [c.log for c in team], "left": waiting, "decided": decided}


def measure(w: World, result: dict) -> dict:
    """The numbers reported for one day. Parcels never handed out count as late and have no delivery time."""
    done = {s: f for log in result["log"] for s, _, _, f in log if s != STATION}
    took = [done[i] - w.t[i] for i in done]
    km, busy, over = [], [], 0.0
    for k, log in enumerate(result["log"]):
        pos, d = w.station, 0.0
        for s, *_ in log:
            d += math.dist(pos, w.place(s))
            pos = w.place(s)
        km.append(d * w.road_factor)
        busy.append(sum(f - a for _, a, _, f in log))
        if w.shifts and log:
            over += max(0.0, log[-1][3] - w.shifts[k][1])
    m = sum(busy) / len(busy)
    return {"parcels": len(w.t), "on_time": sum(v <= w.promise + 1e-9 for v in took) / len(w.t),
            "minutes": sum(took) / max(len(took), 1), "p90": sorted(took)[int(0.9 * (len(took) - 1))] if took else math.nan,
            "km": sum(km) / len(km), "busy_sd": math.sqrt(sum((b - m) ** 2 for b in busy) / len(busy)), "busy": m,
            "left": len(result["left"]), "overtime": over}
