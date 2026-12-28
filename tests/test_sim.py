import copy
import itertools
import math

import pytest

import helpers
from lastmile import policies, sim
from lastmile.check import check_day
from lastmile.sim import STATION, Weights, World

ALL = {**{n: (policies.rule(n), 0) for n in ("recorded", "fewest", "soonest", "cheapest")},
       "nearest": (policies.rule("nearest", 2), 0), "same_way": (policies.rule("same_way", 2), 0),
       "in order": (policies.rule("fewest", in_order=True), 0), "together": (policies.together(small=3), 10),
       "again": (policies.together(small=3, again=True), 10)}


def line(**kw):
    """Three parcels on a line, one courier, everything easy to follow."""
    base = dict(t=[0.0, 0.0, 100.0], x=[1.0, 2.0, 1.0], y=[0.0] * 3, station=(0.0, 0.0), couriers=1, promise=60.0, per_km=5.0,
                load=4.0, stop=[10.0, 10.0, 10.0], stop_guess=10.0, road_factor=1.5, recorded=[0, 0, 0])
    return World(**{**base, **kw})


def test_one_day_by_hand():
    w = line()
    r = sim.run(w, policies.rule("recorded"))
    # load 0-4, to the first 9, done 19, to the second 24, done 34; idle; back at 100: drive 10, load 4, drive 5, stop 10
    assert r["log"][0] == [(STATION, 0, 0, 4), (0, 4, 9, 19), (1, 19, 24, 34), (STATION, 100, 110, 114), (2, 114, 119, 129)]
    m = sim.measure(w, r)
    assert m["minutes"] == pytest.approx((19 + 34 + 29) / 3) and m["on_time"] == 1 and m["left"] == 0
    assert m["km"] == pytest.approx((1 + 1 + 2 + 1) * 1.5) and m["busy"] == 34 + 29 and m["busy_sd"] == 0
    assert sim.measure(line(promise=30.0), r)["on_time"] == pytest.approx(2 / 3)


def test_the_true_times_decide_not_the_guesses():
    r = sim.run(line(guess=0.5, stop=[20.0, 10.0, 10.0]), policies.rule("recorded"))
    assert r["log"][0][1] == (0, 4, 9, 29)
    slow = sim.run(line(pace=[1.2]), policies.rule("recorded"))
    assert slow["log"][0][0] == pytest.approx((STATION, 0, 0, 4.8)) and slow["log"][0][1][3] == pytest.approx(4.8 + 15 * 1.2)


def test_dispatcher_does_not_see_the_true_time():
    w = line(stop=[90.0, 10.0, 10.0], guess=0.8)
    c = sim.Courier(0, w)
    sim.give(c, [STATION, 0, 1], 0.0)
    sim.advance(w, c, 50.0)
    assert c.free == 99 and c.free_guess == pytest.approx(4 + 15 * 0.8)
    assert sim.starts_at(w, c, 10.0) == pytest.approx(16) and sim.starts_at(w, c, 50.0) == 50


def test_only_trips_that_have_begun_are_fixed():
    w = line()
    c = sim.Courier(0, w)
    sim.give(c, [STATION, 0, 1], 0.0)
    for now, fixed in ((0.0, []), (1.0, [STATION]), (4.0, [STATION]), (4.5, [STATION, 0]), (19.0, [STATION, 0]), (20.0, [STATION, 0, 1])):
        sim.advance(w, c, now)
        assert [s for s, *_ in c.log] == fixed and c.log == [r for r in c.log if r[1] < now]


def test_parcel_joins_while_the_courier_is_still_at_the_station():
    w = line(t=[0.0, 3.0, 5.0], load=6.0)
    r = sim.run(w, policies.rule("recorded"))
    stops = [s for s, *_ in r["log"][0]]
    assert stops.count(STATION) == 1 and stops[0] == STATION
    late = sim.run(line(t=[0.0, 3.0, 7.0], load=6.0), policies.rule("recorded"))
    assert [s for s, *_ in late["log"][0]].count(STATION) == 2


def test_options_keep_station_first():
    w = line()
    c = sim.Courier(0, w)
    c.aboard = {0}
    for plan in ([0], [0, STATION, 1], [STATION, 1]):
        for q in sim.options(c, plan, 2, 50.0):
            assert sorted(q) == sorted(set(plan) | {2, STATION})
            s = q.index(STATION)
            assert all(q.index(j) > s for j in q if j not in (STATION, 0))
    assert len(sim.options(c, [0, STATION, 1], 2, 50.0)) == 3


def test_cost_adds_waiting_lateness_work_and_overtime():
    w = line(promise=30.0, weights=Weights(late=2.0, work=1.0, overtime=3.0), shifts=[(0.0, 20.0, None)])
    c = sim.Courier(0, w)
    cost, done = sim.plan_cost(w, c, [STATION, 0, 1], 0.0)
    assert done == {0: 19, 1: 34}
    assert cost == pytest.approx((19 + 34) + 2 * 4 + 34 + 3 * 14)
    half = line(guess=0.5)
    assert sim.plan_cost(half, sim.Courier(0, half), [STATION, 0, 1], 0.0)[1] == {0: 9.5, 1: 17}      # load 2, drive 2.5, stop 5


def test_break_and_shift_start():
    w = line(shifts=[(30.0, 300.0, 40.0)], t=[0.0, 0.0, 200.0])
    r = sim.run(w, policies.rule("fewest"))
    assert r["log"][0][0][1] == 30                                      # nobody before the shift starts
    assert r["log"][0][1][1:] == (34, 39, 49) and r["log"][0][2][1] == 100       # the trip after 40 waits for the end of the break
    assert sim.plan_cost(w, sim.Courier(0, w), [STATION, 0, 1], 30.0)[1] == {0: 49, 1: 115}


def test_parcels_after_the_last_shift_are_left_and_late():
    w = line(shifts=[(0.0, 90.0, None)])
    r = sim.run(w, policies.rule("fewest"))
    m = sim.measure(w, r)
    assert r["left"] == [2] and m["left"] == 1 and m["on_time"] == pytest.approx(2 / 3)
    assert sim.measure(line(shifts=[(0.0, 20.0, None)], t=[0.0, 0.0, 10.0]), sim.run(line(shifts=[(0.0, 20.0, None)], t=[0.0, 0.0, 10.0]),
                       policies.rule("fewest")))["overtime"] > 0


@pytest.mark.parametrize("name", list(ALL))
@pytest.mark.parametrize("seed", [0, 1])
def test_every_rule_passes_the_checker(name, seed):
    policy, every = ALL[name]
    w = helpers.small_world(14, 3, seed, pace=[0.8, 1.0, 1.2] if seed else None, guess=0.8 if seed else 1.0)
    r = sim.run(w, policy, every)
    assert check_day(helpers.as_record(w, r, sim.measure(w, r))) == []
    if every:
        assert all(d >= t and d % 10 == 0 and d - t < 10 for d, t in zip(r["decided"], w.t))


def test_with_shifts_the_checker_agrees():
    w = helpers.small_world(14, 3, 2, shifts=[(480.0, 840.0, None), (540.0, 1080.0, 600.0), (600.0, 840.0, None)])
    r = sim.run(w, ALL["again"][0], 10)
    assert check_day(helpers.as_record(w, r, sim.measure(w, r))) == []


def test_checker_finds_planted_faults():
    w = helpers.small_world(14, 3, 1)
    r = sim.run(w, policies.rule("cheapest"))
    rec = helpers.as_record(w, r, sim.measure(w, r))
    assert check_day(rec) == []

    def broken(change):
        q = copy.deepcopy(rec)
        change(q)
        return " ".join(check_day(q))

    k = max(range(3), key=lambda k: len(rec["log"][k]))
    at = next(j for j, s in enumerate(rec["log"][k]) if s[0] != STATION)
    s, a, b, c = rec["log"][k][at]
    assert "twice" in broken(lambda q: q["log"][k].append((s, 5000.0, 5000.0 + math.dist((w.x[s], w.y[s]), (w.x[s], w.y[s])), 5000 + w.stop[s])))
    assert "missing" in broken(lambda q: q["log"][k].pop())
    assert "driving time" in broken(lambda q: q["log"][k].__setitem__(at, (s, a, b - 1, c - 1)))
    assert "wrong time at" in broken(lambda q: q["log"][k].__setitem__(at, (s, a, b, c + 1)))
    assert "before finishing" in broken(lambda q: q["log"][k].__setitem__(at, (s, a - 2, b - 2, c - 2)))
    assert "without being picked up" in broken(lambda q: q["t"].__setitem__(s, c + 1))
    assert "reported" in broken(lambda q: q["claimed"].__setitem__("on_time", q["claimed"]["on_time"] - 0.1))
    assert "before the shift" in broken(lambda q: q.__setitem__("shifts", [(9000.0, 9900.0, None)] * 3))
    assert "break" in broken(lambda q: q.__setitem__("shifts", [(0.0, 9900.0, a - 1)] * 3))


def test_in_order_really_is_in_order():
    w = helpers.small_world(10, 1, 3)
    r = sim.run(w, policies.rule("fewest", in_order=True))
    assert [s for s, *_ in r["log"][0] if s != STATION] == list(range(10))


def test_insertion_is_the_cheapest_place():
    w = helpers.small_world(6, 1, 4)
    c = sim.Courier(0, w)
    c.aboard = {0, 1, 2}
    plan = [2, 0, 1]
    v, got = sim.insert(w, c, plan, 5, 700.0)
    every = [list(q) for q in itertools.permutations([STATION, 0, 1, 2, 5]) if q.index(STATION) < q.index(5)
             and [s for s in q if s in plan] == plan and q.index(5) == q.index(STATION) + 1]
    assert v == pytest.approx(min(sim.plan_cost(w, c, q, 700.0)[0] for q in every)) and got in every


def test_slowest_tenth_by_hand():
    n = 11
    w = World(t=[0.0] * n, x=[0.0] * n, y=[0.0] * n, station=(0.0, 0.0), couriers=1, promise=1000.0, per_km=1.0, load=0.0, stop=[10.0] * n, stop_guess=10.0)
    log = [(s, 10.0 * s, 10.0 * s, 10.0 * s + 10) for s in range(n)]                     # done after 10, 20, ..., 110 minutes
    assert sim.measure(w, {"log": [log], "left": []})["p90"] == 100
