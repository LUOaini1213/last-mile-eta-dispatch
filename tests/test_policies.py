import itertools
import math

import pytest

import helpers
from lastmile import policies, sim
from lastmile.sim import STATION


def crew_at(w, now, plans=None):
    team = [sim.Courier(k, w) for k in range(w.couriers)]
    for c, p in zip(team, plans or []):
        c.aboard = {s for s in p if s != STATION}
        sim.give(c, p, now)
    return team


def test_simple_rules_pick_what_they_say():
    w = helpers.small_world(8, 3, 0, x=[5, -5, 0, 5.2, 0, 0, 0, 0], y=[0, 0, 5, 0, 0, 0, 0, 0], recorded=[2] * 8)
    a, b, c = crew = crew_at(w, 700.0, [[0], [1], []])
    a.pos, b.pos, c.pos = (3.0, 0.0), (-1.0, 0.0), (0.0, 9.0)
    assert policies.recorded(w, crew, 3, 700.0) is c
    assert policies.nearest(w, crew, 3, 700.0) is b                      # one kilometre from the station
    assert policies.fewest(w, crew, 3, 700.0) is c
    assert policies.same_way(w, crew, 3, 700.0) is a                     # already goes to (5, 0)
    b.plan, b.aboard = [1, 4, 5, 6], {1, 4, 5, 6}
    assert policies.nearest(w, crew, 3, 700.0) is b and policies.nearest(w, crew, 3, 700.0, room=1) is a


def test_soonest_and_cheapest_by_trying_everybody():
    for seed in range(4):
        w = helpers.small_world(9, 3, seed)
        crew = crew_at(w, 700.0, [[0, 1, 2], [3, 4], [5]])
        done = {c.k: sim.plan_cost(w, c, sim.insert(w, c, c.plan, 8, 700.0)[1], 700.0)[1][8] for c in crew}
        assert policies.soonest(w, crew, 8, 700.0).k == min(done, key=done.get)
        extra = {c.k: sim.insert(w, c, c.plan, 8, 700.0)[0] - sim.plan_cost(w, c, c.plan, 700.0)[0] for c in crew}
        assert policies.cheapest(w, crew, 8, 700.0).k == min(extra, key=extra.get)


@pytest.mark.parametrize("seed", range(4))
def test_group_choice_matches_enumeration(seed):
    w = helpers.small_world(9, 3, seed)
    crew = crew_at(w, 700.0, [[0, 1], [2], [3]])
    todo = [5, 6, 7, 8]
    plans, best, quick = policies.exact(w, crew, todo, 700.0)
    base = {c.k: sim.plan_cost(w, c, c.plan, 700.0)[0] for c in crew}
    q = policies.regret(w, crew, todo, 700.0)
    every = math.inf
    for who in itertools.product(range(3), repeat=4):
        total = 0.0
        for c in crew:
            g = tuple(i for i, k in zip(todo, who) if k == c.k)
            if g:
                v = policies.groups_cost(w, c, g, 700.0)[0]
                if g == tuple(i for i in todo if i in q[c.k]):
                    v = min(v, sim.plan_cost(w, c, q[c.k], 700.0)[0])
                total += v - base[c.k]
        every = min(every, total)
    assert best == pytest.approx(every, abs=1e-6)
    assert quick >= best - 1e-6
    assert quick == pytest.approx(sum(sim.plan_cost(w, c, q[c.k], 700.0)[0] - base[c.k] for c in crew))
    assert sorted(s for p in plans.values() for s in p if s != STATION) == [0, 1, 2, 3, 5, 6, 7, 8]


def test_heuristic_never_loses_a_parcel_and_polish_helps():
    worse = 0
    for seed in range(6):
        w = helpers.small_world(16, 3, seed)
        crew = crew_at(w, 700.0, [[0, 1], [2], []])
        todo = list(range(4, 16))
        cost = {}
        for polish in (0, 3):
            plans = policies.regret(w, crew, todo, 700.0, polish)
            assert sorted(s for p in plans.values() for s in p if s != STATION) == [0, 1, 2] + todo
            assert all(p.count(STATION) <= 1 for p in plans.values())
            cost[polish] = sum(sim.plan_cost(w, c, plans[c.k], 700.0)[0] for c in crew)
        assert cost[3] <= cost[0] + 1e-6
        worse += cost[3] < cost[0] - 1e-6
    assert worse >= 2


@pytest.mark.parametrize("seed", range(3))
def test_the_parcel_with_most_to_lose_goes_first(seed, monkeypatch):
    w = helpers.small_world(10, 3, seed)
    crew, todo = crew_at(w, 700.0, [[0, 1], [2], [3]]), [5, 6, 7, 8]
    extra = {i: sorted(sim.insert(w, c, c.plan, i, 700.0)[0] - sim.plan_cost(w, c, c.plan, 700.0)[0] for c in crew) for i in todo}
    calls = []
    monkeypatch.setattr(policies, "insert", lambda w, c, plan, i, now: (calls.append(i), sim.insert(w, c, plan, i, now))[1])
    policies.regret(w, crew, todo, 700.0, polish=0)
    second_round = calls[len(crew) * len(todo):][:len(todo) - 1]           # who is still waiting after the first choice
    first, = set(todo) - set(second_round)
    loss = {i: v[1] - v[0] for i, v in extra.items()}
    assert loss[first] == pytest.approx(max(loss.values())) and min(loss.values()) < max(loss.values()) - 1


def test_take_back_only_what_is_still_at_the_station():
    w = helpers.small_world(6, 1, 0)
    c, = crew_at(w, 700.0, [[0, 1]])
    sim.give(c, [0, STATION, 2, 1, 3], 700.0)
    assert sim.take_back(c) == [2, 3] and c.plan == [0, 1]
    assert policies.without([0, STATION, 2], 2, {0}) == [0]
    assert policies.without([0, STATION, 2, 3], 2, {0}) == [0, STATION, 3]


def test_reassigning_uses_new_information():
    # parcel 0 waits at the station for a courier who is far away when a second one becomes free nearby
    seen = []
    w = helpers.small_world(12, 3, 5)
    r = sim.run(w, policies.together(small=4, again=True, seen=seen), 10)
    assert seen and all(q >= b - 1e-6 for _, b, q in seen)
    assert not math.isnan(sum(r["decided"]))
    twice = [d for d in range(12) if r["decided"][d] >= w.t[d]]
    assert len(twice) == 12
