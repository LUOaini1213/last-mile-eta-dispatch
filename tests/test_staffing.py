import itertools

import numpy as np
import pytest

from lastmile import staffing
from lastmile.staffing import Shift


def feasible(count, types, need, use, wait, opens, closes):
    """Earliest deadline first: enough to decide whether the work fits."""
    duty = [60 * use * sum(c for c, t in zip(count, types) if t.works(k)) for k in range(opens, closes)]
    if min(duty) <= 0:
        return False
    left = [float(v) for v in need]
    for k, room in enumerate(duty):
        for h in range(max(0, k - wait), k + 1):
            done = min(left[h], room)
            left[h] -= done
            room -= done
        if k - wait >= 0 and left[k - wait] > 1e-6:
            return False
    return max(left) <= 1e-6


@pytest.mark.parametrize("seed", range(3))
def test_plan_matches_enumeration(seed):
    need = np.random.default_rng(seed).uniform(10, 170, 6)
    types = [Shift(8, 3), Shift(9, 3), Shift(11, 3), Shift(8, 6, 11), Shift(10, 4)]
    count, hours = staffing.plan(need, types, 0.8, wait=1, opens=8, closes=14)
    assert feasible(count, types, need, 0.8, 1, 8, 14)
    best = min(sum(c * t.paid for c, t in zip(q, types)) for q in itertools.product(range(5), repeat=5) if feasible(q, types, need, 0.8, 1, 8, 14))
    assert hours == best == sum(c * t.paid for c, t in zip(count, types))


def test_fewer_people_when_the_hours_are_equal():
    count, hours = staffing.plan(np.zeros(8), [Shift(8, 4), Shift(12, 4), Shift(8, 8)], 1.0, opens=8, closes=16)
    assert hours == 8 and count == [0, 0, 1]


def test_shift_types_and_duty():
    types = staffing.shift_types(8, 20)
    assert all(8 <= t.start and t.start + t.length <= 20 for t in types)
    long = Shift(8, 9, 12)
    assert long.paid == 8 and [long.works(h) for h in (7, 8, 12, 13, 16, 17)] == [False, True, False, True, True, False]
    assert long.minutes() == (480, 1020, 720)
    team, hours = staffing.flat(3)
    assert hours == 36 and staffing.on_duty(team) == [3] * 12
    assert staffing.on_duty(staffing.team_of([2, 0, 1], [Shift(8, 4), Shift(9, 4), long]))[:6] == [3, 3, 3, 3, 0, 1]
