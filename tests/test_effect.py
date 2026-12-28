import numpy as np
import pandas as pd
import pytest

import helpers
from lastmile import effect, features


@pytest.fixture(scope="module")
def batches():
    df = helpers.parcels(days=150, couriers=8, seed=3)
    f = features.build(df).assign(day=df.day)
    return effect.waves(f, (df.d - df.a).to_numpy(float))


def test_waves_by_hand():
    f = pd.DataFrame({"courier": 1, "day": 0, "hour": 8, "weekday": 0, "aoi_type": 0, "minute": [480, 490, 515, 600], "since_first": [0, 10, 35, 120],
                      "on_hand": [2, 3, 4, 3], "dist": [1.0, 2, 3, 4], "ca_clock_left": 10.0})
    w = effect.waves(f, np.array([10.0, 20, 30, 50]))
    assert w.on_hand.tolist() == [4, 3] and w.y.tolist() == [20, 50] and w.dist.tolist() == [2, 4] and w.minute.tolist() == [480, 600]


def test_known_answer_is_found_only_when_everything_is_recorded(batches):
    got = {hidden: [] for hidden in (0.0, 1.0)}
    for hidden, rows in got.items():
        for seed in range(4):
            m = effect.made_up(batches, 5.0, hidden, np.random.default_rng(seed))
            rows.append((effect.naive(m), effect.regression(m)["minutes_per_parcel"],
                         effect.matching(m, np.random.default_rng(0), 5)["minutes_per_parcel"]))
    plain, regression, matching = np.mean(got[0.0], 0)
    assert plain > 7                                                  # skilled couriers carry less and are faster: looks like load
    assert regression == pytest.approx(5, abs=0.6) and matching == pytest.approx(5, abs=1.0)
    assert np.mean(got[1.0], 0)[1] > 6.5                               # a hidden bad day fools the method


def test_interval_contains_the_estimate(batches):
    m = effect.made_up(batches, 5.0, 0.0, np.random.default_rng(1))
    for r in (effect.regression(m), effect.matching(m, np.random.default_rng(0), 100)):
        assert r["interval"][0] < r["minutes_per_parcel"] < r["interval"][1] and r["interval"][1] - r["interval"][0] < 2


def test_interval_treats_a_courier_as_one_unit():
    # every courier has an own slope (0 or 10): with 40 days each, only the 12 couriers count, not the 480 waves
    rng = np.random.default_rng(0)
    rows = [(c, 8, d, d % 7, 0, float(rng.integers(480, 540)), 1.0, 0.0, 0.0, float(rng.integers(5, 25))) for c in range(12) for d in range(40)]
    t = pd.DataFrame(rows, columns=["courier", "hour", "day", "weekday", "aoi_type", "minute", "dist", "since_first", "ca_clock_left", "on_hand"])
    t["y"] = 10.0 * (t.courier % 2) * t.on_hand + rng.normal(0, 1, len(t))
    for r in (effect.regression(t), effect.matching(t, rng)):
        assert r["interval"][1] - r["interval"][0] > 4


def test_within_removes_group_means():
    v = effect.within(np.array([[1.0], [3.0], [10.0]]), np.array([0, 0, 1]))
    assert v[:, 0].tolist() == [-1, 1, 0] and isinstance(pd.DataFrame(v), pd.DataFrame)


def test_matching_compares_like_with_like():
    # full hands come late in the hour, and late in the hour is slow by itself: 2 minutes for every minute
    rng = np.random.default_rng(0)
    minute = rng.integers(480, 540, 400).astype(float)
    hand = np.round(5 + (minute - 480) / 10 + rng.normal(0, 2, 400))
    t = pd.DataFrame({"courier": 1, "hour": 8, "day": np.arange(400), "minute": minute, "dist": 1.0, "since_first": 0.0, "ca_clock_left": 0.0,
                      "on_hand": hand, "y": 5 * hand + 2 * minute})
    assert effect.matching(t, rng, 5)["minutes_per_parcel"] == pytest.approx(5, abs=1)


def test_matching_leaves_out_waves_without_a_similar_partner():
    # courier 1: same distance, 5 minutes per parcel. Courier 2: the full hands go 50 km away and take 1000 minutes more
    who, full = np.repeat([1, 2], 20), np.tile([0, 1], 20)
    far = (who == 2) & (full == 1)
    t = pd.DataFrame({"courier": who, "hour": 8, "day": np.arange(40), "minute": 480.0, "dist": np.where(far, 50.0, 1.0), "since_first": 0.0,
                      "ca_clock_left": 0.0, "on_hand": 5.0 + 10 * full})
    t["y"] = 5 * t.on_hand + 1000 * far
    got = effect.matching(t, np.random.default_rng(0), 5)
    assert got["minutes_per_parcel"] == pytest.approx(5) and got["pairs"] == 10
