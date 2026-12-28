import numpy as np
import pandas as pd
import pytest

import helpers
from lastmile import eta, features


@pytest.fixture(scope="module")
def made():
    df = helpers.parcels(days=40)
    f = features.build(df)
    y = 60 + 25 * f.on_hand.to_numpy() + 40 * (f.courier.to_numpy() == 1) + np.random.default_rng(0).normal(0, 10, len(f))
    cut = (df.day < 30).to_numpy()
    return f[cut].reset_index(drop=True), y[cut], f[~cut].reset_index(drop=True), y[~cut]


def test_scores_by_hand():
    y = np.array([100.0, 100, 100, 100])
    p = np.array([[90, 100, 110], [60, 70, 99], [101, 131, 140], [10, 40, 80.0]])
    s = eta.score(y, p)
    assert s["mae"] == pytest.approx((0 + 30 + 31 + 60) / 4)
    assert s["within30"] == 0.5 and s["cover"] == 0.25
    assert s["width"] == pytest.approx((20 + 39 + 39 + 70) / 4)
    assert eta.score(y, p, add=1)["cover"] == 0.75
    assert eta.score(y, p, add=1)["width"] == pytest.approx(s["width"] + 2)
    assert eta.pinball(np.array([10.0]), np.array([4.0]), 0.95) == pytest.approx(5.7)
    assert eta.pinball(np.array([4.0]), np.array([10.0]), 0.95) == pytest.approx(0.3)


def test_stretch_reaches_the_wanted_share():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 5000)
    add = eta.stretch(y, np.full(5000, -0.5), np.full(5000, 0.5))
    assert 0.5 + add == pytest.approx(1.645, abs=0.06)
    assert eta.stretch(y, np.full(5000, -9.0), np.full(5000, 9.0)) < -6      # too wide a band is narrowed


def test_median_table_falls_back():
    f = pd.DataFrame({"region": [1] * 40 + [2] * 3, "hour": [8] * 35 + [9] * 5 + [8] * 3})
    y = np.r_[np.arange(35.0), np.full(5, 500.0), np.full(3, 900.0)]
    m = eta.MedianTable([["region", "hour"], ["region"]]).fit(f, y)
    q = pd.DataFrame({"region": [1, 1, 2, 3], "hour": [8, 9, 8, 8]})
    assert m.predict(q)[:, 1].tolist() == [17, 19.5, 21, 21]                 # group, region, everything, everything


def test_habit_by_hand():
    f = pd.DataFrame({"region": 1, "hour": 8, "ca_clock_left": [100.0, 200.0, np.nan, -50.0]})
    m = eta.Habit(eta.MedianTable([["region", "hour"]], least=1)).fit(f, np.array([110.0, 190.0, 150.0, 15.0]))
    assert m.predict(f)[:, 1].tolist() == [100, 200, 130, 15]                # usual time, usual time, median, already passed
    assert m.spread[0] == pytest.approx(-7, abs=3.1) and m.spread[1] > 10
    near = eta.Habit(eta.MedianTable([["region", "hour"]], least=1), "near_left").fit(f.assign(near_left=[90.0, np.nan, 40.0, 20.0]), np.array([110.0, 190.0, 150.0, 15.0]))
    assert near.predict(f.assign(near_left=[90.0, np.nan, 40.0, 20.0]))[:, 1].tolist() == [90, 130, 40, 20]


def test_encoder_marks_gaps_and_unknown(made):
    f = made[0].copy()
    e = eta.Encoder().fit(f)
    z = e.numbers(f)
    assert abs(z[:, :len(features.NUMERIC)].mean()) < 0.02
    row = f.iloc[[0]].assign(since_last=np.nan, courier=999)
    j = features.NUMERIC.index("since_last")
    assert e.numbers(row)[0, j] == 0 and e.numbers(row)[0, len(features.NUMERIC) + int(e.gaps[:j].sum())] == 1
    assert e.codes_of(row, ["courier"])[0, 0] == 0
    wild = pd.concat([f] * 6, ignore_index=True)
    wild.loc[0, "dist"] = 11000.0                                             # one absurd distance must not flatten the others
    k = features.NUMERIC.index("dist")
    assert np.abs(eta.Encoder().fit(wild).numbers(f)[:, k] - z[:, k]).max() < 0.2


def test_every_model_learns_and_keeps_its_numbers_in_order(made):
    f, y, ft, yt = made
    flat = np.abs(yt - np.median(y)).mean()
    for m in (eta.Linear(1).fit(f, y), eta.Trees(15, 20, rounds=200).fit(f, y, ft, yt),
              eta.Network((32, 16), 4, 5e-3, 0.0, epochs=25, batch=64).fit(f, y, ft, yt)):
        p = m.predict(ft)
        assert (p[:, 0] <= p[:, 1]).all() and (p[:, 1] <= p[:, 2]).all() and (p >= 0).all()
        s = eta.score(yt, p)
        assert s["mae"] < 0.45 * flat, type(m).__name__
        assert 0.75 < s["cover"] <= 1.0, type(m).__name__


def test_linear_finds_the_known_slope(made):
    f, y, _, _ = made
    m = eta.Linear(1).fit(f, y)
    more = f.assign(on_hand=f.on_hand + 1)
    inside = f.on_hand < f.on_hand.mean() + 3 * f.on_hand.std()
    assert (m.predict(more) - m.predict(f))[inside, 1].mean() == pytest.approx(25, abs=2.5)


def test_linear_can_aim_at_the_median(made):
    f, y, _, _ = made
    skew = y + np.random.default_rng(1).exponential(60, len(y)) ** 1.3        # a long tail to the right
    mean, median = (eta.Linear(1, n).fit(f, skew).predict(f)[:, 1] for n in (0, 30))
    assert (skew < median).mean() == pytest.approx(0.5, abs=0.03) and (skew < mean).mean() > 0.58
    assert np.abs(skew - median).mean() < np.abs(skew - mean).mean() - 1


def test_network_is_repeatable_and_uses_the_courier(made):
    f, y, ft, yt = made
    fit = lambda a, b, seed: eta.Network((16, 8), 4, 5e-3, 0.0, epochs=12, batch=64, seed=seed).fit(a, y, b, yt).predict(b)
    one, two = fit(f, ft, 3), fit(f, ft, 3)
    assert np.array_equal(one, two)
    assert not np.array_equal(one, fit(f, ft, 4))
    drop = [c for c in features.NUMERIC if c not in ("on_hand",)]
    f2, ft2 = f.copy(), ft.copy()
    f2[drop], ft2[drop] = 0.0, 0.0                                            # only the name of the courier is left to tell them apart
    named = eta.Network((16, 8), 4, 5e-3, 0.0, epochs=25, batch=64).fit(f2, y, ft2, yt).predict(ft2)
    a, b = ft2.courier == 1, ft2.courier == 3                                 # same region, 40 minutes apart
    assert named[a, 1].mean() - named[b, 1].mean() == pytest.approx(40, abs=15)


def test_early_stop_keeps_the_best_round(made):
    f, y, ft, yt = made
    m = eta.Network((16, 8), 4, 5e-2, 0.0, epochs=30, patience=4, batch=64).fit(f, y, ft, yt)
    assert m.log[-1] > min(m.log) + 5e-4                                      # the last round is not the best one
    p = m.predict(ft) / 100
    now = sum(eta.pinball(yt / 100, p[:, j], q) for j, q in enumerate(eta.LEVELS))
    assert now == pytest.approx(min(m.log), abs=5e-5)
