import numpy as np
import pandas as pd
import pytest

import helpers
from lastmile import features
from lastmile.data import DAY, day_index, split_of, stations


def test_split_dates():
    assert day_index(5, 1) == 0 and day_index(8, 17) == 108 and day_index(9, 23) == 145 and day_index(10, 31) == 183
    assert split_of(np.array([0, 108, 109, 145, 146, 183, 184])).tolist() == ["train"] * 2 + ["tune"] * 2 + ["final"] * 2 + ["none"]


def test_station_uses_training_days_only():
    df = helpers.parcels(days=5)
    df.loc[0, "split"] = "final"
    far = pd.concat([df] + [df.iloc[[0]].assign(ax=9.0, ay=9.0)] * 500)
    assert stations(far)[0] == pytest.approx((0.1, -0.2))


def hand_made():
    # one courier, one day: three parcels at 8:00, one delivered at 8:30, a fourth accepted at 9:00
    a = np.array([480, 480, 480, 540.0]) + 3 * DAY
    d = np.array([510, 600, 700, 560.0]) + 3 * DAY
    return pd.DataFrame({"order_id": range(4), "region": 1, "courier": 7, "aoi": [5, 6, 5, 6], "aoi_type": 0, "a": a, "d": d,
                         "x": [1.0, 2, 3, 2.5], "y": 0.0, "ax": 0.0, "ay": 0.0, "cx": 0.0, "cy": 0.0, "day": 3, "split": "train"})


def test_state_by_hand():
    f = features.build(hand_made())
    assert f.on_hand.tolist() == [3, 3, 3, 3]              # at 9:00 one is gone and one is new
    assert f.same_minute.tolist() == [3, 3, 3, 1]
    assert f.done_today.tolist() == [0, 0, 0, 1]
    assert f.since_first.tolist() == [0, 0, 0, 60]
    assert np.isnan(f.since_last[0]) and f.since_last[3] == 30
    assert f.dist.tolist() == [1, 2, 3, 2.5]
    assert f.nearer.tolist() == [0, 1, 2, 1]
    assert f.gap_to_next.tolist() == [1, 1, 1, 0.5]
    assert f.same_area.tolist() == [1, 0, 1, 1]
    assert f.hour.tolist() == [8, 8, 8, 9]


def test_parcels_scanned_a_few_minutes_later_are_not_known_yet():
    df = hand_made()
    df.loc[1:2, "a"] += [5, 10]                                    # scans at 8:00, 8:05, 8:10
    f = features.build(df)
    assert f.on_hand.tolist()[:3] == [1, 2, 3] and f.same_area.tolist()[:3] == [0, 0, 1]


def test_history_by_hand():
    one = hand_made()
    df = pd.concat([one.assign(day=k, a=one.a % DAY + k * DAY, d=one.d % DAY + k * DAY + (k == 2) * 10) for k in (1, 2, 3, 31)]).reset_index(drop=True)
    f = features.build(df).assign(day=df.day)
    took = np.array([30, 120, 220, 20])
    first, third, last = (f[f.day == k] for k in (1, 3, 31))
    assert first.c_dur.isna().all() and (first.c_count == 0).all()
    assert third.c_dur.iloc[0] == pytest.approx((took.mean() + took.mean() + 10) / 2)
    assert third.c_count.iloc[0] == pytest.approx(8 / 28)
    assert last.c_dur.iloc[0] == pytest.approx(took.mean())       # 28 days back from day 31 is day 3: days 1 and 2 are too old
    assert third.ca_dur.iloc[1] == pytest.approx((120 + 20) / 2 + 5)
    assert third.ca_clock_left.iloc[1] == pytest.approx((600 + 560) / 2 + 5 - 480)


def test_overnight_parcels_are_not_used_as_history():
    df = helpers.parcels(days=6, couriers=1)
    late = df.copy()
    k = late.index[late.day == 2][0]
    late.loc[k, "d"] = 5 * DAY + 700                               # still on the way on days 3 and 4
    f = features.build(late)
    ok = df[(df.day < 4) & (df.d // DAY == df.day) & (df.index != k)]
    assert f.c_dur[late.day == 4].iloc[0] == pytest.approx((ok.d - ok.a).mean())


@pytest.mark.parametrize("day, minute", [(33, 500), (35, 640), (38, 900)])
def test_nothing_looks_ahead(day, minute):
    df, now = helpers.parcels(), day * DAY + minute
    changed = df.copy()
    later = changed.d > now
    changed.loc[later, "d"] = now + np.random.default_rng(1).integers(1, 3000, later.sum())
    extra = changed[changed.a > now].index                         # parcels accepted later may also vanish
    changed = changed.drop(extra[::2])
    keep = changed.index[changed.a <= now]
    a, b = features.build(df).loc[keep], features.build(changed).loc[keep]
    assert len(keep) > 300
    pd.testing.assert_frame_equal(a, b)


def past(rows, today=20):
    """One courier: past parcels as (day, x, scan minute, delivery minute), then one new parcel at x = 0, scanned at 8:00."""
    rows = [*rows, (today, 0.0, 480.0, 900.0)]
    day, x, scan, done = (np.array(v, float) for v in zip(*rows))
    return pd.DataFrame({"order_id": range(len(rows)), "region": 1, "courier": 7, "aoi": 5, "aoi_type": 0, "a": day * DAY + scan, "d": day * DAY + done,
                         "x": x, "y": 0.0, "ax": 0.0, "ay": 0.0, "cx": 0.0, "cy": 0.0, "day": day.astype(int), "split": "train"})


def test_similar_past_parcels_by_hand():
    here, there = (19, 0.0, 480, 600), (19, 0.15, 480, 700)                # weights 1 and exp(-1) = 0.37, both one day old
    ask = lambda rows, **kw: tuple(v[-1] for v in features.nearby(past(rows, **kw), 0.15, 28, 30))
    assert ask([here, there, there])[0] == 600                             # 1 against 0.74
    assert ask([here, there, there, there])[0] == 700                      # 1 against 1.10
    assert ask([here, there])[1] == pytest.approx(np.log(1 + np.exp(-1)) - 1 / 28)
    assert ask([(19, 0.0, 510, 600), (19, 0.0, 480, 700)])[0] == 700       # scanned half an hour later counts less
    assert ask([(6, 0.0, 480, 600), (19, 0.0, 480, 700)])[0] == 700        # two weeks ago counts less
    assert np.isnan(ask([])[0]) and np.isnan(ask([(1, 0.0, 480, 600)], today=30)[0])          # 29 days ago is too old


def test_similar_past_parcels_leave_out_today_and_overnight():
    df = past([(19, 0.0, 480, 600), (19, 0.0, 480, 700 + DAY), (20, 0.0, 470, 475)])
    assert features.nearby(df, 0.15, 28, 30)[0][-1] == 600
    assert features.build(df).near_left.iloc[-1] == 600 - 480


def test_distances_between_two_regions():
    df = hand_made()                                                       # the last parcel belongs to a region 10 km further east
    df.loc[3, ["region", "x", "ax", "cx"]] = [2, -7.5, -10.0, 10.0]
    f = features.build(df)
    assert f.gap_to_next[3] == pytest.approx(0.5) and f.dist[3] == pytest.approx(2.5) and f.nearer[3] == 1
