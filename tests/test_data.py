"""Reading a raw file, on a small one made here."""
import duckdb
import numpy as np
import pytest

from lastmile import data


def test_load_by_hand(tmp_path):
    rows = [(1, 7, 3, 50, 1, "05-01 08:00:00", "05-01 09:30:00", 120.00, 36.0, 120.00, 36.0),
            (2, 7, 3, 50, 1, "05-02 10:15:00", "05-03 00:05:00", 120.02, 36.0, 0.0, 0.0),                # no signal at the scan
            (3, 7, 4, 51, 2, "08-18 08:00:00", "08-18 08:45:00", 120.01, 36.1, 120.01, 36.2),
            (4, 8, 4, 52, 2, "09-24 08:00:00", "09-24 08:45:00", 121.00, 37.0, 121.00, 37.0)]
    path = tmp_path / "small.parquet"
    con = duckdb.connect()
    con.execute("CREATE TABLE t (order_id INT, region_id INT, courier_id INT, aoi_id INT, aoi_type INT, accept_time VARCHAR, delivery_time VARCHAR, "
                "lng DOUBLE, lat DOUBLE, accept_gps_lng DOUBLE, accept_gps_lat DOUBLE)")
    con.executemany("INSERT INTO t VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows[::-1])
    con.execute(f"COPY t TO '{path.as_posix()}' (FORMAT parquet)")
    con.close()
    df = data.load(path)
    assert df.order_id.tolist() == [1, 2, 3, 4]                                # by courier, then by time
    assert df.a.tolist() == [480, 1440 + 615, 109 * 1440 + 480, 146 * 1440 + 480]
    assert (df.d - df.a).tolist() == [90, 830, 45, 45]
    assert df.split.tolist() == ["train", "train", "tune", "final"]
    east = 111.195 * np.cos(np.radians(36.0))                                  # the middle of region 7 is 120.01, 36.0
    assert df.x.tolist() == pytest.approx([-0.01 * east, 0.01 * east, 0, 0]) and df.y.tolist() == pytest.approx([0, 0, 11.1195, 0], abs=1e-6)
    assert np.isnan(df.ax[1]) and np.isnan(df.ay[1]) and df.ay[2] == pytest.approx(22.239)
    assert df.cy[3] - df.cy[0] == pytest.approx(111.195) and df.cx[3] > df.cx[0]
