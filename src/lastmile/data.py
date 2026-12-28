"""Read the delivery records and turn them into plain columns.

Times are minutes counted from the first day of the file. Coordinates are kilometres
from the middle of the region, east and north (cx, cy: where that middle lies in the city);
the published coordinates are shifted, so they are never placed on a real map.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DAY = 1440
FIRST = pd.Timestamp("2000-05-01")            # the records carry no year; 2000 only makes the arithmetic work
KM_PER_DEGREE = 111.195
LOST_KM = 100.0
SPLIT = {"train": (0, 108), "tune": (109, 145), "final": (146, 183)}       # days counted from 1 May, both ends included


def day_index(month: int, day: int) -> int:
    return (pd.Timestamp(2000, month, day) - FIRST).days


def split_of(day: np.ndarray) -> np.ndarray:
    out = np.full(len(day), "none", dtype=object)
    for name, (lo, hi) in SPLIT.items():
        out[(day >= lo) & (day <= hi)] = name
    return out


def load(path: Path | str) -> pd.DataFrame:
    """One row per parcel, sorted by courier and accept time."""
    con = duckdb.connect()
    con.execute("SET threads=2; SET memory_limit='900MB'")
    minutes = "epoch(strptime('2000-' || {0}, '%Y-%m-%d %H:%M:%S') - TIMESTAMP '2000-05-01') / 60"
    df = con.execute(f"""
        SELECT order_id, region_id AS region, courier_id AS courier, aoi_id AS aoi, aoi_type,
               {minutes.format('accept_time')} AS a, {minutes.format('delivery_time')} AS d,
               lng, lat, accept_gps_lng AS alng, accept_gps_lat AS alat
        FROM read_parquet(?) ORDER BY courier_id, accept_time, order_id""", [str(path)]).df()
    con.close()
    df["day"] = (df.a // DAY).astype(int)
    df["split"] = split_of(df.day.to_numpy())
    mid = df.groupby("region")[["lng", "lat"]].transform("median")
    east = KM_PER_DEGREE * np.cos(np.radians(mid["lat"]))
    df["x"], df["y"] = (df.lng - mid["lng"]) * east, (df.lat - mid["lat"]) * KM_PER_DEGREE
    df["ax"], df["ay"] = (df.alng - mid["lng"]) * east, (df.alat - mid["lat"]) * KM_PER_DEGREE
    df["cx"], df["cy"] = (mid["lng"] - df.lng.median()) * east, (mid["lat"] - df.lat.median()) * KM_PER_DEGREE
    lost = np.hypot(df.ax, df.ay) > LOST_KM                      # a few accept positions are (0, 0): no signal
    df.loc[lost, ["ax", "ay"]] = np.nan
    return df.drop(columns=["lng", "lat", "alng", "alat"])


def stations(df: pd.DataFrame) -> dict[int, tuple[float, float]]:
    """The most common accept position of each region, rounded to 50 m, from the training days only."""
    s = df[(df.split == "train") & df.ax.notna()]
    key = pd.DataFrame({"region": s.region, "gx": (s.ax / 0.05).round() * 0.05, "gy": (s.ay / 0.05).round() * 0.05})
    top = key.value_counts().reset_index().drop_duplicates("region")
    return {int(r.region): (float(r.gx), float(r.gy)) for r in top.itertuples()}
