"""How much longer is the way on the road than the straight line? Estimated from courier tracks.

    python scripts/estimate_detour.py          needs: python scripts/download_data.py --tracks
Writes results/detour.json. One point a minute, so short bends are cut and the factor is, if anything, low.

A stay: the courier remains within 60 m for at least 3 minutes. A trip: the points between two stays.
Factor of a trip = length of the track / straight line between the two stays.
"""
from __future__ import annotations

import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRACKS = ROOT / "data" / "raw" / "courier_detailed_trajectory.zip"
STAY_M, STAY_S, GAP_S, MAX_SPEED = 60.0, 180.0, 90.0, 20.0


def trips(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> list[tuple[float, float, float]]:
    """(straight line, track length, seconds) for every clean trip of one courier on one day."""
    n, stays, i = len(t), [], 0
    while i < n:
        j = i
        while j + 1 < n and math.hypot(x[j + 1] - x[i], y[j + 1] - y[i]) <= STAY_M:
            j += 1
        if t[j] - t[i] >= STAY_S:
            stays.append((i, j))
            i = j + 1
        else:
            i += 1
    out = []
    for (a, b), (c, d) in zip(stays, stays[1:]):
        xs = np.concatenate(([x[a:b + 1].mean()], x[b + 1:c], [x[c:d + 1].mean()]))
        ys = np.concatenate(([y[a:b + 1].mean()], y[b + 1:c], [y[c:d + 1].mean()]))
        step, dt = np.hypot(np.diff(xs), np.diff(ys)), np.diff(t[b:c + 1])
        if dt.max() > GAP_S or (step / dt).max() > MAX_SPEED:      # lost signal or a jump
            continue
        out.append((math.hypot(xs[-1] - xs[0], ys[-1] - ys[0]), float(step.sum()), float(t[c] - t[b])))
    return out


def main() -> int:
    found, days, rest = [], 0, None
    with zipfile.ZipFile(TRACKS) as z, z.open("courier_detailed_trajectory.csv") as f:
        for chunk in pd.read_csv(f, chunksize=400_000, usecols=["ds", "postman_id", "gps_time", "lat", "lng"]):
            chunk = pd.concat([rest, chunk]) if rest is not None else chunk
            last = (chunk.ds.iloc[-1], chunk.postman_id.iloc[-1])
            tail = (chunk.ds == last[0]) & (chunk.postman_id == last[1])
            rest, chunk = chunk[tail], chunk[~tail]
            chunk = chunk[(chunk.lat > 0) & (chunk.lng > 0)]
            tm = pd.to_datetime("2000-" + chunk.gps_time, format="%Y-%m-%d %H:%M:%S", errors="coerce")
            sec = (tm - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy()
            for idx in chunk.groupby(["ds", "postman_id"], sort=False).indices.values():
                o = idx[np.argsort(sec[idx], kind="stable")]
                t = sec[o]
                keep = np.concatenate(([True], np.diff(t) > 0)) & ~np.isnan(t)
                o = o[keep]
                if len(o) > 30:
                    found += trips(sec[o], chunk.lat.to_numpy()[o], chunk.lng.to_numpy()[o])
                    days += 1
            print(days, "courier days,", len(found), "trips", flush=True)
    a = np.array(found)
    rows = []
    for lo, hi in ((200, 500), (500, 1000), (1000, 2000), (2000, 5000)):
        s = a[(a[:, 0] >= lo) & (a[:, 0] < hi)]
        r = s[:, 1] / s[:, 0]
        rows.append({"from_m": lo, "to_m": hi, "trips": len(s), "median": round(float(np.median(r)), 3),
                     "p25": round(float(np.quantile(r, .25)), 3), "p75": round(float(np.quantile(r, .75)), 3),
                     "km_h": round(float(np.median(s[:, 1] / s[:, 2]) * 3.6), 1)})
    s = a[(a[:, 0] >= 500) & (a[:, 0] < 5000)]
    out = {"courier_days": days, "trips": len(a), "by_distance": rows,
           "factor": round(float(np.median(s[:, 1] / s[:, 0])), 2), "factor_trips": len(s),
           "note": "median over trips of 0.5 to 5 km straight line, all cities in the track file, one point a minute"}
    (ROOT / "results" / "detour.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
