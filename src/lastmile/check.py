"""Checks a finished day from its log alone. Imports nothing from the simulator on purpose."""
from __future__ import annotations

import math


def check_day(rec: dict, tol: float = 1e-6) -> list[str]:
    """rec: t, x, y, station, promise, per_km, load, stop, pace, shifts, log, claimed. Returns what is wrong."""
    bad, seen = [], {}
    n, station = len(rec["t"]), tuple(rec["station"])
    km, busy = [], []
    for k, log in enumerate(rec["log"]):
        pos, clock, road, work, loaded_at = station, -math.inf, 0.0, 0.0, -math.inf
        slow = rec["pace"][k] if rec.get("pace") else 1.0
        shift = rec["shifts"][k] if rec.get("shifts") else None
        for s, leave, arrive, finish in log:
            to = station if s == -1 else (rec["x"][s], rec["y"][s])
            d = math.hypot(to[0] - pos[0], to[1] - pos[1])
            inside = rec["load"] if s == -1 else rec["stop"][s]
            if leave < clock - tol:
                bad.append(f"courier {k}: leaves for {s} before finishing the stop before")
            if abs(arrive - leave - d * rec["per_km"] * slow) > tol:
                bad.append(f"courier {k}: wrong driving time to {s}")
            if abs(finish - arrive - inside * slow) > tol:
                bad.append(f"courier {k}: wrong time at {s}")
            if shift and leave < shift[0] - tol:
                bad.append(f"courier {k}: works before the shift")
            if shift and shift[2] is not None and shift[2] + tol < leave < shift[2] + 60 - tol:
                bad.append(f"courier {k}: starts a trip during the break")
            if s == -1:
                loaded_at = finish
            else:
                if s in seen:
                    bad.append(f"parcel {s}: delivered twice")
                seen[s] = finish
                if loaded_at < rec["t"][s] - tol:
                    bad.append(f"parcel {s}: delivered without being picked up after it was accepted")
            clock, pos, road, work = finish, to, road + d, work + finish - leave
        km.append(road * rec["road_factor"])
        busy.append(work)
    if len(seen) + rec["left"] != n:
        bad.append(f"{n - len(seen) - rec['left']} parcels are missing")
    took = [seen[i] - rec["t"][i] for i in seen]
    m = sum(busy) / len(busy)
    again = {"on_time": sum(v <= rec["promise"] + 1e-9 for v in took) / n, "minutes": sum(took) / max(len(took), 1),
             "km": sum(km) / len(km), "busy_sd": math.sqrt(sum((b - m) ** 2 for b in busy) / len(busy))}
    for key, v in again.items():
        if abs(v - rec["claimed"][key]) > 1e-6 * max(1, abs(v)):
            bad.append(f"{key} is {v}, reported {rec['claimed'][key]}")
    return bad
