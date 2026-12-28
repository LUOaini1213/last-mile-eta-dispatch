"""How many couriers per shift: an integer programme.

x[j]     whole number of couriers on shift type j
z[h, k]  minutes of work for parcels accepted in hour h that are done in hour k, k = h .. h + wait
least total hours, so that
  all work of hour h is done within the allowed hours:        sum_k z[h, k] = minutes needed for hour h
  nobody works more than planned in hour k:                   sum_h z[h, k] <= 60 * use * couriers on duty in k
  somebody is there in every open hour
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Shift:
    start: int                                  # hour
    length: int                                 # hours from start to end, break included
    pause: int | None = None                    # hour of the one-hour break

    @property
    def paid(self) -> int:
        return self.length - (self.pause is not None)

    def works(self, hour: int) -> bool:
        return self.start <= hour < self.start + self.length and hour != self.pause

    def minutes(self) -> tuple[float, float, float | None]:
        return self.start * 60.0, (self.start + self.length) * 60.0, None if self.pause is None else self.pause * 60.0


def shift_types(opens: int = 8, closes: int = 20) -> list[Shift]:
    """4 or 6 hours without a break, 9 hours with one after the fourth hour."""
    out = [Shift(s, n) for n in (4, 6) for s in range(opens, closes - n + 1)]
    return out + [Shift(s, 9, s + 4) for s in range(opens, closes - 9 + 1)]


def plan(need: np.ndarray, types: list[Shift], use: float, wait: int = 3, opens: int = 8, closes: int = 20,
         seconds: float = 30.0) -> tuple[list[int], float]:
    """need[h - opens] = minutes of work that comes in during hour h. Returns couriers per shift type and the hours."""
    import highspy
    hours = list(range(opens, closes))
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)                          # one process, one setting: HiGHS keeps its first thread count
    h.setOptionValue("time_limit", seconds)
    h.setOptionValue("mip_rel_gap", 0.0)
    top = float(np.ceil(need.sum() / (60 * use)) + len(hours))
    x = [h.addVariable(0, top, t.paid + 0.01, type=highspy.HighsVarType.kInteger) for t in types]        # 0.01: fewer people if equal
    z = {(a, k): h.addVariable(0, h.inf, 0.0) for a in hours for k in range(a, min(a + wait, closes - 1) + 1)}
    for a in hours:
        h.addConstr(sum(z[a, k] for k in hours if (a, k) in z) == float(need[a - opens]))
    for k in hours:
        staff = sum(x[j] for j, t in enumerate(types) if t.works(k))
        h.addConstr(sum(z[a, k] for a in hours if (a, k) in z) - 60 * use * staff <= 0)
        h.addConstr(staff >= 1)
    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"staffing not solved: {h.getModelStatus()}")
    value = h.getSolution().col_value
    count = [int(round(value[v.index])) for v in x]
    return count, float(sum(c * t.paid for c, t in zip(count, types)))


def flat(level: int, opens: int = 8, closes: int = 20) -> tuple[list[Shift], float]:
    """The same number in every open hour: two 6-hour shifts back to back per place."""
    half = (closes - opens) // 2
    team = [Shift(opens + i * half, half) for i in range(2) for _ in range(level)]
    return team, float(sum(s.paid for s in team))


def team_of(count: list[int], types: list[Shift]) -> list[Shift]:
    return [t for c, t in zip(count, types) for _ in range(c)]


def on_duty(team: list[Shift], opens: int = 8, closes: int = 20) -> list[int]:
    return [sum(s.works(k) for s in team) for k in range(opens, closes)]
