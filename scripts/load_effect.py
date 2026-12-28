"""The optional fourth question: minutes per extra parcel in the hand, first on data with a known answer.

    python scripts/load_effect.py         writes results/load_effect.json. Uses the training and tuning days.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import RESULTS, rounded, save_json
from eta_tune import part
from lastmile import effect

KNOWN, ROUNDS = 5.0, 20


def main() -> int:
    a, b = part("yt", "train"), part("yt", "tune")
    f, y = pd.concat([a[0], b[0]], ignore_index=True), np.r_[a[1], b[1]]
    rng = np.random.default_rng(0)
    t = effect.waves(f, y)
    out = {"known": KNOWN, "rounds": ROUNDS, "waves": len(t), "mean_load": float(t.on_hand.mean()), "made_up": {}}
    for name, hidden in (("everything recorded", 0.0), ("something not recorded", 1.0)):
        got = {"naive": [], "regression": [], "matching": []}
        for k in range(ROUNDS):
            m = effect.made_up(t, KNOWN, hidden, np.random.default_rng(100 + k))
            got["naive"].append(effect.naive(m))
            got["regression"].append(effect.regression(m)["minutes_per_parcel"])
            got["matching"].append(effect.matching(m, rng, 10)["minutes_per_parcel"])
        out["made_up"][name] = {k: {"mean": float(np.mean(v)), "off": float(np.mean(v) / KNOWN - 1), "low": min(v), "high": max(v)} for k, v in got.items()}
        print(name, rounded(out["made_up"][name], 3), flush=True)
    ok = {k: abs(out["made_up"]["everything recorded"][k]["off"]) <= 0.1 for k in ("regression", "matching")}
    out["passed"] = ok
    out["real"] = {"naive": effect.naive(t), "mean_minutes": float(t.y.mean())}
    if ok["regression"]:
        out["real"]["regression"] = effect.regression(t)
    if ok["matching"]:
        out["real"]["matching"] = effect.matching(t, rng)
    print(rounded(out["real"], 3))
    save_json(RESULTS / "load_effect.json", rounded(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
