"""What each piece of information is worth. Trained on the training days, compared on the tuning days.

    python scripts/eta_ablation.py
"""
from __future__ import annotations

import sys

import numpy as np

from common import RESULTS, rounded, save_json
from eta_final import build
from eta_tune import part
from lastmile import eta
from lastmile.features import NUMERIC

HISTORY = ["c_dur", "c_count", "ca_dur", "ca_count", "ca_clock_left", "a_dur", "r_dur", "near_left", "near_weight"]
HAND = ["on_hand", "same_minute", "done_today", "since_first", "since_last", "nearer", "gap_to_next", "same_area"]


def main() -> int:
    f, y = part("yt", "train")
    ft, yt = part("yt", "tune")
    out = {}

    def trees(name, blank):
        a, b = f.copy(), ft.copy()
        a[blank], b[blank] = np.nan, np.nan
        m = build("trees").fit(a, y, b, yt, levels=(0.5,))
        out[name] = eta.score(yt, m.predict(b)[:, [0, 0, 0]])["mae"]
        if not blank:
            gain = m.models[0].feature_importance("gain")
            order = np.argsort(-gain)
            out["gain_share"] = {m.models[0].feature_name()[i]: float(gain[i] / gain.sum()) for i in order[:8]}
        print(name, out[name], flush=True)

    trees("trees, everything", [])
    trees("trees, no habits of the past weeks", HISTORY)
    trees("trees, no similar past parcels", ["near_left", "near_weight"])
    trees("trees, no state of the courier today", HAND)
    trees("trees, no distance", ["dist", "nearer", "gap_to_next"])
    for name, hide in (("network, everything", None), ("network, courier hidden", "courier")):
        maes = []
        for seed in range(3):
            a, b = f.copy(), ft.copy()
            if hide:
                a[hide], b[hide] = 0, 0
            maes.append(eta.score(yt, build("network", seed).fit(a, y, b, yt).predict(b))["mae"])
        out[name] = float(np.mean(maes))
        print(name, maes, flush=True)
    assert set(HISTORY + HAND) <= set(NUMERIC)
    save_json(RESULTS / "eta_ablation.json", rounded(out, 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
