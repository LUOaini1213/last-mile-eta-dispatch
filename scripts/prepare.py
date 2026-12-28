"""Raw records -> local/<city>.parquet with features, and the check that no feature looks ahead.

    python scripts/prepare.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lastmile import data, features  # noqa: E402

LOCAL, RESULTS = ROOT / "local", ROOT / "results"


def leaks(df: pd.DataFrame, moment: float, rng: np.random.Generator) -> int:
    """Rewrite everything that happens after the moment; count changed feature values before it."""
    changed = df.copy()
    later = changed.d > moment
    changed.loc[later, "d"] = moment + rng.integers(1, 3000, later.sum())
    keep = (df.a <= moment).to_numpy()
    a, b = features.build(df)[keep].to_numpy(float), features.build(changed)[keep].to_numpy(float)
    return int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())


def main() -> int:
    LOCAL.mkdir(exist_ok=True)
    overview, check = {}, {}
    for city in ("yt", "jl"):
        df = data.load(ROOT / "data" / "raw" / f"delivery_{city}.parquet")
        f = features.build(df)
        out = pd.concat([df, f.drop(columns=["courier", "region", "aoi_type"])], axis=1)
        out.to_pickle(LOCAL / f"{city}.pkl")
        y = df.d - df.a
        same = (df.d // data.DAY == df.day) & (y > 0)
        overview[city] = {
            "parcels": len(df), "couriers": int(df.courier.nunique()), "regions": int(df.region.nunique()),
            "days": int(df.day.nunique()), "same_day_share": round(float(same.mean()), 4),
            "not_after_accept": int((y <= 0).sum()),
            "minutes": {q: float(np.quantile(y[same], p)) for q, p in (("p10", .1), ("p25", .25), ("p50", .5), ("p75", .75), ("p90", .9))},
            "smallest_gap_between_deliveries": float(df.sort_values(["courier", "day", "d"]).groupby(["courier", "day"]).d.diff().min()),
            "split": {s: {"parcels": int((df.split == s).sum()), "same_day": int((same & (df.split == s)).sum()),
                          "days": int(df.day[df.split == s].nunique())} for s in data.SPLIT}}
        part = df[(df.day >= 100) & (df.day <= 135)].reset_index(drop=True)
        rng = np.random.default_rng(0)
        moments = [data.DAY * day + minute for day, minute in ((112, 600), (120, 840), (133, 1100))]
        bad = [leaks(part, m, rng) for m in moments]
        check[city] = {"moments": len(moments), "parcels": len(part), "features": len(features.NUMERIC + features.CATEGORY),
                       "changed_values": sum(bad)}
        print(city, json.dumps(overview[city]), check[city], flush=True)
    for name, obj in (("overview", overview), ("leak_check", check)):
        (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return 0 if not any(c["changed_values"] for c in check.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
