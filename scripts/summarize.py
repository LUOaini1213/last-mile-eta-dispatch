"""Collect the headline numbers and judge them by the rules written in docs/design.md beforehand.

    python scripts/summarize.py           writes results/summary.json
"""
from __future__ import annotations

import sys

from common import RESULTS, read_json, rounded, save_json

SIMPLE = ("table", "table_courier", "habit", "nearby")


def main() -> int:
    r = {k: read_json(RESULTS / f"{k}.json") for k in ("eta_final", "dispatch_final", "ip_gap", "staffing", "load_effect", "leak_check", "mutation", "dispatch_more")}
    yt = {k: v["mean"] for k, v in r["eta_final"]["cities"]["yt"]["methods"].items()}
    jl = {k: v["mean"] for k, v in r["eta_final"]["cities"]["jl"]["methods"].items()}
    simple = min(SIMPLE, key=lambda k: yt[k]["mae"])
    model = min((k for k in yt if k not in SIMPLE), key=lambda k: yt[k]["mae"])
    d, base = r["dispatch_final"], r["dispatch_final"]["cases"]["base"]
    now, wait = d["best_at_once"], d["best_together"]
    a, b = base["table"][now], base["table"][wait]
    s = r["staffing"]
    strong = min(("difference_one", "difference_late"), key=lambda k: s[k]["on_time"]["mean"])          # the harder comparison
    more = [100 * v["on_time"]["mean"] for v in r["dispatch_more"]["cases"].values()]
    flips = []
    for case in ("low", "high", "each"):
        t = d["cases"][case]["table"]
        for key, sign in (("on_time", 1), ("minutes", -1)):
            if (t[wait][key] - t[now][key]) * sign * (b[key] - a[key]) * sign < 0:
                flips.append(f"{case} {key}")
    gap = max(v["quick_extra"] for v in r["ip_gap"].values())
    out = {
        "simple": simple, "model": model, "gain_over_simple": 1 - yt[model]["mae"] / yt[simple]["mae"],
        "gain_over_simple_jl": 1 - jl[model]["mae"] / min(jl[k]["mae"] for k in SIMPLE),
        "network_minus_trees": yt["network"]["mae"] - yt["trees"]["mae"],
        "together_on_time_points": 100 * (b["on_time"] - a["on_time"]), "together_minutes_share": 1 - b["minutes"] / a["minutes"],
        "together_on_time_low": min(more), "together_on_time_high": max(more),
        "together_km_share": 1 - b["km"] / a["km"], "flips": flips, "largest_quick_extra": gap,
        "staffing_points": 100 * s["difference"]["on_time"]["mean"], "staffing_points_one": 100 * s["difference_one"]["on_time"]["mean"], "staffing_points_late": 100 * s["difference_late"]["on_time"]["mean"],
        "staffing_ok_against_flat": 100 * s["difference"]["on_time"]["mean"] >= 1 and s["difference"]["paid"]["mean"] <= 0,
        "failed": {
            "1 模型比最好的简单办法少不到 10%": 1 - yt[model]["mae"] / yt[simple]["mae"] < 0.10,
            "2 小网络不如梯度提升树": yt["network"]["mae"] >= yt["trees"]["mae"],
            "3 90% 区间没有落在 87% 到 93%": not 0.87 <= yt[model]["cover"] <= 0.93,
            "4 攒单派没有明显好处": 100 * (b["on_time"] - a["on_time"]) < 1 and 1 - b["minutes"] / a["minutes"] < 0.03,
            "5 启发式比整数规划高 3% 以上": gap > 0.03,
            "6 预估错 20% 时先后倒过来": bool(flips),
            "7 按单量排班，比更强的对照（同一个班次，留一个人晚点来）准时率高不到 1 个百分点": 100 * s[strong]["on_time"]["mean"] < 1 or s[strong]["paid"]["mean"] > 0,
            "8 影响估计在合成数据上偏差超过 10%": not all(r["load_effect"]["passed"].values()),
            "9 有派单记录没通过检查，或特征看到了以后的事": bool(d["checked"]["wrong"] or s["wrong"] or any(v["wrong"] for v in r["dispatch_more"]["cases"].values()) or any(c["changed_values"] for c in r["leak_check"].values()))}}
    save_json(RESULTS / "summary.json", rounded(out))
    print({k: v for k, v in rounded(out).items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
