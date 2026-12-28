"""Write README.md and docs/results.md from results/*.json. No number is typed by hand.

    python scripts/build_readme.py [--check]
"""
from __future__ import annotations

import sys

from build_page import RULE_NAMES
from common import RESULTS, ROOT, read_json

METHODS = {"table": "中位数表（区域、小时）", "table_courier": "中位数表（快递员、小时）", "habit": "照平时的点", "nearby": "照附近的件", "linear": "线性回归", "trees": "梯度提升树", "network": "小网络"}
CASES = {"base": "平均数估对了", "low": "全部低估 20%", "high": "全部高估 20%", "each": "每人各有快慢，正负 20%", "promise3": "3 小时内算准时", "promise5": "5 小时内算准时", "fewer": "人少两成"}
FILES = ("overview", "detour", "sim_params", "eta_tuning", "eta_first_run", "eta_final", "eta_ablation", "eta_recheck", "dispatch_tuning", "dispatch_final", "dispatch_recheck", "dispatch_more", "ip_gap", "ip_share", "staffing_tuning",
         "staffing", "load_effect", "leak_check", "mutation", "summary")
# Numbers in the text that are settings or definitions, not results.
FIXED_NUMBERS = {0, 30, 90, 95, 20, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 22}


def pct(v, d=1):
    return f"{100 * v:.{d}f}%"


def load_all() -> dict:
    return {k: read_json(RESULTS / f"{k}.json") if (RESULTS / f"{k}.json").exists() else None for k in FILES}


def span(m, key, f):
    lo, hi = f(m["low"][key]), f(m["high"][key])
    return f"{f(m['mean'][key])}" if lo == hi else f"{f(m['mean'][key])}（{lo} 到 {hi}）"


def eta_table(city) -> list[str]:
    out = ["| 方法 | 平均差（分钟） | 差在 30 分钟内 | 90% 区间实际盖住 | 区间平均宽（分钟） |", "|---|---|---|---|---|"]
    for k, name in METHODS.items():
        m = city["methods"][k]
        out.append(f"| {name} | {span(m, 'mae', lambda v: f'{v:.1f}')} | {span(m, 'within30', pct)} | {span(m, 'cover', pct)} | {m['mean']['width']:.0f} |")
    return out


def rule_table(case, families) -> list[str]:
    out = ["| 派法 | 准时率 | 平均用时（分钟） | 最慢的一成从几分钟起 | 每人行程（公里） | 忙闲差（分钟） |", "|---|---|---|---|---|---|"]
    for f in families:
        t = case["table"][f]
        name = RULE_NAMES[f.replace(" in order", "")] + ("，先接先送" if f.endswith("in order") else "")
        out.append(f"| {name} | {pct(t['on_time'])} | {t['minutes']:.0f} | {t['p90']:.0f} | {t['km']:.1f} | {t['busy_sd']:.0f} |")
    return out


def group_table(e, group) -> list[str]:
    best = min(e["groups"], key=lambda k: e["methods"][k]["mean"]["mae"])
    out = ["| | 件数 | " + " | ".join(METHODS[k] for k in e["groups"]) + f" | {METHODS[best]}的区间盖住 |", "|---|---|" + "---|" * (len(e["groups"]) + 1)]
    for g in e["groups"]["trees"][group]:
        row = [e["groups"][k][group][g] for k in e["groups"]]
        out.append(f"| {g} | {row[0]['n']} | " + " | ".join(f"{r['mae']:.1f}" for r in row) + f" | {pct(e['groups'][best][group][g]['cover'])} |")
    return out


def results_page(r) -> str:
    y, j = r["eta_final"]["cities"]["yt"], r["eta_final"]["cities"]["jl"]
    out = ["# 全部结果", "", "由 `scripts/build_readme.py` 从 `results/` 生成。", "", "## 第 1 问", "", f"烟台，最终检验段 {y['parcels']} 件。小网络和梯度提升树是 5 个随机种子的平均，括号里是最低和最高；下面的分组表只用第 1 个种子。", ""]
    out += eta_table(y) + ["", f"吉林，同样的参数，{j['parcels']} 件。", ""] + eta_table(j)
    first = r["eta_first_run"]
    out += ["", f"第一次检验（提交 `{first['commit']}`），那时还没有「照附近的件」这条规则，模型也没有这条信息。平均差（分钟）：", "", "| 方法 | 烟台 | 吉林 |", "|---|---|---|"]
    out += [f"| {METHODS[k]} | {v['mae']:.1f} | {first['cities']['jl'][k]['mae']:.1f} |" for k, v in first["cities"]["yt"].items()]
    out += ["", "没有当天送到的件也算进去（烟台另有 " + str(y["not_same_day"]) + " 件）：", "", "| 方法 | 平均差（分钟） | 区间实际盖住 |", "|---|---|---|"]
    out += [f"| {METHODS[k]} | {y['methods'][k]['mean']['mae_with_overnight']:.1f} | {pct(y['methods'][k]['mean']['cover_with_overnight'])} |" for k in METHODS]
    out += ["", "区间校准以前，模型自己给的 90% 区间实际盖住多少、校准加了几分钟：", "", "| 方法 | 校准前 | 两头各加（分钟） | 校准后 |", "|---|---|---|---|"]
    out += [f"| {METHODS[k]} | {pct(m['mean']['cover_plain'])} | {m['mean']['added']:.1f} | {pct(m['mean']['cover'])} |" for k, m in y["methods"].items()]
    for g, title in (("slot", "按接单时段，平均差（分钟）"), ("hand", "按接单时手上的件数，平均差（分钟）"), ("courier", "按快递员是否在训练段出现过，平均差（分钟）"), ("period", "按日期，平均差（分钟）")):
        out += ["", f"{title}：", ""] + group_table(y, g)
    out += ["", "调参段上试过的设置（`leaves` 每棵树最多几片叶子，`least` 每片叶子最少几件，`hidden` 两层各多宽，`courier` 快递员嵌入几个数，`rate` 学习率，`drop` 随机丢弃的比例，"
            "`shrink` 收缩的力度，`rounds` 大于 0 表示以中位数为目标；`nearby` 照附近的件，`km`、`days`、`minutes` 是隔多远、隔几天、接单时间差几分钟，权重降到约三分之一）：", "", "| 设置 | 平均差（分钟） | 差在 30 分钟内 |", "|---|---|---|"]
    out += [f"| `{k}` | {v['mae']:.2f} | {pct(v['within30'])} |" for k, v in r["eta_tuning"].items()]
    out += ["", "## 第 2 问", ""]
    d = r["dispatch_final"]
    for c, name in CASES.items():
        out += [f"### {name}", ""] + rule_table(d["cases"][c], d["cases"][c]["table"]) + [""]
    out += ["### 调参段上试过的设置", "", "`every` 是每隔几分钟派一次，`late` 是超时每分钟的权重，`room` 是手上最多可以比平均多几件，`in order` 是先接先送。",
            "名字对应：" + "，".join(f"`{k}` {v}" for k, v in RULE_NAMES.items()) + "。", "", "| 设置 | 准时率 | 平均用时（分钟） | 每人行程（公里） |", "|---|---|---|---|"]
    out += [f"| `{k}` | {pct(v['on_time'])} | {v['minutes']:.1f} | {v['km']:.1f} |" for k, v in r["dispatch_tuning"]["settings"].items()]
    out += ["", "## 第 3 问", ""]
    s = r["staffing"]
    for reg, v in s["regions"].items():
        out += [f"### 区域 {reg}", "", "| 时段 | " + " | ".join(f"{h} 点" for h in range(8, 20)) + " |", "|---|" + "---|" * 12,
                "| 平均每小时接单 | " + " | ".join(f"{x:.1f}" for x in v["volume"]) + " |", "| 按单量排的人数 | " + " | ".join(map(str, v["on_duty"])) + " |", "",
                "班次：" + "；".join(f"{x['start']} 点到 {x['end']} 点 {x['couriers']} 人" + (f"（{x['break']} 点休息）" if x["break"] else "") for x in v["shifts"]) + "。", "",
                "| 排法 | 上班小时（含加班） | 准时率 | 送到的件平均用时（分钟） |", "|---|---|---|---|", f"| 按单量 | {v['planned']['paid']:.1f} | {pct(v['planned']['on_time'])} | {v['planned']['minutes']:.0f} |"]
        q = v["one"]
        out.append(f"| 所有人同一个班次，{v['one_people']} 人 | {q['paid']:.1f} | {pct(q['on_time'])} | {q['minutes']:.0f} |")
        q = v["late"]
        out.append(f"| 同上，留一个人晚点来 | {q['paid']:.1f} | {pct(q['on_time'])} | {q['minutes']:.0f} |")
        out += [f"| 每个时段 {n} 人 | {q['paid']:.1f} | {pct(q['on_time'])} | {q['minutes']:.0f} |" for n, q in v["flat"].items()] + [""]
    out += ["## 第 4 问", "", "| 方法 | 已知答案是 5：全部记录在案 | 已知答案是 5：有没记录的因素 |", "|---|---|---|"]
    a, b = r["load_effect"]["made_up"].values()
    out += [f"| {n} | {a[k]['mean']:.2f} | {b[k]['mean']:.2f} |" for k, n in (("naive", "什么都不控制"), ("regression", "控制变量的回归"), ("matching", "匹配"))]
    return "\n".join(out) + "\n"


def readme(r) -> str:
    text = (ROOT / "scripts" / "readme_template.md").read_text(encoding="utf-8")
    env = {**r, "pct": pct, "METHODS": METHODS, "RULE_NAMES": RULE_NAMES, "CASES": CASES, "eta_table": eta_table, "rule_table": rule_table, "group_table": group_table}
    out, i = [], 0
    while (a := text.find("{{", i)) >= 0:                        # {{ expression }} is replaced by its value
        b = text.index("}}", a)
        value = eval(text[a + 2:b], env)                         # noqa: S307  the template is part of this repository
        out += [text[i:a], "\n".join(value) if isinstance(value, list) else str(value)]
        i = b + 2
    return "".join(out) + text[i:]


def main() -> int:
    r = load_all()
    new = {ROOT / "README.md": readme(r), ROOT / "docs" / "results.md": results_page(r)}
    if "--check" in sys.argv:
        return 0 if all(p.exists() and p.read_text(encoding="utf-8") == t for p, t in new.items()) else 1
    for p, t in new.items():
        p.write_text(t, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
