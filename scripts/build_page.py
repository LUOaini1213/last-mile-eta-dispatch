"""Put the stored results into the page template: docs/index.html, one file, works offline.

    python scripts/build_page.py [--check]
"""
from __future__ import annotations

import json
import sys

from common import RESULTS, ROOT, read_json

METHODS = {"nearby": "照附近的件（简单规则）", "linear": "线性回归", "trees": "梯度提升树", "network": "小网络"}
RULE_NAMES = {"recorded": "照真实记录派", "nearest": "派给最近的人", "fewest": "派给手上件最少的人", "soonest": "按预估时间最短的人", "same_way": "派给最顺路的人",
              "cheapest": "马上派，代价增加最少", "together": "攒几分钟一起派", "together again": "攒几分钟一起派，没取走的可以改派"}


def page() -> str:
    e, routes = read_json(RESULTS / "eta_final.json")["cities"]["yt"], read_json(RESULTS / "page_routes.json")
    eta = {}
    for m, name in METHODS.items():
        r = e["methods"][m]["runs"][0]                         # the page shows the first seed, like the tables by group
        eta[m] = {"name": name, "mae": r["mae"], "within30": r["within30"], "cover": r["cover"], "width": r["width"],
                  "share": e["errors"][m]["share"], "slot": {k: {q: v[q] for q in ("n", "mae", "within30", "cover")} for k, v in e["groups"][m]["slot"].items()}}
    d = read_json(RESULTS / "dispatch_final.json")
    data = {"mean": {k: d["cases"]["base"]["table"][k]["on_time"] for k in routes["rules"]}, "days": d["region_days"], "routes": routes, "names": {k: RULE_NAMES[k] for k in routes["rules"]}, "eta": eta, "bins": e["errors"]["trees"]["from"], "parcels": e["parcels"]}
    text = (ROOT / "scripts" / "page_template.html").read_text(encoding="utf-8")
    return text.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))


def main() -> int:
    out, new = ROOT / "docs" / "index.html", page()
    if "--check" in sys.argv:
        return 0 if out.read_text(encoding="utf-8") == new else 1
    out.write_text(new, encoding="utf-8", newline="\n")
    (ROOT / "docs" / ".nojekyll").touch()
    print(len(new) // 1024, "KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
