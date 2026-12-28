"""The repository as a whole: README and page come from the results, and the results fit together."""
import json
import re

import pytest

from helpers import ROOT
from lastmile import features

RES = ROOT / "results"
pytestmark = pytest.mark.skipif(not (RES / "summary.json").exists(), reason="no results in this copy")
NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w]|\.\d)")


def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def test_readme_and_results_page_are_generated():
    import build_readme
    r = build_readme.load_all()
    assert (ROOT / "README.md").read_text(encoding="utf-8") == build_readme.readme(r)
    assert (ROOT / "docs" / "results.md").read_text(encoding="utf-8") == build_readme.results_page(r)


def test_page_is_generated_and_stands_alone():
    import build_page
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert html == build_page.page()
    assert not re.search(r"<(?:script|link|img|iframe)[^>]+(?:src|href)=", html) and "fetch(" not in html
    assert (ROOT / "docs" / ".nojekyll").exists()


def test_numbers_typed_into_the_readme_template_are_settings_only():
    import build_readme
    text = (ROOT / "scripts" / "readme_template.md").read_text(encoding="utf-8")
    text = re.sub(r"\{\{.*?\}\}|```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`\n]*`|\]\([^)]*\)|https?://\S+|\d+ 月 \d+ 日|第 \d 问|20\d\d-\d\d-\d\d|arXiv [\d.]+|(?:BY-NC|Python|Apache-2|Question) ?[\d.]*", " ", text)
    text = re.sub(r"^\d\. ", "", text, flags=re.M)
    bad = [t for t in NUM.findall(text) if float(t) not in build_readme.FIXED_NUMBERS]
    assert bad == []


def test_summary_is_what_the_results_give(monkeypatch):
    import summarize
    made = {}
    monkeypatch.setattr(summarize, "save_json", lambda path, obj: made.update(obj))
    summarize.main()
    assert json.loads(json.dumps(made)) == load("summary")


def test_dispatch_summary_matches_the_single_days():
    import dispatch_final
    runs, out = load("dispatch_runs"), load("dispatch_final")
    again = dispatch_final.rounded(dispatch_final.summarise(runs["runs"]))
    assert json.loads(json.dumps(again)) == out
    assert out["checked"]["wrong"] == 0 and load("staffing")["wrong"] == 0
    for v in runs["runs"].values():
        assert len(v["days"]) == out["region_days"]


def test_extra_runs_belong_to_the_main_result():
    main, share, more = load("dispatch_final"), load("ip_share"), load("dispatch_more")
    base = main["cases"]["base"]["table"][main["best_together"]]
    assert share["on_time"] == pytest.approx(base["on_time"], abs=1e-4) and share["one_parcel"] <= share["by_programme"] <= share["decisions"]
    assert (more["together"], more["at_once"]) == (main["best_together"], main["best_at_once"])
    assert all(v["wrong"] == 0 for v in more["cases"].values()) and more["cases"]["other days"]["region_days"] == 84


def test_settings_were_chosen_on_the_tuning_days():
    import dispatch_tune
    t = load("dispatch_tuning")
    for family, name in t["chosen"].items():
        rows = {k: v for k, v in t["settings"].items() if v["family"] == family}
        assert dispatch_tune.pick(rows) == name
    e, tried = load("eta_final")["settings"], load("eta_tuning")
    for kind, name in e.items():
        assert tried[name]["mae"] == min(v["mae"] for k, v in tried.items() if k.startswith(kind))
    near = {k: v["mae"] for k, v in tried.items() if k.startswith("nearby")}
    assert min(near, key=near.get) == "nearby km={} days={} minutes={}".format(*features.NEAR)


def test_nothing_looked_ahead_and_broken_code_was_noticed():
    assert all(c["changed_values"] == 0 for c in load("leak_check").values())
    m = load("mutation")
    assert m["total"] >= 12 and m["caught"] == m["total"] == len(m["changes"])


def test_page_routes_are_made_up():
    import page_data
    routes = load("page_routes")
    assert set(routes) == {"rules", "slots", "promise", "examples"}
    assert len(routes["examples"]) == len(page_data.EXAMPLES)
    for e, example in zip(routes["examples"], page_data.EXAMPLES):
        day = page_data.made_up(*example)
        assert set(e) == {"rules", "t", "xy", "couriers"}
        assert (e["t"], e["xy"], e["couriers"]) == (day["t"], day["xy"], day["couriers"])         # drawn at random, not taken from the records
