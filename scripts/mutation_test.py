"""Break the code on purpose, one place at a time, and check that the tests notice.

    python scripts/mutation_test.py            resumes; writes results/mutation.json
    python scripts/mutation_test.py 3 17       only these, nothing stored
Works on a temporary copy; the repository itself is never touched.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common import RESULTS, ROOT, read_json, save_json

DA, FE, ET, SI, PO, CH, ST, EF = (f"src/lastmile/{n}.py" for n in ("data", "features", "eta", "sim", "policies", "check", "staffing", "effect"))

MUTANTS = [
    (FE, "done = known & (td[None, :] <= ta[:, None])", "done = known & (td[None, :] <= ta[:, None] + 60)", "features: sees deliveries of the next hour"),
    (FE, "known = ta[None, :] <= ta[:, None]", "known = ta[None, :] <= ta[:, None] + 30", "features: sees parcels accepted later"),
    (FE, 'hi = np.searchsorted(stamp, stamp, "left")', 'hi = np.searchsorted(stamp, stamp, "right")', "features: history includes today"),
    (FE, "ok = (df.d > df.a) & (df.d // DAY == df.day)", "ok = (df.d > df.a)", "features: overnight parcels used before they arrived"),
    (FE, 'lo = np.maximum(lo, np.searchsorted(code, code, "left"))', "lo = lo * 0", "features: history of other couriers mixed in"),
    (FE, "(to_all < own[:, None])", "(to_all > own[:, None])", "features: farther parcels counted as nearer"),
    (FE, "np.where(np.isfinite(last), ta - last, np.nan)", "np.where(np.isfinite(last), last - ta, np.nan)", "features: time since last delivery negative"),
    (DA, 's = df[(df.split == "train") & df.ax.notna()]', "s = df[df.ax.notna()]", "station taken from all days"),
    (DA, '"tune": (109, 145), "final": (146, 183)', '"tune": (109, 145), "final": (144, 183)', "final days begin inside the tuning days"),
    (ET, "k = int(np.ceil((len(y) + 1) * cover)) - 1", "k = int(np.ceil((len(y) + 1) * (1 - cover))) - 1", "band stretched to the wrong share"),
    (ET, '"cover": float(((y >= low) & (y <= high)).mean())', '"cover": float((y <= high).mean())', "coverage ignores the lower end"),
    (ET, "(err <= 30)", "(err <= 40)", "within 30 minutes counts 40"),
    (ET, "self.tables.append(q[g.size() >= self.least])", "self.tables.append(q)", "median table trusts tiny groups"),
    (ET, "np.where(np.isnan(left), self.table.predict(f)[:, 1], np.maximum(left, self.LEAST_MINUTES))", "np.where(np.isnan(left), self.table.predict(f)[:, 1], left)", "usual hour may be in the past"),
    (ET, "f[c].map(self.codes[c]).fillna(0).to_numpy(int) for c in cols", "f[c].map(self.codes[c]).fillna(1).to_numpy(int) for c in cols", "unknown courier treated as the first one"),
    (ET, "weight = 1 / np.maximum(np.abs(y - self.base - z @ self.w), 1.0)", "weight = np.maximum(np.abs(y - self.base - z @ self.w), 1.0)", "median line: far parcels count more"),
    (ET, "return torch.maximum(levels * e, (levels - 1) * e).sum(1).mean()", "return torch.maximum((1 - levels) * e, -levels * e).sum(1).mean()", "network: low and high ends swapped"),
    (ET, "looked_up = [t(codes[:, j]) for j, t in enumerate(self.tables)]", "looked_up = [t(codes[:, j] * 0) for j, t in enumerate(self.tables)]", "network: embeddings ignored"),
    (ET, "self.net.load_state_dict(best[1])", "pass", "network: last round kept instead of the best"),
    (ET, "torch.manual_seed(self.seed)", "torch.seed()", "network: seed not fixed"),
    (SI, "arrive = leave + drive * slow", "arrive = leave + drive", "driving ignores the courier's pace"),
    (SI, "inside = w.load if s == STATION else w.stop[s]", "inside = w.load if s == STATION else w.stop_guess", "true stop times replaced by the guess"),
    (SI, "        if leave >= now:\n            break", "        if leave > now + 30:\n            break", "couriers drive ahead of the clock"),
    (SI, "return max(now, c.free_guess) if c.free > now else now", "return c.free if c.free > now else now", "dispatcher knows the true finishing time"),
    (SI, "per_km, stop, load = w.per_km * w.guess,", "per_km, stop, load = w.per_km,", "wrong guesses do not reach the driving time"),
    (SI, "for p in range(s + 1, n + 1)]", "for p in range(s, n + 1)]", "parcel delivered before it is picked up"),
    (SI, "wt.late * (took - w.promise) if took > w.promise else 0.0", "0.0", "lateness costs nothing"),
    (SI, "cost += wt.overtime * max(0.0, clock - max(end, begin))", "cost += 0", "overtime costs nothing"),
    (SI, "if w.shifts and w.shifts[k][2] is not None and w.shifts[k][2] <= when", "if w.shifts and w.shifts[k][2] is not None and w.shifts[k][2] < when - 999", "nobody takes the break"),
    (SI, "        if v < best[0] - 1e-9:", "        if v > best[0] + 1e-9 or best[0] == math.inf:", "insertion takes the dearest place"),
    (SI, "back = [s for s in c.plan if s != STATION and s not in c.aboard]", "back = [s for s in c.plan if s != STATION]", "parcels on the vehicle taken back"),
    (SI, '"on_time": sum(v <= w.promise + 1e-9 for v in took) / len(w.t)', '"on_time": sum(v <= w.promise + 1e-9 for v in took) / len(took)', "parcels never delivered are forgotten"),
    (SI, "km.append(d * w.road_factor)", "km.append(d)", "road factor left out"),
    (PO, "return min(crew, key=lambda c: (c.on_hand(), math.dist(c.pos, w.station), c.k))", "return max(crew, key=lambda c: (c.on_hand(), math.dist(c.pos, w.station), c.k))", "fewest picks the fullest hand"),
    (PO, "return [c for c in crew if c.on_hand() <= mean + room]", "return list(crew)", "limit on full hands ignored"),
    (PO, "return (v[1] - v[0] if len(v) > 1 else 0.0, -v[0], -i)", "return (v[0] - v[1] if len(v) > 1 else 0.0, -v[0], -i)", "least regret first"),
    (PO, "if v - (c0 if q == k else cost[q]) < gain - 1e-6:", "if v - (c0 if q == k else cost[q]) > gain + 1e-6:", "polishing accepts worse moves"),
    (PO, "lp.row_lower_ = np.r_[np.ones(len(parcels)), np.zeros(len(couriers))]", "lp.row_lower_ = np.zeros(len(parcels) + len(couriers))", "programme may leave parcels out"),
    (PO, "lp.integrality_ = [highspy.HighsVarType.kInteger] * len(columns)", "lp.col_cost_ = -lp.col_cost_", "programme looks for the dearest choice"),
    (PO, "        added = tuple(i for i in parcels if i in quick[c.k])\n        if added:", "        added = ()\n        if added:", "the heuristic's plan is not offered"),
    (CH, "if loaded_at < rec[\"t\"][s] - tol:", "if loaded_at < 0:", "checker: pick-up before acceptance tolerated"),
    (CH, "if leave < clock - tol:", "if leave < clock - 60:", "checker: overlapping stops tolerated"),
    (CH, "if len(seen) + rec[\"left\"] != n:", "if False:", "checker: missing parcels tolerated"),
    (ST, "h.addConstr(staff >= 1)", "pass", "staffing: empty hours allowed"),
    (ST, "for k in range(a, min(a + wait, closes - 1) + 1)}", "for k in range(a, closes)}", "staffing: work may wait all day"),
    (ST, "- 60 * use * staff <= 0", "- 60 * staff <= 0", "staffing: target load ignored"),
    (ST, "return self.length - (self.pause is not None)", "return self.length", "staffing: the break is paid"),
    (EF, "group = t.groupby([\"courier\", \"hour\"]).ngroup().to_numpy()\n    dummies", "group = np.zeros(len(t), int)\n    dummies", "effect: couriers not held fixed"),
    (EF, "a, b = full[ok], light[j[ok]]", "a, b = full[ok], light[(j[ok] * 0)]", "effect: everybody matched with the first one"),
    # added when the finished project was checked
    (FE, "old = idx[(day[idx] < today)", "old = idx[(day[idx] <= today)", "similar parcels: today's deliveries used"),
    (FE, "power = -(np.hypot(x[new][:, None] - x[old], y[new][:, None] - y[old]) / km + (today - day[old]) / days", "power = -(np.hypot(x[new][:, None] - x[old], y[new][:, None] - y[old]) / km + 0 * day[old]", "similar parcels: age ignored"),
    (FE, "+ np.abs(scan[new][:, None] - scan[old]) / minutes)", "+ 0 * scan[old])", "similar parcels: accept time ignored"),
    (FE, "(run >= run[:, -1:] / 2)", "(run >= run[:, -1:] * 0.9)", "similar parcels: not the middle one"),
    (DA, 'df["cx"], df["cy"] = (mid["lng"] - df.lng.median()) * east', 'df["cx"], df["cy"] = 0 * east', "two regions put on top of each other"),
    (DA, "east = KM_PER_DEGREE * np.cos(np.radians(mid[\"lat\"]))", "east = KM_PER_DEGREE", "a degree east as long as a degree north"),
    (DA, "df.loc[lost, [\"ax\", \"ay\"]] = np.nan", "pass", "accept positions without a signal kept"),
    (ET, "left = f[self.column].to_numpy(float)", "left = f.ca_clock_left.to_numpy(float)", "both usual-hour rules use the same column"),
    (ET, '"width": float((high - low).mean())', '"width": float((p[:, 2] - p[:, 0]).mean())', "band width before calibration"),
    (EF, 'who = t.groupby("courier").ngroup().to_numpy()', 'who = np.arange(len(t))', "effect: waves of one courier taken as independent"),
    (EF, 'code = t.groupby("courier").ngroup().to_numpy()', 'code = np.arange(len(t))', "effect: pairs of one courier taken as independent"),
    (EF, "gap[np.arange(len(full)), j] < 0.5", "gap[np.arange(len(full)), j] < 1e9", "effect: unlike partners accepted"),
    (PO, "            table[j][k] = insert(w, by[k], plans[k], j, now)", "            pass", "heuristic keeps stale costs"),
    (SI, "c.loading_until = finish", "c.loading_until = finish + 30", "parcels handed over after the courier has left"),
    (SI, "if later and (not moments or moments[0] > min(later)):", "if False:", "early parcels wait for the next arrival, not for the first shift"),
    (SI, "sorted(took)[int(0.9 * (len(took) - 1))]", "sorted(took)[int(0.5 * (len(took) - 1))]", "slowest tenth is the median"),
]


def tests_pass(work: Path) -> bool:
    cmd = [sys.executable, "-B", "-m", "pytest", "-x", "-q", "--ignore", "tests/test_repo.py"]
    code = subprocess.run(cmd, cwd=work, capture_output=True, timeout=400).returncode
    if code not in (0, 1):                                  # 1 means tests failed; anything else is a broken run
        raise RuntimeError(f"pytest stopped with code {code}")
    return code == 0


def main() -> int:
    only = [int(a) for a in sys.argv[1:]]
    store = ROOT / "local" / "mutation_part.json"
    done = read_json(store) if store.exists() and not only else {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", "local", "raw", "results", "__pycache__", "docs"))
        if not tests_pass(work):
            print("the unchanged code does not pass its tests")
            return 2
        for i, (rel, old, new, what) in enumerate(MUTANTS, 1):
            if (only and i not in only) or str(i) in done:
                continue
            path = work / rel
            src = path.read_text(encoding="utf-8")
            if src.count(old) != 1:
                print(f"{i}: pattern found {src.count(old)} times in {rel}: {what}")
                return 2
            path.write_text(src.replace(old, new), encoding="utf-8", newline="\n")
            try:
                caught = not tests_pass(work)
            except subprocess.TimeoutExpired:
                caught = True
            path.write_text(src, encoding="utf-8", newline="\n")
            print(f"{i:2d} {'caught' if caught else 'MISSED'}  {what}", flush=True)
            if not only:
                done[str(i)] = {"file": rel, "change": what, "caught": caught}
                save_json(store, done)
        if not tests_pass(work):
            print("the restored copy fails, the run is not valid")
            return 2
    if only:
        return 0
    rows = [done[str(i)] for i in range(1, len(MUTANTS) + 1)]
    save_json(RESULTS / "mutation.json", {"total": len(rows), "caught": sum(r["caught"] for r in rows), "changes": rows})
    print(f"caught {sum(r['caught'] for r in rows)} of {len(rows)}")
    return 0 if all(r["caught"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
