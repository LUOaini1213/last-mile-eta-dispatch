"""Everything from the raw files to the README and the page, in order. Long steps resume where they stopped.

    python scripts/download_data.py --tracks
    python scripts/reproduce.py                 keeps stored results and fills in what is missing
    python scripts/reproduce.py --from-scratch  moves results/ to local/ first; allow about two hours on a laptop
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time

from common import LOCAL, RESULTS, ROOT

STEPS = [("estimate_detour.py", "detour.json"), ("prepare.py", "leak_check.json"), ("sim_params.py", "sim_params.json"),
         ("eta_tune.py", None), ("eta_final.py", "eta_final.json"), ("eta_ablation.py", "eta_ablation.json"), ("eta_final.py --recheck", "eta_recheck.json"),
         ("dispatch_tune.py", None), ("ip_gap.py", "ip_gap.json"), ("dispatch_final.py", None), ("dispatch_final.py --recheck", "dispatch_recheck.json"),
         ("dispatch_more.py", "dispatch_more.json"), ("ip_share.py", "ip_share.json"),
         ("staffing_run.py tune", "staffing_tuning.json"), ("staffing_run.py one", None), ("staffing_run.py late", None), ("staffing_run.py final", "staffing.json"),
         ("load_effect.py", "load_effect.json"), ("page_data.py", "page_routes.json"), ("mutation_test.py", "mutation.json"),
         ("summarize.py", None), ("build_page.py", None), ("build_readme.py", None)]


def main() -> int:
    LOCAL.mkdir(exist_ok=True)
    if "--from-scratch" in sys.argv:
        old = LOCAL / f"results_{int(time.time())}"
        RESULTS.rename(old)
        RESULTS.mkdir()
        shutil.copy(old / "eta_first_run.json", RESULTS)            # a record of what happened, cannot be computed again
        for name in ("mutation_part.json", "dispatch_more_part.json"):
            (LOCAL / name).unlink(missing_ok=True)
    for step, made in STEPS:
        needs_local = step == "prepare.py" and not (LOCAL / "yt.pkl").exists()
        if made and (RESULTS / made).exists() and not needs_local:
            print("kept ", made)
            continue
        print("run  ", step, flush=True)
        name, *args = step.split()
        if subprocess.run([sys.executable, str(ROOT / "scripts" / name), *args], cwd=ROOT).returncode:
            print("stopped at", step)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
