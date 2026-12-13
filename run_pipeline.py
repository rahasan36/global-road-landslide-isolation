"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
CODE_DIRS = [
    "common",
    "measurement",
    "damage",
    "topology",
    "future",
    "validation",
    "supplementary_tables",
    "figures/plotting",
]
PYTHONPATH = os.pathsep.join(str(REPO / d) for d in CODE_DIRS)

STAGES = {
    "measurement": [
        ("measurement/combine_full_network.py", []),
    ],
    "damage": [
        ("damage/landslide_damage_mc.py", []),
    ],
    "topology": [
        ("topology/mountain_network_isolation.py", []),
        ("topology/adaptation_frontier.py", []),
        ("topology/extract_corridor_insets.py", []),
    ],
    "future": [
        ("future/climate_and_cascades.py", []),
    ],
    "validation": [
        ("validation/benchmark_and_circularity.py", []),
    ],
    "tables": [
        ("supplementary_tables/build_all_tables_and_data.py", []),
    ],
    "workbook": [
        ("figures/make_workbook.py", []),
    ],
}
ORDER = ["measurement", "damage", "topology", "future", "validation", "tables", "figures", "workbook"]


def run_script(rel_path: str, args: list[str]) -> bool:
    env = dict(os.environ, PYTHONPATH=PYTHONPATH, MPLBACKEND="Agg")
    script = REPO / rel_path
    t0 = time.time()
    r = subprocess.run([sys.executable, str(script)] + list(args), cwd=REPO, env=env)
    status = "ok" if r.returncode == 0 else "failed"
    print(f"{rel_path:<52} {status:<8} {time.time() - t0:6.1f} s", flush=True)
    return r.returncode == 0


def run_figures() -> bool:
    ok = True
    for s in sorted((REPO / "figures").glob("*/make_*.py")):
        ok = run_script(s.relative_to(REPO).as_posix(), []) and ok
    return ok


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: python run_pipeline.py <stage ...|all|module <script.py> [arguments]>")
        print("Stages:", ", ".join(ORDER))
        return 0
    if argv[0] == "module" and len(argv) >= 2:
        return 0 if run_script(argv[1], argv[2:]) else 1
    targets = ORDER if argv[0] == "all" else argv
    unknown = [t for t in targets if t != "figures" and t not in STAGES]
    if unknown:
        print("Unknown stage:", ", ".join(unknown))
        return 2
    failed = []
    for stage in targets:
        if stage == "figures":
            if not run_figures():
                failed.append("figures")
            continue
        for script, args in STAGES[stage]:
            if not run_script(script, args):
                failed.append(script)
                break
    if failed:
        print("Failed:", ", ".join(failed))
        return 1
    print("All requested stages completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
