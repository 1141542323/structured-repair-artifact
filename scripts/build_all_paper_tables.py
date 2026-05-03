#!/usr/bin/env python3
import subprocess
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from _common import ROOT, TABLES, count_csv, write_json

SCRIPTS = [
    "build_rule_bm25_artifacts.py",
    "build_e7_e9_artifacts.py",
    "build_e12_e15_artifacts.py",
    "build_runtime_accounting.py",
]

def main() -> None:
    here = Path(__file__).resolve().parent
    for script in SCRIPTS:
        env = dict(__import__("os").environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        subprocess.run([sys.executable, str(here / script)], check=True, env=env)
    summary = {}
    for path in sorted(TABLES.glob("*.csv")):
        summary[path.name] = {"rows": count_csv(path)}
    write_json(TABLES / "all_paper_tables_replay_report.json", summary)
    print(f"wrote {len(summary)} table summaries to {TABLES}")

if __name__ == "__main__":
    main()
