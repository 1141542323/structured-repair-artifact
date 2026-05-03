#!/usr/bin/env python3
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from _common import ROOT, TABLES, copy, count_csv, count_jsonl, write_json

SRC = ROOT / "outputs" / "e1_rule_bm25"
FILES = [
    "e1_e2_main_comparison_table.csv",
    "e1_e2_main_comparison_table.md",
    "e1_e2_rule_bm25_results.csv",
    "e1_rule_variant_results.csv",
    "e3_e4_cuad_candidate_pool_diagnostics.csv",
]

def main() -> None:
    report = {}
    for name in FILES:
        copy(SRC / name, TABLES / name)
        if name.endswith(".csv"):
            report[name] = {"rows": count_csv(TABLES / name)}
    report["e2_bm25_internal_per_example.jsonl"] = {
        "rows": count_jsonl(SRC / "e2_bm25_internal_per_example.jsonl")
    }
    write_json(TABLES / "rule_bm25_replay_report.json", report)
    print(report)

if __name__ == "__main__":
    main()
