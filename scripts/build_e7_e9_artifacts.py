#!/usr/bin/env python3
import sys
sys.dont_write_bytecode = True
from _common import ROOT, TABLES, copy, count_csv, count_jsonl, write_json

SRC = ROOT / "outputs" / "e7_e9_transfer"
FILES = [
    "qwen3_14b_e7_cross_schema_transfer.csv",
    "qwen3_14b_e8_unseen_pair_relation.csv",
    "qwen3_14b_e9_prompt_template_robustness.csv",
]

def main() -> None:
    report = {}
    for name in FILES:
        copy(SRC / name, TABLES / name)
        report[name] = {"rows": count_csv(TABLES / name)}
    report["qwen3_14b_e7_e9_per_example.jsonl"] = {
        "rows": count_jsonl(SRC / "qwen3_14b_e7_e9_per_example.jsonl")
    }
    write_json(TABLES / "e7_e9_replay_report.json", report)
    print(report)

if __name__ == "__main__":
    main()
