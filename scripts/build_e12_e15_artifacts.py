#!/usr/bin/env python3
import sys
sys.dont_write_bytecode = True
from _common import ROOT, TABLES, copy, count_csv, count_jsonl, write_json

SRC = ROOT / "outputs" / "e12_e15_schema_normalizer"
FILES = [
    "e12_parser_success_by_model.csv",
    "e12_failure_modes.csv",
    "e13_adaptive_routing_results.csv",
    "e14_schema_normalizer_results.csv",
    "e15_latency_controlled_schema_repair.csv",
]

def main() -> None:
    report = {}
    for name in FILES:
        copy(SRC / name, TABLES / name)
        report[name] = {"rows": count_csv(TABLES / name)}
    for name in [
        "e12_parser_per_example.jsonl",
        "e13_adaptive_routing_per_example.jsonl",
        "e14_schema_normalizer_per_example.jsonl",
    ]:
        report[name] = {"rows": count_jsonl(SRC / name)}
    write_json(TABLES / "e12_e15_replay_report.json", report)
    print(report)

if __name__ == "__main__":
    main()
