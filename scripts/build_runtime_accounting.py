#!/usr/bin/env python3
import sys
sys.dont_write_bytecode = True
from _common import ROOT, TABLES, copy, count_csv, count_jsonl, write_json

SRC = ROOT / "outputs" / "e6_runtime_accounting"

def main() -> None:
    copy(SRC / "runtime_accounting_summary.csv", TABLES / "runtime_accounting_summary.csv")
    copy(SRC / "runtime_ttft_vs_reuse_scatter.csv", TABLES / "runtime_ttft_vs_reuse_scatter.csv")
    copy(SRC / "runtime_ttft_vs_reuse_scatter.png", TABLES / "figures" / "runtime_ttft_vs_reuse_scatter.png")
    report = {
        "runtime_accounting_summary.csv": {"rows": count_csv(TABLES / "runtime_accounting_summary.csv")},
        "runtime_ttft_vs_reuse_scatter.csv": {"rows": count_csv(TABLES / "runtime_ttft_vs_reuse_scatter.csv")},
        "runtime_accounting_per_example.jsonl": {"rows": count_jsonl(SRC / "runtime_accounting_per_example.jsonl")},
    }
    write_json(TABLES / "runtime_accounting_replay_report.json", report)
    print(report)

if __name__ == "__main__":
    main()
