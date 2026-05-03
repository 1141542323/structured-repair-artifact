# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Build E5 selective-induced regression causal split artifacts.

For each (model, dataset), examples are split by raw Baseline/Selective
correctness:

* baseline_correct_selective_wrong
* baseline_wrong_selective_wrong
* baseline_wrong_selective_correct
* both_correct

Each repair/control method is then evaluated inside those strata.
"""

import csv
import json
import os
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable


ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
OUT_DIR = ROOT / "outputs" / "paper_repro_task23_e5_causal_split"


DATASETS = [
    {
        "model_label": "Qwen3-32B",
        "model_family": "Qwen3",
        "source": ROOT / "outputs" / "paper_repro_step3_posthoc_baselines" / "posthoc_baselines_per_example.jsonl",
        "workloads": ["strong_trap_full200", "benign_full200"],
    },
    {
        "model_label": "Qwen3-32B",
        "model_family": "Qwen3",
        "source": ROOT / "outputs" / "paper_repro_step6_public_benchmarks" / "cuad_results" / "cuad_per_example.jsonl",
        "workloads": ["CUAD public segment retrieval"],
    },
    {
        "model_label": "Qwen3-14B",
        "model_family": "Qwen3",
        "source": ROOT / "outputs" / "paper_repro_step7_multimodel" / "runs" / "qwen3-14b" / "core_per_example.jsonl",
        "workloads": ["strong_trap_full200", "benign_full200"],
    },
    {
        "model_label": "Qwen3-14B",
        "model_family": "Qwen3",
        "source": ROOT / "outputs" / "paper_repro_step11_qwen3_14b" / "cuad" / "results" / "cuad_per_example.jsonl",
        "workloads": ["CUAD public segment retrieval"],
    },
    {
        "model_label": "Qwen3-8B",
        "model_family": "Qwen3",
        "source": ROOT / "outputs" / "paper_repro_step7_multimodel" / "runs" / "qwen3-8b" / "core_per_example.jsonl",
        "workloads": ["strong_trap_full200", "benign_full200"],
    },
    {
        "model_label": "Qwen3-8B",
        "model_family": "Qwen3",
        "source": ROOT / "outputs" / "paper_repro_step13_qwen3_8b_cuad" / "results" / "cuad_per_example.jsonl",
        "workloads": ["CUAD public segment retrieval"],
    },
    {
        "model_label": "Meta-Llama-3.1-8B-Instruct",
        "model_family": "Llama",
        "source": ROOT / "outputs" / "paper_repro_step7_multimodel" / "runs" / "meta-llama-3.1-8b-instruct" / "core_per_example.jsonl",
        "workloads": ["strong_trap_full200", "benign_full200"],
    },
    {
        "model_label": "Meta-Llama-3.1-8B-Instruct",
        "model_family": "Llama",
        "source": ROOT / "outputs" / "paper_repro_step12_llama_cuad" / "results" / "cuad_per_example.jsonl",
        "workloads": ["CUAD public segment retrieval"],
    },
]

EXTRA_REPAIR_SOURCES = [
    {
        "model_label": "Qwen3-14B",
        "model_family": "Qwen3",
        "workload": "benign_full200",
        "source": ROOT / "outputs" / "paper_repro_task22_qwen3_14b_benign_boundary" / "adaptive_router_per_example.jsonl",
    }
]

METHOD_ORDER = {
    "Selective+Simple": 10,
    "Selective+Delta": 20,
    "Selective+SelfRepair": 30,
    "AdaptiveDeltaOrSelfRepair": 40,
    "AdaptiveSchemaNormalizerOrSelfRepair": 50,
    "Baseline+Delta": 90,
}

QUADRANTS = [
    "baseline_correct_selective_wrong",
    "baseline_wrong_selective_wrong",
    "baseline_wrong_selective_correct",
    "both_correct",
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    dataset_rows: list[dict[str, Any]] = []

    for spec in DATASETS:
        normalized = load_source_rows(spec)
        add_extra_repairs(normalized, spec)
        dataset_key = (spec["model_label"], spec["model_family"])
        for workload in spec["workloads"]:
            rows = [row for row in normalized if row["workload"] == workload]
            if not rows:
                continue
            per_example, summary = build_dataset_split(
                model_label=dataset_key[0],
                model_family=dataset_key[1],
                workload=workload,
                rows=rows,
            )
            all_rows.extend(per_example)
            summary_rows.extend(summary)
            dataset_rows.append(build_dataset_quadrant_summary(dataset_key[0], dataset_key[1], workload, per_example))

    summary_rows.sort(
        key=lambda row: (
            row["model_label"],
            dataset_sort_key(row["workload"]),
            METHOD_ORDER.get(row["method"], 999),
        )
    )
    dataset_rows.sort(key=lambda row: (row["model_label"], dataset_sort_key(row["workload"])))
    all_rows.sort(key=lambda row: (row["model_label"], dataset_sort_key(row["workload"]), row["sample_id"], METHOD_ORDER.get(row["method"], 999)))

    write_jsonl(OUT_DIR / "e5_causal_split_per_example.jsonl", all_rows)
    write_csv(OUT_DIR / "e5_causal_split_summary.csv", summary_rows)
    write_csv(OUT_DIR / "e5_dataset_quadrants.csv", dataset_rows)
    write_summary(summary_rows, dataset_rows)
    write_manifest(summary_rows, all_rows)


def load_source_rows(spec: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in load_jsonl(Path(spec["source"])):
        workload = raw.get("workload") or raw.get("task")
        if workload not in spec["workloads"]:
            continue
        method = str(raw.get("method"))
        if method not in {"Baseline", "Selective", "Selective+Simple", "Selective+Delta", "Selective+SelfRepair", "Baseline+Delta"}:
            continue
        rows.append(
            {
                "model_label": spec["model_label"],
                "model_family": spec["model_family"],
                "workload": workload,
                "method": method,
                "sample_id": str(raw.get("sample_id")),
                "gold": raw.get("gold"),
                "pred": raw.get("pred"),
                "correct": bool(raw.get("correct")),
                "repaired_flag": bool(raw.get("repaired")),
                "broken_flag": bool(raw.get("broken")),
                "fallback": bool(raw.get("fallback")),
                "posthoc_latency_ms": to_float(raw.get("posthoc_latency_ms")) or 0.0,
                "source_path": str(spec["source"]),
            }
        )
    return rows


def add_extra_repairs(rows: list[dict[str, Any]], spec: dict[str, Any]) -> None:
    for extra in EXTRA_REPAIR_SOURCES:
        if extra["model_label"] != spec["model_label"] or extra["model_family"] != spec["model_family"]:
            continue
        if extra["workload"] not in spec["workloads"] or not Path(extra["source"]).exists():
            continue
        for raw in load_jsonl(Path(extra["source"])):
            rows.append(
                {
                    "model_label": extra["model_label"],
                    "model_family": extra["model_family"],
                    "workload": extra["workload"],
                    "method": str(raw.get("method")),
                    "sample_id": str(raw.get("sample_id")),
                    "gold": raw.get("gold"),
                    "pred": raw.get("pred"),
                    "correct": bool(raw.get("correct")),
                    "repaired_flag": bool(raw.get("repaired")),
                    "broken_flag": bool(raw.get("broken")),
                    "fallback": bool(raw.get("fallback")),
                    "posthoc_latency_ms": to_float(raw.get("posthoc_latency_ms")) or 0.0,
                    "source_path": str(extra["source"]),
                }
            )


def build_dataset_split(
    *,
    model_label: str,
    model_family: str,
    workload: str,
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_method_sample = {(row["method"], row["sample_id"]): row for row in rows}
    sample_ids = sorted({row["sample_id"] for row in rows if row["method"] in {"Baseline", "Selective"}})
    repair_methods = sorted(
        {
            row["method"]
            for row in rows
            if row["method"] not in {"Baseline", "Selective"}
        },
        key=lambda method: METHOD_ORDER.get(method, 999),
    )
    per_example: list[dict[str, Any]] = []
    for sample_id in sample_ids:
        baseline = by_method_sample.get(("Baseline", sample_id))
        selective = by_method_sample.get(("Selective", sample_id))
        if baseline is None or selective is None:
            continue
        quadrant = classify_quadrant(bool(baseline["correct"]), bool(selective["correct"]))
        for method in repair_methods:
            repair = by_method_sample.get((method, sample_id))
            if repair is None:
                continue
            row = {
                "model_label": model_label,
                "model_family": model_family,
                "workload": workload,
                "sample_id": sample_id,
                "method": method,
                "baseline_correct": bool(baseline["correct"]),
                "selective_correct": bool(selective["correct"]),
                "repair_correct": bool(repair["correct"]),
                "quadrant": quadrant,
                "selective_induced_error": quadrant == "baseline_correct_selective_wrong",
                "repair_fixed_selective_error": bool((not selective["correct"]) and repair["correct"]),
                "repair_broke_selective_correct": bool(selective["correct"] and not repair["correct"]),
                "repair_fixed_baseline_wrong": bool((not baseline["correct"]) and repair["correct"]),
                "fallback": bool(repair["fallback"]),
                "posthoc_latency_ms": repair["posthoc_latency_ms"],
                "gold": baseline.get("gold"),
                "baseline_pred": baseline.get("pred"),
                "selective_pred": selective.get("pred"),
                "repair_pred": repair.get("pred"),
                "source_path": repair.get("source_path"),
            }
            per_example.append(row)
    summary = summarize_methods(model_label, model_family, workload, per_example, repair_methods)
    return per_example, summary


def classify_quadrant(baseline_correct: bool, selective_correct: bool) -> str:
    if baseline_correct and not selective_correct:
        return "baseline_correct_selective_wrong"
    if (not baseline_correct) and (not selective_correct):
        return "baseline_wrong_selective_wrong"
    if (not baseline_correct) and selective_correct:
        return "baseline_wrong_selective_correct"
    return "both_correct"


def summarize_methods(
    model_label: str,
    model_family: str,
    workload: str,
    per_example: list[dict[str, Any]],
    repair_methods: list[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for method in repair_methods:
        group = [row for row in per_example if row["method"] == method]
        if not group:
            continue
        by_q = {quadrant: [row for row in group if row["quadrant"] == quadrant] for quadrant in QUADRANTS}
        bcsw = by_q["baseline_correct_selective_wrong"]
        bwsw = by_q["baseline_wrong_selective_wrong"]
        bwsc = by_q["baseline_wrong_selective_correct"]
        both = by_q["both_correct"]
        s_wrong = [row for row in group if not row["selective_correct"]]
        s_correct = [row for row in group if row["selective_correct"]]
        repaired_total = sum(int(row["repair_fixed_selective_error"]) for row in group)
        broken_total = sum(int(row["repair_broke_selective_correct"]) for row in group)
        out.append(
            {
                "model_label": model_label,
                "model_family": model_family,
                "workload": workload,
                "method": method,
                "num_examples": len(group),
                "baseline_accuracy": rate(row["baseline_correct"] for row in group),
                "selective_accuracy": rate(row["selective_correct"] for row in group),
                "repair_accuracy": rate(row["repair_correct"] for row in group),
                "baseline_correct_selective_wrong_n": len(bcsw),
                "baseline_correct_selective_wrong_repaired": sum(int(row["repair_correct"]) for row in bcsw),
                "baseline_correct_selective_wrong_repair_rate": rate(row["repair_correct"] for row in bcsw),
                "baseline_wrong_selective_wrong_n": len(bwsw),
                "baseline_wrong_selective_wrong_repaired": sum(int(row["repair_correct"]) for row in bwsw),
                "baseline_wrong_selective_wrong_repair_rate": rate(row["repair_correct"] for row in bwsw),
                "baseline_wrong_selective_correct_n": len(bwsc),
                "baseline_wrong_selective_correct_preserved": sum(int(row["repair_correct"]) for row in bwsc),
                "baseline_wrong_selective_correct_preserve_rate": rate(row["repair_correct"] for row in bwsc),
                "both_correct_n": len(both),
                "both_correct_preserved": sum(int(row["repair_correct"]) for row in both),
                "both_correct_preserve_rate": rate(row["repair_correct"] for row in both),
                "selective_wrong_n": len(s_wrong),
                "selective_wrong_repaired": sum(int(row["repair_correct"]) for row in s_wrong),
                "selective_wrong_repair_rate": rate(row["repair_correct"] for row in s_wrong),
                "selective_correct_n": len(s_correct),
                "selective_correct_broken": sum(int(not row["repair_correct"]) for row in s_correct),
                "selective_correct_break_rate": rate(not row["repair_correct"] for row in s_correct),
                "net_gain_vs_selective": repaired_total - broken_total,
                "avg_posthoc_latency_ms": avg(row["posthoc_latency_ms"] for row in group),
            }
        )
    return out


def build_dataset_quadrant_summary(model_label: str, model_family: str, workload: str, per_example: list[dict[str, Any]]) -> dict[str, Any]:
    unique: dict[str, dict[str, Any]] = {}
    for row in per_example:
        unique.setdefault(row["sample_id"], row)
    values = list(unique.values())
    counts = {quadrant: sum(int(row["quadrant"] == quadrant) for row in values) for quadrant in QUADRANTS}
    return {
        "model_label": model_label,
        "model_family": model_family,
        "workload": workload,
        "num_examples": len(values),
        "baseline_accuracy": rate(row["baseline_correct"] for row in values),
        "selective_accuracy": rate(row["selective_correct"] for row in values),
        **counts,
    }


def write_summary(summary_rows: list[dict[str, Any]], dataset_rows: list[dict[str, Any]]) -> None:
    focus_methods = {"Selective+Simple", "Selective+Delta", "Selective+SelfRepair", "AdaptiveDeltaOrSelfRepair", "AdaptiveSchemaNormalizerOrSelfRepair"}
    focus = [row for row in summary_rows if row["method"] in focus_methods]
    lines = [
        "# E5 Selective-Induced Regression Causal Split",
        "",
        "This artifact stratifies each example by raw Baseline/Selective correctness, then evaluates repair methods inside each stratum.",
        "",
        "## Dataset Quadrants",
        "",
        *markdown_table(dataset_rows),
        "",
        "## Repair Summary",
        "",
        *markdown_table(focus),
        "",
        "## Interpretation Guide",
        "",
        "- `baseline_correct_selective_wrong_n` is the selective-induced regression set.",
        "- `baseline_correct_selective_wrong_repair_rate` measures whether a repair specifically fixes errors introduced by Selective.",
        "- `baseline_wrong_selective_wrong_repair_rate` measures broader recovery when both original methods fail.",
        "- `selective_correct_break_rate` catches methods such as full SelfRepair that damage already-correct Selective outputs.",
        "- `Baseline+Delta` rows are kept in the CSV as a causal control when available, but omitted from the markdown focus table.",
    ]
    (OUT_DIR / "RESULT_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manifest(summary_rows: list[dict[str, Any]], per_example_rows: list[dict[str, Any]]) -> None:
    manifest = {
        "task": "E5 selective-induced regression causal split",
        "num_summary_rows": len(summary_rows),
        "num_per_example_rows": len(per_example_rows),
        "datasets": [
            {
                "model_label": spec["model_label"],
                "model_family": spec["model_family"],
                "source": str(spec["source"]),
                "workloads": spec["workloads"],
            }
            for spec in DATASETS
        ],
        "extra_repair_sources": [
            {
                "model_label": spec["model_label"],
                "model_family": spec["model_family"],
                "workload": spec["workload"],
                "source": str(spec["source"]),
            }
            for spec in EXTRA_REPAIR_SOURCES
        ],
        "files": {
            "summary": str(OUT_DIR / "e5_causal_split_summary.csv"),
            "dataset_quadrants": str(OUT_DIR / "e5_dataset_quadrants.csv"),
            "per_example": str(OUT_DIR / "e5_causal_split_per_example.jsonl"),
            "result_summary": str(OUT_DIR / "RESULT_SUMMARY.md"),
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["(empty)"]
    fields = list(rows[0].keys())
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(format_value(row.get(field)) for field in fields) + " |")
    return lines


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def rate(values: Iterable[Any]) -> float:
    vals = [bool(value) for value in values]
    return sum(vals) / len(vals) if vals else 0.0


def avg(values: Iterable[Any]) -> float:
    vals = [float(value) for value in values if value is not None]
    return statistics.mean(vals) if vals else 0.0


def to_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def dataset_sort_key(workload: str) -> tuple[int, str]:
    order = {"strong_trap_full200": 0, "benign_full200": 1, "CUAD public segment retrieval": 2}
    return (order.get(workload, 99), workload)


if __name__ == "__main__":
    main()
