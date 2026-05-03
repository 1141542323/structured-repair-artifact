# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Build Task 2.2 Qwen3-14B benign boundary diagnostics.

This is an offline replay over the locked Qwen3-14B core per-example outputs.
It asks whether the benign Selective regression is a surface-format issue,
whether a deterministic schema normalizer can recover it, and whether a
parser-gated adaptive router avoids SelfRepair breaking already-correct rows.
"""

import csv
import json
import os
from collections import Counter
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Iterable


ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from outputs.paper_repro_step9_e12_e15 import build_e12_e15_artifacts as e12  # noqa: E402


OUT_DIR = ROOT / "outputs" / "paper_repro_task22_qwen3_14b_benign_boundary"
SOURCE_PATH = ROOT / "outputs" / "paper_repro_step7_multimodel" / "runs" / "qwen3-14b" / "core_per_example.jsonl"
MODEL_LABEL = "Qwen3-14B"
MODEL_FAMILY = "Qwen3"
WORKLOAD = "benign_full200"
FIELDS = ["route", "priority", "owner", "limit"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    source_summary = summarize_source_methods(rows)
    parser_rows, parser_summary, failure_modes = build_parser_artifacts(rows)
    normalizer_rows, normalizer_summary = build_normalizer_artifacts(rows, parser_rows)
    adaptive_rows, adaptive_summary = build_adaptive_artifacts(rows, parser_rows, normalizer_rows)
    latency_summary = build_latency_summary(rows, normalizer_rows)

    write_csv(OUT_DIR / "source_method_results.csv", source_summary)
    write_jsonl(OUT_DIR / "parser_per_example.jsonl", parser_rows)
    write_csv(OUT_DIR / "parser_success.csv", parser_summary)
    write_csv(OUT_DIR / "failure_modes.csv", failure_modes)
    write_jsonl(OUT_DIR / "schema_normalizer_per_example.jsonl", normalizer_rows)
    write_csv(OUT_DIR / "schema_normalizer_results.csv", normalizer_summary)
    write_jsonl(OUT_DIR / "adaptive_router_per_example.jsonl", adaptive_rows)
    write_csv(OUT_DIR / "adaptive_router_results.csv", adaptive_summary)
    write_csv(OUT_DIR / "latency_controlled_schema_repair.csv", latency_summary)
    write_summary(source_summary, parser_summary, failure_modes, normalizer_summary, adaptive_summary, latency_summary)
    write_manifest(rows, parser_rows, normalizer_rows, adaptive_rows)


def load_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in load_jsonl(SOURCE_PATH):
        if raw.get("run_id") != "qwen3-14b" or raw.get("workload") != WORKLOAD:
            continue
        method = str(raw.get("method"))
        if method not in {"Baseline", "Selective", "Selective+Simple", "Selective+Delta", "Selective+SelfRepair"}:
            continue
        rows.append(
            {
                "model_label": MODEL_LABEL,
                "model_family": MODEL_FAMILY,
                "workload": WORKLOAD,
                "method": method,
                "sample_id": raw.get("sample_id"),
                "gold": raw.get("gold"),
                "pred": raw.get("pred"),
                "correct": bool(raw.get("correct")),
                "repaired": bool(raw.get("repaired")),
                "broken": bool(raw.get("broken")),
                "fallback": bool(raw.get("fallback")),
                "posthoc_latency_ms": to_float(raw.get("posthoc_latency_ms")) or 0.0,
                "target_trap_types": raw.get("target_trap_types") or [],
                "coupled_field_pattern": raw.get("coupled_field_pattern"),
            }
        )
    return rows


def build_parser_artifacts(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if row["method"] != "Selective":
            continue
        pred = str(row.get("pred") or "")
        labelled_fields = e12.parse_labelled_fields(pred)
        normalized = e12.schema_normalize(pred)
        normalized_fields = e12.parse_labelled_fields(normalized["normalized_text"])
        compliance = e12.schema_compliant(pred)
        out.append(
            {
                **base_keys(row),
                "gold": row.get("gold"),
                "pred": pred,
                "selective_correct": bool(row.get("correct")),
                "labelled_parseable": len(labelled_fields) == len(FIELDS),
                "labelled_field_coverage": len(labelled_fields) / len(FIELDS),
                "schema_compliant": compliance,
                "normalizer_parseable": normalized["parseable"],
                "normalizer_field_coverage": len(normalized_fields) / len(FIELDS),
                "normalizer_format": normalized["format"],
                "normalizer_output": normalized["normalized_text"],
                "normalizer_correct": e12.is_correct(normalized["normalized_text"], row.get("gold")),
                "failure_mode": e12.classify_parser_failure(pred, labelled_fields, compliance, normalized),
            }
        )
    summary = [
        {
            "model_label": MODEL_LABEL,
            "model_family": MODEL_FAMILY,
            "workload": WORKLOAD,
            "selective_accuracy": rate(row["selective_correct"] for row in out),
            "labelled_parseable_rate": rate(row["labelled_parseable"] for row in out),
            "schema_compliance_rate": rate(row["schema_compliant"] for row in out),
            "avg_labelled_field_coverage": avg(row["labelled_field_coverage"] for row in out),
            "normalizer_parseable_rate": rate(row["normalizer_parseable"] for row in out),
            "avg_normalizer_field_coverage": avg(row["normalizer_field_coverage"] for row in out),
            "normalizer_correct_rate": rate(row["normalizer_correct"] for row in out),
            "num_examples": len(out),
        }
    ]
    counts = Counter(str(row["failure_mode"]) for row in out)
    failure_rows = [
        {
            "model_label": MODEL_LABEL,
            "model_family": MODEL_FAMILY,
            "workload": WORKLOAD,
            "failure_mode": mode,
            "count": count,
            "pct": count / len(out) if out else 0.0,
            "num_examples": len(out),
        }
        for mode, count in sorted(counts.items())
    ]
    return out, summary, failure_rows


def build_normalizer_artifacts(rows: list[dict[str, Any]], parser_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    parser_by_key = {row["sample_id"]: row for row in parser_rows}
    out: list[dict[str, Any]] = []
    for row in rows:
        if row["method"] != "Selective":
            continue
        started = time.perf_counter()
        normalized = e12.schema_normalize(str(row.get("pred") or ""))
        latency_ms = (time.perf_counter() - started) * 1000.0
        pred = normalized["normalized_text"] if normalized["parseable"] else str(row.get("pred") or "")
        correct = e12.is_correct(pred, row.get("gold"))
        parser = parser_by_key[row["sample_id"]]
        out.append(
            {
                **base_keys(row),
                "method": "Selective+SchemaNormalizer",
                "gold": row.get("gold"),
                "source_pred": row.get("pred"),
                "pred": pred,
                "correct": correct,
                "repaired": bool((not row["correct"]) and correct),
                "broken": bool(row["correct"] and not correct),
                "fallback": not bool(normalized["parseable"]),
                "posthoc_latency_ms": latency_ms,
                "normalizer_format": normalized["format"],
                "labelled_parseable_before": parser["labelled_parseable"],
                "normalizer_parseable": normalized["parseable"],
            }
        )
    return out, summarize_method_rows(out, "Selective+SchemaNormalizer")


def build_adaptive_artifacts(
    rows: list[dict[str, Any]],
    parser_rows: list[dict[str, Any]],
    normalizer_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_key_method = {(row["sample_id"], row["method"]): row for row in rows}
    parser_by_key = {row["sample_id"]: row for row in parser_rows}
    normalizer_by_key = {row["sample_id"]: row for row in normalizer_rows}
    out: list[dict[str, Any]] = []
    for source in rows:
        if source["method"] != "Selective":
            continue
        key = source["sample_id"]
        parser = parser_by_key[key]
        normalizer = normalizer_by_key[key]
        delta = by_key_method[(key, "Selective+Delta")]
        selfrepair = by_key_method[(key, "Selective+SelfRepair")]

        chosen_delta = delta if parser["labelled_parseable"] else selfrepair
        out.append(adaptive_row(source, chosen_delta, "AdaptiveDeltaOrSelfRepair", "delta" if chosen_delta is delta else "selfrepair", parser))

        chosen_norm = normalizer if normalizer["normalizer_parseable"] else selfrepair
        out.append(
            adaptive_row(
                source,
                chosen_norm,
                "AdaptiveSchemaNormalizerOrSelfRepair",
                "schema_normalizer" if chosen_norm is normalizer else "selfrepair",
                parser,
            )
        )
    return out, summarize_adaptive_rows(out)


def adaptive_row(source: dict[str, Any], chosen: dict[str, Any], method: str, branch: str, parser: dict[str, Any]) -> dict[str, Any]:
    correct = bool(chosen.get("correct"))
    return {
        **base_keys(source),
        "method": method,
        "branch": branch,
        "gold": source.get("gold"),
        "source_selective_pred": source.get("pred"),
        "pred": chosen.get("pred"),
        "correct": correct,
        "repaired": bool((not source["correct"]) and correct),
        "broken": bool(source["correct"] and not correct),
        "fallback": branch == "selfrepair",
        "posthoc_latency_ms": to_float(chosen.get("posthoc_latency_ms")) or 0.0,
        "labelled_parseable": parser["labelled_parseable"],
        "schema_compliant": parser["schema_compliant"],
        "normalizer_parseable": parser["normalizer_parseable"],
    }


def build_latency_summary(rows: list[dict[str, Any]], normalizer_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row in rows:
        if row["method"] == "Selective+SelfRepair":
            candidates.append({**row, "method": "Selective+SelfRepairFullSecondPass"})
    candidates.extend(normalizer_rows)
    return summarize_latency_rows(candidates)


def summarize_source_methods(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for method in ["Baseline", "Selective", "Selective+Simple", "Selective+Delta", "Selective+SelfRepair"]:
        group = [row for row in rows if row["method"] == method]
        out.append(
            {
                "model_label": MODEL_LABEL,
                "model_family": MODEL_FAMILY,
                "workload": WORKLOAD,
                "method": method,
                "accuracy": rate(row["correct"] for row in group),
                "repaired": sum(int(bool(row["repaired"])) for row in group),
                "broken": sum(int(bool(row["broken"])) for row in group),
                "fallback": sum(int(bool(row["fallback"])) for row in group),
                "avg_posthoc_latency_ms": avg(row["posthoc_latency_ms"] for row in group),
                "num_examples": len(group),
            }
        )
    return out


def summarize_method_rows(rows: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    return [
        {
            "model_label": MODEL_LABEL,
            "model_family": MODEL_FAMILY,
            "workload": WORKLOAD,
            "method": method,
            "accuracy": rate(row["correct"] for row in rows),
            "repaired": sum(int(bool(row["repaired"])) for row in rows),
            "broken": sum(int(bool(row["broken"])) for row in rows),
            "fallback": sum(int(bool(row["fallback"])) for row in rows),
            "avg_posthoc_latency_ms": avg(row["posthoc_latency_ms"] for row in rows),
            "num_examples": len(rows),
        }
    ]


def summarize_adaptive_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for method in ["AdaptiveDeltaOrSelfRepair", "AdaptiveSchemaNormalizerOrSelfRepair"]:
        group = [row for row in rows if row["method"] == method]
        branches = Counter(str(row["branch"]) for row in group)
        out.append(
            {
                "model_label": MODEL_LABEL,
                "model_family": MODEL_FAMILY,
                "workload": WORKLOAD,
                "method": method,
                "accuracy": rate(row["correct"] for row in group),
                "repaired": sum(int(bool(row["repaired"])) for row in group),
                "broken": sum(int(bool(row["broken"])) for row in group),
                "fallback_to_selfrepair": branches.get("selfrepair", 0),
                "local_or_normalizer_branch": len(group) - branches.get("selfrepair", 0),
                "avg_posthoc_latency_ms": avg(row["posthoc_latency_ms"] for row in group),
                "num_examples": len(group),
            }
        )
    return out


def summarize_latency_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for method in ["Selective+SchemaNormalizer", "Selective+SelfRepairFullSecondPass"]:
        group = [row for row in rows if row["method"] == method]
        latencies = [float(row.get("posthoc_latency_ms") or 0.0) for row in group]
        out.append(
            {
                "model_label": MODEL_LABEL,
                "model_family": MODEL_FAMILY,
                "workload": WORKLOAD,
                "method": method,
                "accuracy": rate(row["correct"] for row in group),
                "avg_posthoc_latency_ms": statistics.mean(latencies) if latencies else 0.0,
                "median_posthoc_latency_ms": statistics.median(latencies) if latencies else 0.0,
                "p95_posthoc_latency_ms": percentile(latencies, 0.95),
                "num_examples": len(group),
                "notes": "schema-only finite-state normalizer" if method == "Selective+SchemaNormalizer" else "full same-service second pass",
            }
        )
    return out


def write_summary(
    source_summary: list[dict[str, Any]],
    parser_summary: list[dict[str, Any]],
    failure_modes: list[dict[str, Any]],
    normalizer_summary: list[dict[str, Any]],
    adaptive_summary: list[dict[str, Any]],
    latency_summary: list[dict[str, Any]],
) -> None:
    lines = [
        "# Task 2.2 Qwen3-14B Benign Boundary Summary",
        "",
        "Generated offline from locked Qwen3-14B `benign_full200` per-example outputs.",
        "",
        "## Source Methods",
        "",
        *markdown_table(source_summary),
        "",
        "## Parser Success",
        "",
        *markdown_table(parser_summary),
        "",
        "## Failure Modes",
        "",
        *markdown_table(failure_modes),
        "",
        "## Schema Normalizer",
        "",
        *markdown_table(normalizer_summary),
        "",
        "## Adaptive Router",
        "",
        *markdown_table(adaptive_summary),
        "",
        "## Latency-Controlled Schema Repair",
        "",
        *markdown_table(latency_summary),
        "",
        "Notes:",
        "- Selective benign failures are mostly unparseable field-source descriptions rather than wrong structured values.",
        "- Full SelfRepair repairs those unparseable rows but breaks many already-correct rows.",
        "- Parser-gated adaptive routing applies SelfRepair only to parser failures and keeps local/normalized outputs for parseable rows.",
    ]
    (OUT_DIR / "RESULT_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manifest(rows: list[dict[str, Any]], parser_rows: list[dict[str, Any]], normalizer_rows: list[dict[str, Any]], adaptive_rows: list[dict[str, Any]]) -> None:
    manifest = {
        "task": "Task 2.2 Qwen3-14B benign boundary",
        "source_path": str(SOURCE_PATH),
        "model_label": MODEL_LABEL,
        "workload": WORKLOAD,
        "num_source_rows": len(rows),
        "num_selective_parser_rows": len(parser_rows),
        "num_normalizer_rows": len(normalizer_rows),
        "num_adaptive_rows": len(adaptive_rows),
        "files": {
            "source_method_results": str(OUT_DIR / "source_method_results.csv"),
            "parser_success": str(OUT_DIR / "parser_success.csv"),
            "failure_modes": str(OUT_DIR / "failure_modes.csv"),
            "schema_normalizer_results": str(OUT_DIR / "schema_normalizer_results.csv"),
            "adaptive_router_results": str(OUT_DIR / "adaptive_router_results.csv"),
            "latency_controlled_schema_repair": str(OUT_DIR / "latency_controlled_schema_repair.csv"),
            "summary": str(OUT_DIR / "RESULT_SUMMARY.md"),
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def base_keys(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_label": row["model_label"],
        "model_family": row["model_family"],
        "workload": row["workload"],
        "sample_id": row["sample_id"],
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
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


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    index = min(len(values) - 1, max(0, int(round((len(values) - 1) * q))))
    return values[index]


def to_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    main()
