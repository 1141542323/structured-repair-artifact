# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Build E12-E15 parser/routing/normalizer artifacts from locked outputs.

The script is offline: it reuses existing per-example model outputs and does not
call any model service.  E13/E14/E15 are therefore replay-style diagnostics for
whether schema failures, rather than semantic repair failures, explain the
observed local-repair behavior.
"""

import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import re
import statistics
import time
from typing import Any, Iterable


ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
OUT_DIR = ROOT / "outputs" / "paper_repro_step9_e12_e15"
STEP3_PER_EXAMPLE = ROOT / "outputs" / "paper_repro_step3_posthoc_baselines" / "posthoc_baselines_per_example.jsonl"
STEP7_RUNS = ROOT / "outputs" / "paper_repro_step7_multimodel" / "runs"

FIELDS = ["route", "priority", "owner", "limit"]
MODEL_RUNS = [
    {
        "model_label": "Qwen3-32B",
        "model_family": "Qwen3",
        "run_id": "qwen3-32b",
        "source": STEP3_PER_EXAMPLE,
    },
    {
        "model_label": "Qwen3-8B",
        "model_family": "Qwen3",
        "run_id": "qwen3-8b",
        "source": STEP7_RUNS / "qwen3-8b" / "core_per_example.jsonl",
    },
    {
        "model_label": "Meta-Llama-3.1-8B-Instruct",
        "model_family": "Llama",
        "run_id": "meta-llama-3.1-8b-instruct",
        "source": STEP7_RUNS / "meta-llama-3.1-8b-instruct" / "core_per_example.jsonl",
    },
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = load_all_model_rows()
    parser_per_example, parser_summary, failure_modes = build_parser_success_artifacts(all_rows)
    normalizer_per_example, normalizer_summary = build_schema_normalizer_artifacts(all_rows, parser_per_example)
    adaptive_per_example, adaptive_summary = build_adaptive_routing_artifacts(all_rows, parser_per_example, normalizer_per_example)
    latency_summary = build_latency_controlled_summary(all_rows, normalizer_per_example)

    write_jsonl(OUT_DIR / "e12_parser_per_example.jsonl", parser_per_example)
    write_csv(OUT_DIR / "e12_parser_success_by_model.csv", parser_summary)
    write_csv(OUT_DIR / "e12_failure_modes.csv", failure_modes)
    write_jsonl(OUT_DIR / "e14_schema_normalizer_per_example.jsonl", normalizer_per_example)
    write_csv(OUT_DIR / "e14_schema_normalizer_results.csv", normalizer_summary)
    write_jsonl(OUT_DIR / "e13_adaptive_routing_per_example.jsonl", adaptive_per_example)
    write_csv(OUT_DIR / "e13_adaptive_routing_results.csv", adaptive_summary)
    write_csv(OUT_DIR / "e15_latency_controlled_schema_repair.csv", latency_summary)
    write_summary(parser_summary, failure_modes, normalizer_summary, adaptive_summary, latency_summary)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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


def load_all_model_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in MODEL_RUNS:
        for raw in load_jsonl(Path(spec["source"])):
            method = str(raw.get("method", ""))
            if method not in {
                "Baseline",
                "Selective",
                "Selective+Simple",
                "Selective+Delta",
                "Selective+SelfRepair",
            }:
                continue
            rows.append(
                {
                    "model_label": spec["model_label"],
                    "model_family": spec["model_family"],
                    "run_id": spec["run_id"],
                    "workload": raw.get("workload"),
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


def build_parser_success_artifacts(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if row["method"] != "Selective":
            continue
        pred = str(row.get("pred") or "")
        labelled_fields = parse_labelled_fields(pred)
        normalized = schema_normalize(pred)
        normalized_fields = parse_labelled_fields(normalized["normalized_text"])
        compliance = schema_compliant(pred)
        out.append(
            {
                **model_workload_sample(row),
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
                "normalizer_correct": is_correct(normalized["normalized_text"], row.get("gold")),
                "failure_mode": classify_parser_failure(pred, labelled_fields, compliance, normalized),
            }
        )
    summary: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    for key, group in groupby_keys(out, ["model_label", "model_family", "workload"]).items():
        model_label, model_family, workload = key
        n = len(group)
        summary.append(
            {
                "model_label": model_label,
                "model_family": model_family,
                "workload": workload,
                "selective_accuracy": rate(row["selective_correct"] for row in group),
                "labelled_parseable_rate": rate(row["labelled_parseable"] for row in group),
                "schema_compliance_rate": rate(row["schema_compliant"] for row in group),
                "avg_labelled_field_coverage": avg(row["labelled_field_coverage"] for row in group),
                "normalizer_parseable_rate": rate(row["normalizer_parseable"] for row in group),
                "avg_normalizer_field_coverage": avg(row["normalizer_field_coverage"] for row in group),
                "normalizer_correct_rate": rate(row["normalizer_correct"] for row in group),
                "num_examples": n,
            }
        )
        counts = Counter(str(row["failure_mode"]) for row in group)
        for mode, count in sorted(counts.items()):
            failure_rows.append(
                {
                    "model_label": model_label,
                    "model_family": model_family,
                    "workload": workload,
                    "failure_mode": mode,
                    "count": count,
                    "pct": count / n if n else 0.0,
                    "num_examples": n,
                }
            )
    return out, sort_rows(summary), sort_rows(failure_rows)


def build_schema_normalizer_artifacts(
    rows: list[dict[str, Any]],
    parser_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    parser_by_key = {(r["model_label"], r["workload"], r["sample_id"]): r for r in parser_rows}
    out: list[dict[str, Any]] = []
    selective_rows = [row for row in rows if row["method"] == "Selective"]
    for row in selective_rows:
        started = time.perf_counter()
        normalized = schema_normalize(str(row.get("pred") or ""))
        latency_ms = (time.perf_counter() - started) * 1000.0
        pred = normalized["normalized_text"] if normalized["parseable"] else str(row.get("pred") or "")
        correct = is_correct(pred, row.get("gold"))
        parser_row = parser_by_key[(row["model_label"], row["workload"], row["sample_id"])]
        out.append(
            {
                **model_workload_sample(row),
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
                "labelled_parseable_before": parser_row["labelled_parseable"],
                "normalizer_parseable": normalized["parseable"],
            }
        )
    summary = summarize_method_rows(out, "Selective+SchemaNormalizer")
    return out, summary


def build_adaptive_routing_artifacts(
    rows: list[dict[str, Any]],
    parser_rows: list[dict[str, Any]],
    normalizer_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_key_method = {
        (row["model_label"], row["workload"], row["sample_id"], row["method"]): row
        for row in rows
    }
    parser_by_key = {(r["model_label"], r["workload"], r["sample_id"]): r for r in parser_rows}
    normalizer_by_key = {(r["model_label"], r["workload"], r["sample_id"]): r for r in normalizer_rows}
    out: list[dict[str, Any]] = []
    for row in [item for item in rows if item["method"] == "Selective"]:
        key = (row["model_label"], row["workload"], row["sample_id"])
        parser = parser_by_key[key]
        normalizer = normalizer_by_key[key]
        delta = by_key_method.get((*key, "Selective+Delta"))
        selfrepair = by_key_method.get((*key, "Selective+SelfRepair"))
        if delta is None or selfrepair is None:
            continue

        chosen = delta if parser["labelled_parseable"] else selfrepair
        out.append(adaptive_row(row, chosen, "AdaptiveDeltaOrSelfRepair", "delta" if chosen is delta else "selfrepair", parser))

        if normalizer["normalizer_parseable"]:
            chosen_norm = normalizer
            branch = "schema_normalizer"
        else:
            chosen_norm = selfrepair
            branch = "selfrepair"
        out.append(adaptive_row(row, chosen_norm, "AdaptiveSchemaNormalizerOrSelfRepair", branch, parser))
    summary = summarize_adaptive_rows(out)
    return out, summary


def adaptive_row(source: dict[str, Any], chosen: dict[str, Any], method: str, branch: str, parser: dict[str, Any]) -> dict[str, Any]:
    correct = bool(chosen.get("correct"))
    return {
        **model_workload_sample(source),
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


def build_latency_controlled_summary(
    rows: list[dict[str, Any]],
    normalizer_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row in rows:
        if row["method"] == "Selective+SelfRepair":
            candidates.append({**row, "method": "Selective+SelfRepairFullSecondPass"})
    for row in normalizer_rows:
        candidates.append(row)
    return summarize_latency_rows(candidates)


def parse_labelled_fields(text: Any) -> dict[str, str]:
    raw = str(text or "")
    complete = complete_labelled_assignments(raw)
    if complete:
        return complete[-1]
    fields: dict[str, str] = {}
    patterns = {
        "route": r"\broute\s*=\s*(RT-\d{2}-\d{2})\b",
        "priority": r"\bpriority\s*=\s*(green|amber|red)\b",
        "owner": r"\bowner\s*=\s*([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)+)",
        "limit": r"\blimit\s*=\s*([0-9]+(?:\.[0-9]+)?%)",
    }
    for field, pattern in patterns.items():
        matches = list(re.finditer(pattern, raw, flags=re.IGNORECASE))
        if matches:
            value = clean_value(matches[-1].group(1))
            if value and "<" not in value and ">" not in value:
                fields[field] = value
    return fields


def complete_labelled_assignments(text: str) -> list[dict[str, str]]:
    pattern = re.compile(
        r"\broute\s*=\s*(RT-\d{2}-\d{2})\b\s*;\s*"
        r"priority\s*=\s*(green|amber|red)\b\s*;\s*"
        r"owner\s*=\s*([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)+?)\s*;\s*"
        r"limit\s*=\s*([0-9]+(?:\.[0-9]+)?%)",
        flags=re.IGNORECASE,
    )
    out: list[dict[str, str]] = []
    for match in pattern.finditer(text):
        out.append(
            {
                "route": clean_value(match.group(1)),
                "priority": clean_value(match.group(2)).lower(),
                "owner": clean_value(match.group(3)),
                "limit": clean_value(match.group(4)),
            }
        )
    return out


def schema_compliant(text: Any) -> bool:
    raw = str(text or "").strip()
    return bool(
        re.fullmatch(
            r"route\s*=\s*RT-\d{2}-\d{2}\s*;\s*"
            r"priority\s*=\s*(?:green|amber|red)\s*;\s*"
            r"owner\s*=\s*[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)+\s*;\s*"
            r"limit\s*=\s*[0-9]+(?:\.[0-9]+)?%\.?",
            raw,
            flags=re.IGNORECASE,
        )
    )


def schema_normalize(text: Any) -> dict[str, Any]:
    raw = str(text or "").strip()
    fields = parse_labelled_fields(raw)
    if len(fields) == len(FIELDS):
        return {"parseable": True, "format": "labelled", "normalized_text": format_fields(fields)}

    comma = re.search(
        r"\b(RT-\d{2}-\d{2})\b\s*,\s*(green|amber|red)\s*,\s*([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)+)\s*,\s*([0-9]+(?:\.[0-9]+)?%)",
        raw,
        flags=re.IGNORECASE,
    )
    if comma:
        return {
            "parseable": True,
            "format": "comma_tuple",
            "normalized_text": format_fields(
                {
                    "route": comma.group(1),
                    "priority": comma.group(2).lower(),
                    "owner": comma.group(3),
                    "limit": comma.group(4),
                }
            ),
        }

    route = last_match(raw, r"\broute(?:\s+code)?\s+(?:is|=)\s+(RT-\d{2}-\d{2})\b")
    priority = last_match(raw, r"\bpriority(?:\s+band)?\s+(?:is|=)\s+(green|amber|red)\b")
    owner = last_match(raw, r"\b(?:escalation\s+)?owner\s+(?:is|=)\s+([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)+)")
    if owner:
        owner = re.split(r"\s+(?:and|with|for|from)\b", owner)[0].strip()
    limit = last_match(raw, r"\b(?:variance\s+)?limit\s+(?:is|=)\s+([0-9]+(?:\.[0-9]+)?%)")
    prose_fields = {
        "route": route,
        "priority": priority.lower() if priority else None,
        "owner": owner,
        "limit": limit,
    }
    if all(prose_fields.values()):
        return {
            "parseable": True,
            "format": "prose_sentence",
            "normalized_text": format_fields({k: str(v) for k, v in prose_fields.items() if v is not None}),
        }

    return {"parseable": False, "format": "unparsed", "normalized_text": ""}


def last_match(text: str, pattern: str) -> str | None:
    matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
    if not matches:
        return None
    return clean_value(matches[-1].group(1))


def classify_parser_failure(
    text: str,
    labelled_fields: dict[str, str],
    compliance: bool,
    normalized: dict[str, Any],
) -> str:
    if not text.strip():
        return "empty_output"
    if compliance:
        return "schema_compliant"
    if len(labelled_fields) == len(FIELDS):
        return "labelled_but_extra_tail"
    if normalized["parseable"]:
        return f"surface_format_{normalized['format']}"
    if labelled_fields:
        return "partial_labelled_fields"
    if re.search(r"\bRT-\d{2}-\d{2}\b", text) or re.search(r"\b[0-9]+(?:\.[0-9]+)?%", text):
        return "unlabelled_values_present"
    return "no_structured_values"


def format_fields(fields: dict[str, str]) -> str:
    return "; ".join(f"{field}={clean_value(fields.get(field, ''))}" for field in FIELDS)


def clean_value(value: Any) -> str:
    text = str(value or "").strip().strip("` ")
    text = re.sub(r"\s+", " ", text)
    text = text.rstrip(".。,:;|# ")
    return text


def is_correct(pred: Any, gold: Any) -> bool:
    pred_fields = parse_labelled_fields(pred)
    gold_fields = parse_labelled_fields(gold)
    if len(pred_fields) != len(FIELDS) or len(gold_fields) != len(FIELDS):
        return False
    return all(norm(pred_fields[field]) == norm(gold_fields[field]) for field in FIELDS)


def norm(value: Any) -> str:
    return clean_value(value).lower().replace("％", "%")


def model_workload_sample(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_label": row["model_label"],
        "model_family": row["model_family"],
        "run_id": row["run_id"],
        "workload": row["workload"],
        "sample_id": row["sample_id"],
    }


def summarize_method_rows(rows: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key, group in groupby_keys(rows, ["model_label", "model_family", "workload"]).items():
        model_label, model_family, workload = key
        out.append(
            {
                "model_label": model_label,
                "model_family": model_family,
                "workload": workload,
                "method": method,
                "accuracy": rate(row["correct"] for row in group),
                "repaired": sum(int(bool(row["repaired"])) for row in group),
                "broken": sum(int(bool(row["broken"])) for row in group),
                "fallback": sum(int(bool(row["fallback"])) for row in group),
                "avg_posthoc_latency_ms": avg(row["posthoc_latency_ms"] for row in group),
                "num_examples": len(group),
            }
        )
    return sort_rows(out)


def summarize_adaptive_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key, group in groupby_keys(rows, ["model_label", "model_family", "workload", "method"]).items():
        model_label, model_family, workload, method = key
        branches = Counter(str(row["branch"]) for row in group)
        out.append(
            {
                "model_label": model_label,
                "model_family": model_family,
                "workload": workload,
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
    return sort_rows(out)


def summarize_latency_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key, group in groupby_keys(rows, ["model_label", "model_family", "workload", "method"]).items():
        model_label, model_family, workload, method = key
        latencies = [float(row.get("posthoc_latency_ms") or 0.0) for row in group]
        out.append(
            {
                "model_label": model_label,
                "model_family": model_family,
                "workload": workload,
                "method": method,
                "accuracy": rate(row["correct"] for row in group),
                "avg_posthoc_latency_ms": statistics.mean(latencies) if latencies else 0.0,
                "median_posthoc_latency_ms": statistics.median(latencies) if latencies else 0.0,
                "p95_posthoc_latency_ms": percentile(latencies, 0.95),
                "num_examples": len(group),
                "notes": "schema-only finite-state normalizer" if method == "Selective+SchemaNormalizer" else "full same-service second pass",
            }
        )
    return sort_rows(out)


def groupby_keys(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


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


def sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (str(row.get("model_label")), str(row.get("workload")), str(row.get("method", "")), str(row.get("failure_mode", ""))))


def write_summary(
    parser_summary: list[dict[str, Any]],
    failure_modes: list[dict[str, Any]],
    normalizer_summary: list[dict[str, Any]],
    adaptive_summary: list[dict[str, Any]],
    latency_summary: list[dict[str, Any]],
) -> None:
    lines = [
        "# E12-E15 Artifact Summary",
        "",
        "Generated offline from locked step3 and step7 per-example outputs.",
        "",
        "## E12 Parser Success Rate",
        "",
        *markdown_table(parser_summary),
        "",
        "## E12 Failure Modes",
        "",
        *markdown_table([row for row in failure_modes if row["count"] > 0]),
        "",
        "## E14 Schema Normalizer",
        "",
        *markdown_table(normalizer_summary),
        "",
        "## E13 Adaptive Routing",
        "",
        *markdown_table(adaptive_summary),
        "",
        "## E15 Latency-Controlled Schema Repair",
        "",
        *markdown_table(latency_summary),
        "",
        "Notes:",
        "- `Selective+SchemaNormalizer` is a deterministic regex/finite-state pass; it does not call a model.",
        "- `AdaptiveDeltaOrSelfRepair` routes labelled parseable outputs to the existing Delta replay and parser failures to existing SelfRepair outputs.",
        "- `AdaptiveSchemaNormalizerOrSelfRepair` routes normalizer-parseable outputs to the schema-only normalized answer and falls back to existing SelfRepair otherwise.",
        "- This is a replay diagnostic over locked outputs, not a new online service run.",
    ]
    (OUT_DIR / "RESULT_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["(empty)"]
    fields = list(rows[0].keys())
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join(["---"] * len(fields)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(format_value(row.get(field)) for field in fields) + " |")
    return lines


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


if __name__ == "__main__":
    main()
