# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Summarize local delta postprocess latency over online selective outputs."""

# Standard
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Optional


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Local
from delta_model_infer import DeltaModelInference  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--paired-output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    """Measure delta postprocess overhead and export paper-ready tables."""

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_rows = _load_jsonl(args.input)
    source_summary = json.loads(
        (args.paired_output_dir / "summary.json").read_text(encoding="utf-8")
    )
    selective_records = [
        record
        for record in _load_jsonl(args.paired_output_dir / "records.jsonl")
        if record.get("mode") == "selective" and record.get("ok") is True
    ]
    reference_by_cluster = _reference_by_cluster(input_rows)
    by_request_id = {str(row["request_id"]): row for row in input_rows}
    runner = DeltaModelInference.from_checkpoint(args.checkpoint, device=args.device)

    latencies = []
    for record in selective_records:
        target = by_request_id[str(record["request_id"])]
        reference = reference_by_cluster[int(record["cluster_id"])]
        started = time.perf_counter()
        runner.predict(
            reference_prompt=str(reference.get("prompt", "")),
            target_prompt=str(target.get("prompt", "")),
            selective_output=str(
                record.get("selective_text") or record.get("output_text") or ""
            ),
            reusable_spans=[],
            recompute_spans=[],
            planner_metadata={
                "planner_ms": record.get("planner_ms"),
                "reusable_spans_count": record.get("reusable_spans_count"),
                "recompute_spans_count": record.get("recompute_spans_count"),
                "covered_prefix_tokens": record.get("covered_prefix_tokens"),
            },
            reference_answer=reference.get("gold_answer") or reference.get("answer"),
        )
        latencies.append((time.perf_counter() - started) * 1000.0)

    table = _latency_table(source_summary, latencies)
    summary = {
        "input": str(args.input),
        "paired_output_dir": str(args.paired_output_dir),
        "checkpoint": str(args.checkpoint),
        "device": args.device,
        "num_samples": len(latencies),
        "avg_delta_postprocess_ms": _mean(latencies),
        "median_delta_postprocess_ms": _median(latencies),
        "p95_delta_postprocess_ms": _percentile(latencies, 0.95),
        "delta_latency_overhead_table": table,
        "note": (
            "Measures local delta scorer postprocess over fixed online selective "
            "outputs. Planner cost is excluded because it is already part of the "
            "selective request path."
        ),
    }
    (args.output_dir / "delta_latency_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_csv(args.output_dir / "delta_latency_overhead_table.csv", table)
    (args.output_dir / "delta_latency_overhead_table.md").write_text(
        _markdown_table(table),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _reference_by_cluster(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        cluster_id = int(row.get("metadata", {}).get("cluster_id", 0))
        grouped.setdefault(cluster_id, []).append(row)
    return {
        cluster_id: sorted(group, key=lambda row: row["metadata"]["variant_id"])[0]
        for cluster_id, group in grouped.items()
    }


def _latency_table(
    source_summary: dict[str, Any],
    latencies: list[float],
) -> list[dict[str, Any]]:
    baseline_ttft = source_summary.get("avg_baseline_ttft_ms")
    selective_ttft = source_summary.get("avg_selective_ttft_ms")
    avg_delta = _mean(latencies)
    selective_plus_delta = (
        None
        if selective_ttft is None or avg_delta is None
        else float(selective_ttft) + float(avg_delta)
    )
    return [
        {
            "setting_name": "baseline",
            "avg_baseline_ttft_ms": baseline_ttft,
            "avg_selective_ttft_ms": None,
            "avg_selective_plus_delta_ttft_ms": None,
            "avg_delta_postprocess_ms": None,
            "median_delta_postprocess_ms": None,
            "p95_delta_postprocess_ms": None,
            "avg_selective_plus_delta_ttft_plus_delta_ms": None,
            "ttft_speedup_baseline_over_selective": None,
            "ttft_speedup_baseline_over_selective_plus_delta": None,
        },
        {
            "setting_name": "selective",
            "avg_baseline_ttft_ms": baseline_ttft,
            "avg_selective_ttft_ms": selective_ttft,
            "avg_selective_plus_delta_ttft_ms": None,
            "avg_delta_postprocess_ms": None,
            "median_delta_postprocess_ms": None,
            "p95_delta_postprocess_ms": None,
            "avg_selective_plus_delta_ttft_plus_delta_ms": None,
            "ttft_speedup_baseline_over_selective": _safe_speedup(
                baseline_ttft,
                selective_ttft,
            ),
            "ttft_speedup_baseline_over_selective_plus_delta": None,
        },
        {
            "setting_name": "selective_plus_delta_joint_best",
            "avg_baseline_ttft_ms": baseline_ttft,
            "avg_selective_ttft_ms": selective_ttft,
            "avg_selective_plus_delta_ttft_ms": selective_ttft,
            "avg_delta_postprocess_ms": avg_delta,
            "median_delta_postprocess_ms": _median(latencies),
            "p95_delta_postprocess_ms": _percentile(latencies, 0.95),
            "avg_selective_plus_delta_ttft_plus_delta_ms": selective_plus_delta,
            "ttft_speedup_baseline_over_selective": _safe_speedup(
                baseline_ttft,
                selective_ttft,
            ),
            "ttft_speedup_baseline_over_selective_plus_delta": _safe_speedup(
                baseline_ttft,
                selective_plus_delta,
            ),
        },
    ]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _mean(values: list[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _median(values: list[float]) -> Optional[float]:
    if not values:
        return None
    return float(statistics.median(values))


def _percentile(values: list[float], quantile: float) -> Optional[float]:
    if not values:
        return None
    sorted_values = sorted(values)
    index = min(
        len(sorted_values) - 1,
        max(0, int(round((len(sorted_values) - 1) * quantile))),
    )
    return sorted_values[index]


def _safe_speedup(
    numerator: Optional[float],
    denominator: Optional[float],
) -> Optional[float]:
    if numerator is None or denominator is None or float(denominator) <= 0.0:
        return None
    return float(numerator) / float(denominator)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = list(rows[0].keys()) if rows else []
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_format_cell(row.get(key)) for key in headers) + " |")
    return "\n".join(lines) + "\n"


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


if __name__ == "__main__":
    main()
