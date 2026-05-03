# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Build E6 runtime reuse accounting artifacts from locked service records."""

import csv
import json
import os
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable


ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
OUT_DIR = ROOT / "outputs" / "paper_repro_task24_e6_runtime_accounting"

RUNS = [
    {
        "model_label": "Qwen3-32B",
        "model_family": "Qwen3",
        "workload": "strong_trap_full200",
        "records": ROOT / "outputs" / "paper_repro_step1" / "strong_trap_full200_online_delta_hook_locked" / "records.jsonl",
    },
    {
        "model_label": "Qwen3-32B",
        "model_family": "Qwen3",
        "workload": "benign_full200",
        "records": ROOT / "outputs" / "paper_repro_step1" / "benign_full200_online_delta_hook_locked" / "records.jsonl",
    },
    {
        "model_label": "Qwen3-32B",
        "model_family": "Qwen3",
        "workload": "CUAD public segment retrieval",
        "records": ROOT / "outputs" / "paper_repro_step6_public_benchmarks" / "cuad_results" / "paired_online_locked" / "records.jsonl",
    },
    {
        "model_label": "Qwen3-14B",
        "model_family": "Qwen3",
        "workload": "strong_trap_full200",
        "records": ROOT / "outputs" / "paper_repro_step7_multimodel" / "runs" / "qwen3-14b" / "strong_trap_full200" / "service_eval" / "records.jsonl",
    },
    {
        "model_label": "Qwen3-14B",
        "model_family": "Qwen3",
        "workload": "benign_full200",
        "records": ROOT / "outputs" / "paper_repro_step7_multimodel" / "runs" / "qwen3-14b" / "benign_full200" / "service_eval" / "records.jsonl",
    },
    {
        "model_label": "Qwen3-14B",
        "model_family": "Qwen3",
        "workload": "CUAD public segment retrieval",
        "records": ROOT / "outputs" / "paper_repro_step11_qwen3_14b" / "cuad" / "paired_online_qwen3_14b" / "records.jsonl",
    },
    {
        "model_label": "Qwen3-8B",
        "model_family": "Qwen3",
        "workload": "strong_trap_full200",
        "records": ROOT / "outputs" / "paper_repro_step7_multimodel" / "runs" / "qwen3-8b" / "strong_trap_full200" / "service_eval" / "records.jsonl",
    },
    {
        "model_label": "Qwen3-8B",
        "model_family": "Qwen3",
        "workload": "benign_full200",
        "records": ROOT / "outputs" / "paper_repro_step7_multimodel" / "runs" / "qwen3-8b" / "benign_full200" / "service_eval" / "records.jsonl",
    },
    {
        "model_label": "Qwen3-8B",
        "model_family": "Qwen3",
        "workload": "CUAD public segment retrieval",
        "records": ROOT / "outputs" / "paper_repro_step13_qwen3_8b_cuad" / "paired_online_qwen3_8b" / "records.jsonl",
    },
    {
        "model_label": "Meta-Llama-3.1-8B-Instruct",
        "model_family": "Llama",
        "workload": "strong_trap_full200",
        "records": ROOT / "outputs" / "paper_repro_step7_multimodel" / "runs" / "meta-llama-3.1-8b-instruct" / "strong_trap_full200" / "service_eval" / "records.jsonl",
    },
    {
        "model_label": "Meta-Llama-3.1-8B-Instruct",
        "model_family": "Llama",
        "workload": "benign_full200",
        "records": ROOT / "outputs" / "paper_repro_step7_multimodel" / "runs" / "meta-llama-3.1-8b-instruct" / "benign_full200" / "service_eval" / "records.jsonl",
    },
    {
        "model_label": "Meta-Llama-3.1-8B-Instruct",
        "model_family": "Llama",
        "workload": "CUAD public segment retrieval",
        "records": ROOT / "outputs" / "paper_repro_step12_llama_cuad" / "paired_online_llama8b" / "records.jsonl",
    },
]

SUMMARY_FIELDS = [
    "model_label",
    "model_family",
    "workload",
    "num_pairs",
    "avg_reference_tokens",
    "avg_target_tokens",
    "avg_reused_tokens",
    "avg_recomputed_tokens_inferred",
    "avg_reuse_ratio",
    "avg_recompute_ratio_inferred",
    "avg_reusable_spans",
    "avg_recompute_spans",
    "avg_reused_window_tokens",
    "avg_baseline_ttft_ms",
    "avg_selective_ttft_ms",
    "ttft_speedup_baseline_over_selective",
    "avg_baseline_total_ms",
    "avg_selective_total_ms",
    "total_speedup_baseline_over_selective",
    "avg_selective_planner_ms",
    "avg_selective_request_config_build_ms",
    "avg_baseline_response_open_ms",
    "avg_selective_response_open_ms",
    "avg_baseline_prefill_to_first_token_ms",
    "avg_selective_prefill_to_first_token_ms",
    "avg_baseline_decode_after_first_token_ms",
    "avg_selective_decode_after_first_token_ms",
    "selective_accuracy",
    "baseline_accuracy",
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_example: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    scatter_rows: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []

    for spec in RUNS:
        if not Path(spec["records"]).exists():
            missing.append({"model_label": spec["model_label"], "workload": spec["workload"], "records": str(spec["records"])})
            continue
        paired = build_paired_rows(spec)
        per_example.extend(paired)
        summary_rows.append(summarize_run(spec, paired))
        scatter_rows.extend(build_scatter_rows(paired))

    summary_rows.sort(key=lambda row: (row["model_label"], dataset_sort_key(row["workload"])))
    per_example.sort(key=lambda row: (row["model_label"], dataset_sort_key(row["workload"]), row["sample_id"], row["mode"]))
    scatter_rows.sort(key=lambda row: (row["model_label"], dataset_sort_key(row["workload"]), row["sample_id"]))

    write_jsonl(OUT_DIR / "runtime_accounting_per_example.jsonl", per_example)
    write_csv(OUT_DIR / "runtime_accounting_summary.csv", summary_rows, SUMMARY_FIELDS)
    write_csv(OUT_DIR / "runtime_ttft_vs_reuse_scatter.csv", scatter_rows)
    write_csv(OUT_DIR / "missing_runtime_sources.csv", missing)
    plot_scatter(scatter_rows, OUT_DIR / "runtime_ttft_vs_reuse_scatter.png")
    write_summary(summary_rows, missing)
    write_manifest(summary_rows, per_example, scatter_rows, missing)


def build_paired_rows(spec: dict[str, Any]) -> list[dict[str, Any]]:
    raw_rows = load_jsonl(Path(spec["records"]))
    by_sample_mode: dict[tuple[str, str], dict[str, Any]] = {}
    for row in raw_rows:
        mode = str(row.get("mode") or row.get("method") or "")
        if mode not in {"baseline", "selective"}:
            continue
        sample_id = str(row.get("pair_id") or row.get("request_id"))
        by_sample_mode[(sample_id, mode)] = row

    sample_ids = sorted({sample for sample, mode in by_sample_mode if (sample, "baseline") in by_sample_mode and (sample, "selective") in by_sample_mode})
    out: list[dict[str, Any]] = []
    for sample_id in sample_ids:
        baseline = by_sample_mode[(sample_id, "baseline")]
        selective = by_sample_mode[(sample_id, "selective")]
        baseline_ttft = to_float(baseline.get("ttft_ms"))
        selective_ttft = to_float(selective.get("ttft_ms"))
        baseline_total = to_float(baseline.get("total_ms"))
        selective_total = to_float(selective.get("total_ms"))
        common = {
            "model_label": spec["model_label"],
            "model_family": spec["model_family"],
            "workload": spec["workload"],
            "sample_id": sample_id,
            "request_id": str(selective.get("request_id") or baseline.get("request_id") or sample_id),
            "baseline_ttft_ms": baseline_ttft,
            "selective_ttft_ms": selective_ttft,
            "baseline_total_ms": baseline_total,
            "selective_total_ms": selective_total,
            "ttft_speedup_baseline_over_selective": divide(baseline_ttft, selective_ttft),
            "total_speedup_baseline_over_selective": divide(baseline_total, selective_total),
            "source_records": str(spec["records"]),
        }
        out.append({**common, **record_metrics(baseline, "baseline")})
        out.append({**common, **record_metrics(selective, "selective")})
    return out


def record_metrics(row: dict[str, Any], mode: str) -> dict[str, Any]:
    target_tokens = to_float(row.get("target_tokens"))
    reused_tokens = to_float(row.get("covered_prefix_tokens"))
    recomputed_tokens = None
    if target_tokens is not None and reused_tokens is not None:
        recomputed_tokens = max(0.0, target_tokens - reused_tokens)
    reusable_spans = to_float(row.get("reusable_spans_count"))
    recompute_spans = to_float(row.get("recompute_spans_count"))
    ttft = to_float(row.get("ttft_ms"))
    total = to_float(row.get("total_ms"))
    response_open = to_float(row.get("response_open_ms"))
    prefill_to_first = to_float(row.get("post_headers_to_first_token_ms"))
    decode_after_first = None
    if total is not None and ttft is not None:
        decode_after_first = max(0.0, total - ttft)
    return {
        "mode": mode,
        "correct": bool(row.get("correct")) if "correct" in row else None,
        "reference_tokens": to_float(row.get("reference_tokens")),
        "target_tokens": target_tokens,
        "reused_tokens": reused_tokens,
        "recomputed_tokens_inferred": recomputed_tokens,
        "reuse_ratio": divide(reused_tokens, target_tokens),
        "recompute_ratio_inferred": divide(recomputed_tokens, target_tokens),
        "reusable_spans_count": reusable_spans,
        "recompute_spans_count": recompute_spans,
        "avg_reused_window_tokens": divide(reused_tokens, reusable_spans),
        "ttft_ms": ttft,
        "total_ms": total,
        "planner_ms": to_float(row.get("planner_ms")),
        "request_config_build_ms": to_float(row.get("request_config_build_ms")),
        "response_open_ms": response_open,
        "prefill_to_first_token_ms": prefill_to_first,
        "decode_after_first_token_ms": decode_after_first,
        "finish_reason": row.get("finish_reason"),
    }


def summarize_run(spec: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = [row for row in rows if row["mode"] == "baseline"]
    selective = [row for row in rows if row["mode"] == "selective"]
    return {
        "model_label": spec["model_label"],
        "model_family": spec["model_family"],
        "workload": spec["workload"],
        "num_pairs": len(selective),
        "avg_reference_tokens": avg(row["reference_tokens"] for row in selective),
        "avg_target_tokens": avg(row["target_tokens"] for row in selective),
        "avg_reused_tokens": avg(row["reused_tokens"] for row in selective),
        "avg_recomputed_tokens_inferred": avg(row["recomputed_tokens_inferred"] for row in selective),
        "avg_reuse_ratio": avg(row["reuse_ratio"] for row in selective),
        "avg_recompute_ratio_inferred": avg(row["recompute_ratio_inferred"] for row in selective),
        "avg_reusable_spans": avg(row["reusable_spans_count"] for row in selective),
        "avg_recompute_spans": avg(row["recompute_spans_count"] for row in selective),
        "avg_reused_window_tokens": avg(row["avg_reused_window_tokens"] for row in selective),
        "avg_baseline_ttft_ms": avg(row["ttft_ms"] for row in baseline),
        "avg_selective_ttft_ms": avg(row["ttft_ms"] for row in selective),
        "ttft_speedup_baseline_over_selective": divide(avg(row["ttft_ms"] for row in baseline), avg(row["ttft_ms"] for row in selective)),
        "avg_baseline_total_ms": avg(row["total_ms"] for row in baseline),
        "avg_selective_total_ms": avg(row["total_ms"] for row in selective),
        "total_speedup_baseline_over_selective": divide(avg(row["total_ms"] for row in baseline), avg(row["total_ms"] for row in selective)),
        "avg_selective_planner_ms": avg(row["planner_ms"] for row in selective),
        "avg_selective_request_config_build_ms": avg(row["request_config_build_ms"] for row in selective),
        "avg_baseline_response_open_ms": avg(row["response_open_ms"] for row in baseline),
        "avg_selective_response_open_ms": avg(row["response_open_ms"] for row in selective),
        "avg_baseline_prefill_to_first_token_ms": avg(row["prefill_to_first_token_ms"] for row in baseline),
        "avg_selective_prefill_to_first_token_ms": avg(row["prefill_to_first_token_ms"] for row in selective),
        "avg_baseline_decode_after_first_token_ms": avg(row["decode_after_first_token_ms"] for row in baseline),
        "avg_selective_decode_after_first_token_ms": avg(row["decode_after_first_token_ms"] for row in selective),
        "selective_accuracy": rate(row["correct"] for row in selective),
        "baseline_accuracy": rate(row["correct"] for row in baseline),
    }


def build_scatter_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if row["mode"] != "selective":
            continue
        out.append(
            {
                "model_label": row["model_label"],
                "model_family": row["model_family"],
                "workload": row["workload"],
                "sample_id": row["sample_id"],
                "target_tokens": row["target_tokens"],
                "reused_tokens": row["reused_tokens"],
                "recomputed_tokens_inferred": row["recomputed_tokens_inferred"],
                "reuse_ratio": row["reuse_ratio"],
                "reusable_spans_count": row["reusable_spans_count"],
                "recompute_spans_count": row["recompute_spans_count"],
                "selective_ttft_ms": row["selective_ttft_ms"],
                "baseline_ttft_ms": row["baseline_ttft_ms"],
                "ttft_speedup_baseline_over_selective": row["ttft_speedup_baseline_over_selective"],
                "selective_total_ms": row["selective_total_ms"],
                "baseline_total_ms": row["baseline_total_ms"],
                "total_speedup_baseline_over_selective": row["total_speedup_baseline_over_selective"],
                "planner_ms": row["planner_ms"],
            }
        )
    return out


def plot_scatter(rows: list[dict[str, Any]], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        path.with_suffix(".skipped.txt").write_text("matplotlib unavailable; see runtime_ttft_vs_reuse_scatter.csv\n", encoding="utf-8")
        return
    valid = [row for row in rows if row.get("reuse_ratio") is not None and row.get("ttft_speedup_baseline_over_selective") is not None]
    if not valid:
        path.with_suffix(".skipped.txt").write_text("no valid scatter rows\n", encoding="utf-8")
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
    markers = {
        "strong_trap_full200": "o",
        "benign_full200": "s",
        "CUAD public segment retrieval": "^",
    }
    colors = {
        "Qwen3-32B": "#1f77b4",
        "Qwen3-14B": "#2ca02c",
        "Qwen3-8B": "#ff7f0e",
        "Meta-Llama-3.1-8B-Instruct": "#9467bd",
    }
    for model in sorted({row["model_label"] for row in valid}):
        for workload in sorted({row["workload"] for row in valid if row["model_label"] == model}):
            group = [row for row in valid if row["model_label"] == model and row["workload"] == workload]
            ax.scatter(
                [row["reuse_ratio"] for row in group],
                [row["ttft_speedup_baseline_over_selective"] for row in group],
                s=14,
                alpha=0.55,
                marker=markers.get(workload, "o"),
                color=colors.get(model),
                label=f"{model} / {short_workload(workload)}",
                linewidths=0,
            )
    ax.axhline(1.0, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Selective reused-token ratio")
    ax.set_ylabel("TTFT speedup: Baseline / Selective")
    ax.set_title("TTFT Speedup vs. Reused-Token Ratio")
    ax.grid(True, alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) <= 12:
        ax.legend(fontsize=6, loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_summary(summary_rows: list[dict[str, Any]], missing: list[dict[str, str]]) -> None:
    focus_fields = [
        "model_label",
        "workload",
        "num_pairs",
        "avg_target_tokens",
        "avg_reused_tokens",
        "avg_recomputed_tokens_inferred",
        "avg_reuse_ratio",
        "avg_reusable_spans",
        "avg_recompute_spans",
        "avg_baseline_ttft_ms",
        "avg_selective_ttft_ms",
        "ttft_speedup_baseline_over_selective",
        "avg_selective_planner_ms",
        "avg_baseline_total_ms",
        "avg_selective_total_ms",
        "total_speedup_baseline_over_selective",
    ]
    lines = [
        "# E6 Runtime Reuse Accounting",
        "",
        "Built from locked service `records.jsonl` files; no model calls were made.",
        "",
        "Definitions:",
        "- `reused_tokens` is `covered_prefix_tokens` from the selective planner record.",
        "- `recomputed_tokens_inferred = target_tokens - covered_prefix_tokens`; the raw logs do not expose a separate recomputed-token total.",
        "- `reusable_spans_count` and `recompute_spans_count` are planner span/window counts.",
        "- `prefill_to_first_token_ms` is `post_headers_to_first_token_ms`; `decode_after_first_token_ms = total_ms - ttft_ms`.",
        "",
        "## Runtime Accounting Summary",
        "",
        *markdown_table([{field: row.get(field) for field in focus_fields} for row in summary_rows]),
    ]
    if missing:
        lines.extend(["", "## Missing Sources", "", *markdown_table(missing)])
    lines.extend(
        [
            "",
            "Files:",
            "- `runtime_accounting_summary.csv` contains the full aggregate table.",
            "- `runtime_accounting_per_example.jsonl` contains paired baseline/selective runtime rows.",
            "- `runtime_ttft_vs_reuse_scatter.csv` and `.png` contain the TTFT speedup vs reuse-ratio scatter data/figure.",
        ]
    )
    (OUT_DIR / "RESULT_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manifest(summary_rows: list[dict[str, Any]], per_example: list[dict[str, Any]], scatter_rows: list[dict[str, Any]], missing: list[dict[str, str]]) -> None:
    manifest = {
        "task": "E6 runtime reuse accounting",
        "num_summary_rows": len(summary_rows),
        "num_per_example_rows": len(per_example),
        "num_scatter_rows": len(scatter_rows),
        "missing_sources": missing,
        "runs": [{**{k: v for k, v in run.items() if k != "records"}, "records": str(run["records"])} for run in RUNS],
        "definitions": {
            "reused_tokens": "covered_prefix_tokens from selective records",
            "recomputed_tokens_inferred": "target_tokens - covered_prefix_tokens",
            "prefill_to_first_token_ms": "post_headers_to_first_token_ms",
            "decode_after_first_token_ms": "total_ms - ttft_ms",
        },
        "files": {
            "summary": str(OUT_DIR / "runtime_accounting_summary.csv"),
            "per_example": str(OUT_DIR / "runtime_accounting_per_example.jsonl"),
            "scatter_csv": str(OUT_DIR / "runtime_ttft_vs_reuse_scatter.csv"),
            "scatter_png": str(OUT_DIR / "runtime_ttft_vs_reuse_scatter.png"),
            "result_summary": str(OUT_DIR / "RESULT_SUMMARY.md"),
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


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
    if value is None:
        return ""
    return str(value)


def avg(values: Iterable[Any]) -> float | None:
    vals = [float(value) for value in values if value is not None]
    return statistics.mean(vals) if vals else None


def rate(values: Iterable[Any]) -> float | None:
    vals = [value for value in values if value is not None]
    if not vals:
        return None
    return sum(int(bool(value)) for value in vals) / len(vals)


def divide(a: Any, b: Any) -> float | None:
    a_float = to_float(a)
    b_float = to_float(b)
    if a_float is None or b_float in {None, 0.0}:
        return None
    return a_float / b_float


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


def short_workload(workload: str) -> str:
    return {
        "strong_trap_full200": "strong",
        "benign_full200": "benign",
        "CUAD public segment retrieval": "CUAD",
    }.get(workload, workload)


if __name__ == "__main__":
    main()
