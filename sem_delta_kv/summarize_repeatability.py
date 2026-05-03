# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Summarize repeatability metrics across multiple full-result summaries."""

# Standard
import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--group",
        action="append",
        default=[],
        help=(
            "Group spec: group_name=summary1.json,summary2.json[,summary3.json]. "
            "Repeat flag for multiple workloads."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Build repeatability tables."""

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metric_names = [
        "baseline_accuracy",
        "selective_accuracy",
        "selective_plus_delta_accuracy",
        "selective_to_delta_repaired",
        "selective_to_delta_broken",
        "avg_baseline_ttft_ms",
        "avg_selective_ttft_ms",
        "avg_selective_plus_delta_total_ms",
    ]

    rows: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {"groups": {}}
    for spec in args.group:
        group_name, path_str = spec.split("=", 1)
        paths = [Path(item) for item in path_str.split(",") if item]
        summaries = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        manifest["groups"][group_name] = [str(path) for path in paths]
        for metric_name in metric_names:
            values = [
                float(summary[metric_name])
                for summary in summaries
                if summary.get(metric_name) is not None
            ]
            if not values:
                continue
            mean = sum(values) / len(values)
            std = sample_std(values)
            ci95_half_width = ci95(values)
            rows.append(
                {
                    "group_name": group_name,
                    "metric_name": metric_name,
                    "num_runs": len(values),
                    "mean": mean,
                    "std": std,
                    "ci95_half_width": ci95_half_width,
                    "mean_pm_std": f"{mean:.6f} ± {std:.6f}",
                    "mean_pm_ci95": f"{mean:.6f} ± {ci95_half_width:.6f}",
                }
            )

    csv_path = args.output_dir / "repeatability_table.csv"
    md_path = args.output_dir / "repeatability_table.md"
    json_path = args.output_dir / "repeatability_summary.json"
    write_csv(csv_path, rows)
    write_markdown(md_path, rows)
    json_path.write_text(
        json.dumps({"rows": rows, "manifest": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"csv": str(csv_path), "md": str(md_path), "json": str(json_path)}, indent=2))


def sample_std(values: list[float]) -> float:
    """Return sample standard deviation."""

    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def ci95(values: list[float]) -> float:
    """Return a simple normal-approximation 95% CI half-width."""

    if len(values) <= 1:
        return 0.0
    return 1.96 * sample_std(values) / math.sqrt(len(values))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows to CSV."""

    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows to Markdown."""

    if not rows:
        path.write_text("", encoding="utf-8")
        return
    headers = list(rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(format_cell(row.get(key)) for key in headers) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_cell(value: Any) -> str:
    """Format one table cell."""

    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


if __name__ == "__main__":
    main()
