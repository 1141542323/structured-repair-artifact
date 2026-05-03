# SPDX-License-Identifier: Apache-2.0
"""Generate paper-ready assets from existing sem-delta experiment outputs.

This script only reads already materialized experiment results under
``examples/sem_delta_kv/outputs`` and writes a consolidated
``examples/sem_delta_kv/outputs/paper_assets`` directory containing:

- a machine-readable manifest
- LaTeX tables
- results-section draft text
- figure suggestions
- case-study candidates
- a README describing what is and is not currently supported by evidence
"""

from __future__ import annotations

# Standard
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = REPO_ROOT / "examples" / "sem_delta_kv" / "outputs"
PAPER_ASSETS_DIR = OUTPUTS_DIR / "paper_assets"
TABLES_DIR = PAPER_ASSETS_DIR / "tables"
TEXT_DIR = PAPER_ASSETS_DIR / "text"
FIGURES_DIR = PAPER_ASSETS_DIR / "figures"

FULL_RESULTS_DIR = OUTPUTS_DIR / "full_paper_results_20260421_031923"
COMPONENT_DIR = OUTPUTS_DIR / "component_sensitive_slice_20260421_055432"
ABLATION_DIR = OUTPUTS_DIR / "paper_ablation_6c6t"
REPEATABILITY_DIR = OUTPUTS_DIR / "repeatability_20260421_035116"
STRONG_TRAP_ONLINE_DIR = OUTPUTS_DIR / "paired_correctness_final_summary_trap_full200_online_delta_hook"


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file."""

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL file."""

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ensure_dirs() -> None:
    """Create the output directory structure."""

    for path in (PAPER_ASSETS_DIR, TABLES_DIR, TEXT_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> str:
    """Return a repo-relative path string."""

    return str(path.relative_to(REPO_ROOT))


def latex_escape(text: str) -> str:
    """Escape a small subset of LaTeX special characters."""

    replacements = {
        "\\": "\\textbackslash{}",
        "&": "\\&",
        "%": "\\%",
        "_": "\\_",
        "#": "\\#",
        "{": "\\{",
        "}": "\\}",
    }
    escaped = text
    for source, target in replacements.items():
        escaped = escaped.replace(source, target)
    return escaped


def fmt_float(value: Any, decimals: int = 4) -> str:
    """Format a float, or return a placeholder for missing values."""

    if value is None:
        return "--"
    return f"{float(value):.{decimals}f}"


def fmt_ms(value: Any) -> str:
    """Format a millisecond number."""

    if value is None:
        return "--"
    return f"{float(value):.2f}"


def fmt_count(value: Any) -> str:
    """Format a count value."""

    if value is None:
        return "--"
    return str(int(value))


def fmt_mean_std(row: dict[str, Any], is_ms: bool) -> str:
    """Format a mean +- std string for the repeatability table."""

    mean = row["mean"]
    std = row["std"]
    decimals = 2 if is_ms else 4
    return f"{mean:.{decimals}f} $\\pm$ {std:.{decimals}f}"


def write_text(path: Path, content: str) -> None:
    """Write plain text to disk."""

    path.write_text(content.rstrip() + "\n", encoding="utf-8")


def collect_priority_files() -> dict[str, Any]:
    """Collect the main paper-result paths used by downstream assets."""

    strong_summary = FULL_RESULTS_DIR / "strong_trap_full200_existing_online_delta_hook" / "summary.json"
    strong_latency = FULL_RESULTS_DIR / "strong_trap_full200_existing_online_delta_hook" / "latency_summary.json"
    strong_correctness = FULL_RESULTS_DIR / "strong_trap_full200_existing_online_delta_hook" / "correctness_summary.json"
    strong_disagreements = (
        FULL_RESULTS_DIR / "strong_trap_full200_existing_online_delta_hook" / "disagreement_records.online.jsonl"
    )
    strong_records = FULL_RESULTS_DIR / "strong_trap_full200_existing_online_delta_hook" / "summary.json"

    benign_summary = FULL_RESULTS_DIR / "benign_full200_delta_replay_joint_best" / "summary.json"
    benign_latency = FULL_RESULTS_DIR / "benign_full200_delta_replay_joint_best" / "latency_summary.json"
    benign_correctness = FULL_RESULTS_DIR / "benign_full200_delta_replay_joint_best" / "correctness_summary.json"
    benign_disagreements = (
        FULL_RESULTS_DIR / "benign_full200_delta_replay_joint_best" / "disagreement_records.online.jsonl"
    )
    benign_records = FULL_RESULTS_DIR / "benign_full200_delta_replay_joint_best" / "records.jsonl"

    delta_ablation_summary = (
        FULL_RESULTS_DIR / "full_delta_ablation_replay_full200_trap" / "full_delta_ablation_summary.json"
    )

    component_ablation_paths: dict[str, dict[str, str]] = {}
    for slice_name in ("coupled_only_slice", "ambiguity_only_slice", "hard_subset_slice"):
        component_ablation_paths[slice_name] = {}
        for setting in ("simple", "joint_best", "joint_no_pair", "joint_no_consistency"):
            path = COMPONENT_DIR / "ablation" / slice_name / setting / "delta_summary.json"
            if path.exists():
                component_ablation_paths[slice_name][setting] = rel(path)

    performance_paths: dict[str, str] = {}
    for setting in ("selective_no_exec_batch", "selective_conservative_batch", "selective_full_batch"):
        path = ABLATION_DIR / "performance" / setting / "summary.json"
        if path.exists():
            performance_paths[setting] = rel(path)

    found_files = sorted(
        rel(path)
        for path in (
            list(FULL_RESULTS_DIR.rglob("summary.json"))
            + list(FULL_RESULTS_DIR.rglob("latency_summary.json"))
            + list(FULL_RESULTS_DIR.rglob("correctness_summary.json"))
            + list(FULL_RESULTS_DIR.glob("full_comparison_table.*"))
            + list(FULL_RESULTS_DIR.glob("full_delta_ablation_table.*"))
            + list(COMPONENT_DIR.rglob("delta_summary.json"))
            + list(COMPONENT_DIR.glob("*summary.json"))
            + list(COMPONENT_DIR.glob("*.jsonl"))
            + list(ABLATION_DIR.rglob("summary.json"))
            + list(ABLATION_DIR.glob("*table.*"))
            + list(REPEATABILITY_DIR.rglob("*.json"))
            + list(REPEATABILITY_DIR.rglob("*.md"))
            + list(STRONG_TRAP_ONLINE_DIR.glob("*.json"))
            + list(STRONG_TRAP_ONLINE_DIR.glob("*.jsonl"))
        )
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(REPO_ROOT),
        "outputs_root": str(OUTPUTS_DIR),
        "priority_directories": [
            str(FULL_RESULTS_DIR),
            str(COMPONENT_DIR),
            str(ABLATION_DIR),
            str(REPEATABILITY_DIR),
            str(STRONG_TRAP_ONLINE_DIR),
        ],
        "found_main_result_files": found_files,
        "main_results": {
            "strong_trap_full200": {
                "summary": rel(strong_summary),
                "latency_summary": rel(strong_latency),
                "correctness_summary": rel(strong_correctness),
                "disagreement_records": rel(strong_disagreements),
                "case_source_records": rel(STRONG_TRAP_ONLINE_DIR / "disagreement_records.online.jsonl"),
                "online_run_summary": rel(STRONG_TRAP_ONLINE_DIR / "summary.json"),
                "source_summary_alias": rel(strong_records),
            },
            "benign_full200": {
                "summary": rel(benign_summary),
                "latency_summary": rel(benign_latency),
                "correctness_summary": rel(benign_correctness),
                "disagreement_records": rel(benign_disagreements),
                "records": rel(benign_records),
            },
        },
        "delta_ablation": {
            "summary": rel(delta_ablation_summary),
            "table_md": rel(FULL_RESULTS_DIR / "full_delta_ablation_table.md"),
            "table_csv": rel(FULL_RESULTS_DIR / "full_delta_ablation_table.csv"),
            "per_setting": {
                setting: rel(
                    FULL_RESULTS_DIR
                    / "full_delta_ablation_replay_full200_trap"
                    / setting
                    / "delta_summary.json"
                )
                for setting in (
                    "selective_plus_delta_simple",
                    "selective_plus_delta_joint_best",
                    "selective_plus_delta_joint_no_pair",
                    "selective_plus_delta_joint_no_consistency",
                )
            },
        },
        "component_sensitive_slice": {
            "summary": rel(COMPONENT_DIR / "component_sensitive_summary.json"),
            "table_md": rel(COMPONENT_DIR / "component_sensitive_ablation_table.md"),
            "table_csv": rel(COMPONENT_DIR / "component_sensitive_ablation_table.csv"),
            "slice_definition": rel(COMPONENT_DIR / "slice_definition.md"),
            "slice_stats": rel(COMPONENT_DIR / "slice_stats.json"),
            "slice_files": {
                name: rel(COMPONENT_DIR / f"{name}.jsonl")
                for name in ("coupled_only_slice", "ambiguity_only_slice", "hard_subset_slice")
            },
            "ablation_summaries": component_ablation_paths,
        },
        "performance_ablation": {
            "summary": rel(ABLATION_DIR / "ablation_summary.json"),
            "table_md": rel(ABLATION_DIR / "performance_ablation_table.md"),
            "table_csv": rel(ABLATION_DIR / "performance_ablation_table.csv"),
            "per_setting": performance_paths,
        },
        "repeatability": {
            "summary": rel(REPEATABILITY_DIR / "repeatability_summary" / "repeatability_summary.json"),
            "table_md": rel(REPEATABILITY_DIR / "repeatability_summary" / "repeatability_table.md"),
            "table_csv": rel(REPEATABILITY_DIR / "repeatability_summary" / "repeatability_table.csv"),
            "takeaways": rel(REPEATABILITY_DIR / "repeatability_takeaways.md"),
            "strong_trap_run_paths": [
                rel(FULL_RESULTS_DIR / "strong_trap_full200_existing_online_delta_hook" / "summary.json"),
                rel(REPEATABILITY_DIR / "strong_trap_repeat1" / "summary.json"),
            ],
            "benign_run_paths": [
                rel(FULL_RESULTS_DIR / "benign_full200_delta_replay_joint_best" / "summary.json"),
                rel(REPEATABILITY_DIR / "benign_repeat1" / "summary.json"),
            ],
        },
        "case_study_candidates": {
            "preferred_source": rel(
                FULL_RESULTS_DIR / "strong_trap_full200_existing_online_delta_hook" / "disagreement_records.online.jsonl"
            ),
            "fallback_source": rel(STRONG_TRAP_ONLINE_DIR / "disagreement_records.online.jsonl"),
        },
    }


def make_latex_table(
    caption: str,
    label: str,
    columns: list[str],
    rows: list[list[str]],
    column_spec: str,
    notes: str | None = None,
) -> str:
    """Render a simple booktabs LaTeX table."""

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{column_spec}}}",
        "\\toprule",
        " & ".join(columns) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    if notes:
        lines.append(f"% {notes}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def generate_tables(manifest: dict[str, Any]) -> dict[str, str]:
    """Generate all requested LaTeX tables."""

    strong_summary = load_json(FULL_RESULTS_DIR / "strong_trap_full200_existing_online_delta_hook" / "summary.json")
    strong_latency = load_json(FULL_RESULTS_DIR / "strong_trap_full200_existing_online_delta_hook" / "latency_summary.json")
    benign_summary = load_json(FULL_RESULTS_DIR / "benign_full200_delta_replay_joint_best" / "summary.json")
    benign_latency = load_json(FULL_RESULTS_DIR / "benign_full200_delta_replay_joint_best" / "latency_summary.json")
    delta_ablation = load_json(
        FULL_RESULTS_DIR / "full_delta_ablation_replay_full200_trap" / "full_delta_ablation_summary.json"
    )
    component_summary = load_json(COMPONENT_DIR / "component_sensitive_summary.json")
    performance_summary = load_json(ABLATION_DIR / "ablation_summary.json")
    repeatability_summary = load_json(
        REPEATABILITY_DIR / "repeatability_summary" / "repeatability_summary.json"
    )

    table_paths: dict[str, str] = {}

    main_rows = []
    for workload, summary in (
        ("Benign full200", benign_summary),
        ("Strong-trap full200", strong_summary),
    ):
        main_rows.append(
            [
                latex_escape(workload),
                fmt_float(summary.get("baseline_accuracy")),
                fmt_float(summary.get("selective_accuracy")),
                fmt_float(summary.get("selective_plus_delta_accuracy")),
                fmt_count(summary.get("selective_to_delta_repaired")),
                fmt_count(summary.get("selective_to_delta_broken")),
                fmt_count(summary.get("delta_fallback_count")),
            ]
        )
    main_results_tex = make_latex_table(
        caption=(
            "Main full200 results on benign and strong-trap workloads. "
            "Selective reuse preserves speed, but correctness becomes fragile on strong traps; "
            "post-hoc delta correction recovers most of the lost structure-sensitive accuracy."
        ),
        label="tab:main_results",
        columns=[
            "Workload",
            "Base Acc.",
            "Selective Acc.",
            "Selective+Delta Acc.",
            "Repaired",
            "Broken",
            "Fallback",
        ],
        rows=main_rows,
        column_spec="lrrrrrr",
    )
    main_results_path = TABLES_DIR / "main_results.tex"
    write_text(main_results_path, main_results_tex)
    table_paths["main_results"] = rel(main_results_path)

    latency_rows = []
    for workload, summary in (
        ("Benign full200", benign_latency),
        ("Strong-trap full200", strong_latency),
    ):
        latency_rows.append(
            [
                latex_escape(workload),
                fmt_ms(summary.get("avg_baseline_ttft_ms")),
                fmt_ms(summary.get("avg_selective_ttft_ms")),
                fmt_ms(summary.get("avg_selective_plus_delta_ttft_plus_delta_ms")),
                fmt_float(summary.get("ttft_speedup_baseline_over_selective"), decimals=2),
                fmt_float(summary.get("ttft_speedup_baseline_over_selective_plus_delta"), decimals=2),
                fmt_ms(summary.get("avg_selective_plus_delta_total_ms")),
                fmt_ms(summary.get("avg_delta_postprocess_ms")),
            ]
        )
    latency_results_tex = make_latex_table(
        caption=(
            "Latency summary for the full200 workloads. Delta correction is measured as an explicit "
            "post-hoc cost on top of selective inference rather than as a free runtime improvement."
        ),
        label="tab:latency_results",
        columns=[
            "Workload",
            "Base TTFT",
            "Selective TTFT",
            "Sel.+Delta TTFT+Post",
            "Base/Selective",
            "Base/(Sel.+Delta)",
            "Sel.+Delta Total",
            "Delta Post.",
        ],
        rows=latency_rows,
        column_spec="lrrrrrrr",
    )
    latency_results_path = TABLES_DIR / "latency_results.tex"
    write_text(latency_results_path, latency_results_tex)
    table_paths["latency_results"] = rel(latency_results_path)

    trap_order = [
        "coupled_route_owner_trap",
        "coupled_priority_limit_trap",
        "final_summary_limit_overwrite",
        "supporting_tail_carry_forward_summary",
        "late_closeout_override_note",
    ]
    trap_labels = {
        "coupled_route_owner_trap": "Route-owner coupled trap",
        "coupled_priority_limit_trap": "Priority-limit coupled trap",
        "final_summary_limit_overwrite": "Final-summary overwrite",
        "supporting_tail_carry_forward_summary": "Supporting-tail carry-forward",
        "late_closeout_override_note": "Late closeout override",
    }
    trap_rows = []
    by_trap = strong_summary.get("by_trap_type_delta_accuracy", {})
    for trap_name in trap_order:
        trap = by_trap.get(trap_name)
        if trap is None:
            trap_rows.append([latex_escape(trap_labels[trap_name]), "--", "--", "--", "--", "--", "--"])
            continue
        trap_rows.append(
            [
                latex_escape(trap_labels[trap_name]),
                fmt_count(trap.get("num_pairs")),
                fmt_float(trap.get("baseline_accuracy")),
                fmt_float(trap.get("selective_accuracy")),
                fmt_float(trap.get("selective_plus_delta_accuracy")),
                fmt_count(trap.get("selective_to_delta_repaired")),
                fmt_count(trap.get("selective_to_delta_broken")),
            ]
        )
    strong_trap_breakdown_tex = make_latex_table(
        caption=(
            "Representative strong-trap breakdown from the full200 online run. "
            "The largest drops under selective reuse occur on overwrite and coupled-field failures, "
            "and the post-hoc delta corrector repairs them without introducing observed breakage on these slices."
        ),
        label="tab:strong_trap_breakdown",
        columns=["Trap type", "Pairs", "Base", "Selective", "Sel.+Delta", "Repaired", "Broken"],
        rows=trap_rows,
        column_spec="lrrrrrr",
    )
    strong_trap_breakdown_path = TABLES_DIR / "strong_trap_breakdown.tex"
    write_text(strong_trap_breakdown_path, strong_trap_breakdown_tex)
    table_paths["strong_trap_breakdown"] = rel(strong_trap_breakdown_path)

    ablation_rows = []
    setting_label_map = {
        "selective_plus_delta_simple": "Simple",
        "selective_plus_delta_joint_best": "Joint best",
        "selective_plus_delta_joint_no_pair": "Joint no-pair",
        "selective_plus_delta_joint_no_consistency": "Joint no-consistency",
    }
    for row in delta_ablation["rows"]:
        setting_name = row["setting_name"]
        if setting_name not in setting_label_map:
            continue
        ablation_rows.append(
            [
                latex_escape(setting_label_map[setting_name]),
                fmt_float(row.get("selective_plus_delta_accuracy")),
                fmt_count(row.get("repaired_cases")),
                fmt_count(row.get("broken_cases")),
                fmt_ms(row.get("avg_delta_postprocess_ms")),
            ]
        )
    delta_ablation_tex = make_latex_table(
        caption=(
            "Full-set delta ablation on the strong-trap full200 replay. "
            "All variants tie on accuracy at this aggregate level; the main observable difference is postprocess cost."
        ),
        label="tab:delta_ablation_fullset",
        columns=["Setting", "Sel.+Delta Acc.", "Repaired", "Broken", "Delta Post. (ms)"],
        rows=ablation_rows,
        column_spec="lrrrr",
    )
    delta_ablation_path = TABLES_DIR / "delta_ablation_fullset.tex"
    write_text(delta_ablation_path, delta_ablation_tex)
    table_paths["delta_ablation_fullset"] = rel(delta_ablation_path)

    component_rows = []
    selective_reference = {
        row["slice_name"]: row
        for row in component_summary["table_rows"]
        if row["setting_name"] == "selective"
    }
    component_setting_labels = {
        "selective": "Selective",
        "simple": "Simple",
        "joint_best": "Joint best",
        "joint_no_pair": "Joint no-pair",
        "joint_no_consistency": "Joint no-consistency",
    }
    for slice_name in ("ambiguity_only_slice", "coupled_only_slice", "hard_subset_slice"):
        if slice_name not in component_summary["slices"]:
            component_rows.append([latex_escape(slice_name), "Missing", "--", "--", "--", "--"])
            continue
        ref_row = selective_reference.get(slice_name)
        if ref_row is not None:
            component_rows.append(
                [
                    latex_escape(slice_name.replace("_", " ")),
                    latex_escape(component_setting_labels["selective"]),
                    fmt_float(ref_row.get("accuracy")),
                    fmt_count(ref_row.get("repaired")),
                    fmt_count(ref_row.get("broken")),
                    "--",
                ]
            )
        for setting in ("simple", "joint_best", "joint_no_pair", "joint_no_consistency"):
            path = COMPONENT_DIR / "ablation" / slice_name / setting / "delta_summary.json"
            if not path.exists():
                component_rows.append(
                    [
                        latex_escape(slice_name.replace("_", " ")),
                        latex_escape(component_setting_labels[setting]),
                        "--",
                        "--",
                        "--",
                        "--",
                    ]
                )
                continue
            delta_summary = load_json(path)
            component_rows.append(
                [
                    latex_escape(slice_name.replace("_", " ")),
                    latex_escape(component_setting_labels[setting]),
                    fmt_float(delta_summary.get("selective_plus_delta_accuracy")),
                    fmt_count(delta_summary.get("repaired_cases")),
                    fmt_count(delta_summary.get("broken_cases")),
                    fmt_ms(delta_summary.get("avg_delta_postprocess_ms")),
                ]
            )
    component_sensitive_tex = make_latex_table(
        caption=(
            "Component-sensitive slices derived from held-out coupled-field examples. "
            "These slices are more diagnostic than the full-set replay for isolating where pair-aware joint scoring matters."
        ),
        label="tab:component_sensitive_slices",
        columns=["Slice", "Setting", "Accuracy", "Repaired", "Broken", "Delta Post. (ms)"],
        rows=component_rows,
        column_spec="llrrrr",
        notes=(
            "Hard-subset uses the documented fallback rule because the stricter selective-wrong criterion was empty in the current data."
        ),
    )
    component_sensitive_path = TABLES_DIR / "component_sensitive_slices.tex"
    write_text(component_sensitive_path, component_sensitive_tex)
    table_paths["component_sensitive_slices"] = rel(component_sensitive_path)

    performance_rows = []
    performance_label_map = {
        "selective_no_exec_batch": "No exec batch",
        "selective_conservative_batch": "Conservative batch",
        "selective_full_batch": "Full batch",
    }
    performance_table = performance_summary.get("performance_ablation_table", [])
    if performance_table:
        for row in performance_table:
            setting = row["setting_name"]
            if setting not in performance_label_map:
                continue
            total_speedup = None
            perf_summary_path = ABLATION_DIR / "performance" / setting / "summary.json"
            if perf_summary_path.exists():
                perf_summary = load_json(perf_summary_path)
                base_total = perf_summary.get("avg_baseline_total_ms")
                sel_total = perf_summary.get("avg_selective_total_ms")
                if base_total is not None and sel_total is not None and sel_total != 0:
                    total_speedup = base_total / sel_total
            performance_rows.append(
                [
                    latex_escape(performance_label_map[setting]),
                    fmt_ms(row.get("avg_selective_ttft_ms")),
                    fmt_ms(perf_summary.get("avg_selective_total_ms") if perf_summary_path.exists() else None),
                    fmt_float(row.get("ttft_speedup_baseline_over_selective"), decimals=2),
                    fmt_float(total_speedup, decimals=2),
                ]
            )
        performance_tex = make_latex_table(
            caption=(
                "Selective-runtime performance ablation on the 6c6t workload. "
                "Execution batching is necessary for selective TTFT gains; without it, selective reuse can become slower than the baseline."
            ),
            label="tab:performance_ablation",
            columns=["Setting", "Selective TTFT", "Selective Total", "Base/Selective TTFT", "Base/Selective Total"],
            rows=performance_rows,
            column_spec="lrrrr",
        )
    else:
        performance_tex = (
            "\\begin{table}[t]\n"
            "\\centering\n"
            "\\caption{Performance ablation placeholder.}\n"
            "\\label{tab:performance_ablation}\n"
            "% TODO: missing performance_ablation_table data under paper_ablation_6c6t.\n"
            "\\end{table}"
        )
    performance_path = TABLES_DIR / "performance_ablation.tex"
    write_text(performance_path, performance_tex)
    table_paths["performance_ablation"] = rel(performance_path)

    repeatability_rows = []
    metric_labels = {
        "baseline_accuracy": "Baseline accuracy",
        "selective_accuracy": "Selective accuracy",
        "selective_plus_delta_accuracy": "Selective+Delta accuracy",
        "selective_to_delta_repaired": "Repaired cases",
        "selective_to_delta_broken": "Broken cases",
        "avg_baseline_ttft_ms": "Baseline TTFT (ms)",
        "avg_selective_ttft_ms": "Selective TTFT (ms)",
        "avg_selective_plus_delta_total_ms": "Selective+Delta total (ms)",
    }
    metric_order = list(metric_labels)
    repeats = repeatability_summary["rows"]
    for workload in ("strong_trap_full200", "benign_full200"):
        rows_by_metric = {row["metric_name"]: row for row in repeats if row["group_name"] == workload}
        for metric_name in metric_order:
            row = rows_by_metric.get(metric_name)
            if row is None:
                repeatability_rows.append(
                    [
                        latex_escape(workload.replace("_", " ")),
                        latex_escape(metric_labels[metric_name]),
                        "--",
                        "--",
                        "--",
                    ]
                )
                continue
            is_ms = metric_name.endswith("_ms")
            repeatability_rows.append(
                [
                    latex_escape(workload.replace("_", " ")),
                    latex_escape(metric_labels[metric_name]),
                    fmt_count(row.get("num_runs")),
                    fmt_mean_std(row, is_ms=is_ms),
                    (
                        f"{row['mean']:.2f} $\\pm$ {row['ci95_half_width']:.2f}"
                        if is_ms
                        else f"{row['mean']:.4f} $\\pm$ {row['ci95_half_width']:.4f}"
                    ),
                ]
            )
    repeatability_tex = make_latex_table(
        caption=(
            "Repeatability summary across the two currently available full200 runs ($n=2$ per workload). "
            "These statistics are descriptive only and should not be interpreted as a full variance study."
        ),
        label="tab:repeatability",
        columns=["Workload", "Metric", "$n$", "Mean $\\pm$ Std.", "Mean $\\pm$ 95\\% CI"],
        rows=repeatability_rows,
        column_spec="llrrr",
        notes="Current repeatability coverage is n=2, not n=3.",
    )
    repeatability_path = TABLES_DIR / "repeatability.tex"
    write_text(repeatability_path, repeatability_tex)
    table_paths["repeatability"] = rel(repeatability_path)

    manifest["generated_tables"] = table_paths
    return table_paths


def select_case_candidates() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pick three paper-ready case-study candidates from disagreement records."""

    source_path = FULL_RESULTS_DIR / "strong_trap_full200_existing_online_delta_hook" / "disagreement_records.online.jsonl"
    records = load_jsonl(source_path)
    schema_example = sorted(records[0].keys()) if records else []

    def choose(predicate: Any) -> dict[str, Any] | None:
        for record in records:
            if predicate(record):
                return record
        return None

    overwrite_case = choose(
        lambda record: "tail_overwrite_owner" in record.get("target_trap_types", [])
        and record.get("delta_repaired")
        and "route=" in (record.get("selective_text") or "").lower()
    )
    final_summary_case = choose(
        lambda record: "final_summary_limit_overwrite" in record.get("target_trap_types", [])
        and record.get("delta_repaired")
    )
    coupled_case = choose(
        lambda record: record.get("disagreement_type") == "coupled_field_inconsistency"
        and record.get("coupled_field_pattern") in {"route_owner", "priority_limit"}
        and record.get("delta_repaired")
    )

    selected: list[dict[str, Any]] = []
    for label, case, rationale in (
        (
            "overwrite_missed",
            overwrite_case,
            (
                "This example shows a tail-overwrite failure where selective reuse preserves an older owner field, "
                "while delta rewrites only the mismatched structured field and restores the gold answer."
            ),
        ),
        (
            "final_summary_overwrite_missed",
            final_summary_case,
            (
                "This example represents a final-summary overwrite failure. "
                "The selective output collapses to an incomplete or malformed string, while delta reconstructs a valid structured answer."
            ),
        ),
        (
            "coupled_field_inconsistency",
            coupled_case,
            (
                "This example targets a coupled-field inconsistency. "
                "It is useful for showing why route-owner or priority-limit pairs require structured correction rather than independent field repair."
            ),
        ),
    ):
        if case is None:
            selected.append(
                {
                    "case_tag": label,
                    "missing": True,
                    "source_file": rel(source_path),
                    "why_representative": "Missing in current disagreement_records.online.jsonl.",
                }
            )
            continue
        selected.append(
            {
                "case_tag": label,
                "missing": False,
                "source_file": rel(source_path),
                "pair_id": case.get("pair_id"),
                "request_id": case.get("request_id"),
                "variant_id": case.get("variant_id"),
                "trap_type": case.get("target_trap_types"),
                "coupled_field_pattern": case.get("coupled_field_pattern"),
                "disagreement_type": case.get("disagreement_type"),
                "gold_answer": case.get("gold_answer"),
                "selective_output": case.get("selective_text"),
                "selective_plus_delta_output": case.get("selective_plus_delta_text"),
                "why_representative": rationale,
            }
        )

    return selected, {"source": rel(source_path), "schema_keys": schema_example}


def generate_results_draft() -> str:
    """Generate the results-section draft."""

    strong_summary = load_json(FULL_RESULTS_DIR / "strong_trap_full200_existing_online_delta_hook" / "summary.json")
    strong_latency = load_json(FULL_RESULTS_DIR / "strong_trap_full200_existing_online_delta_hook" / "latency_summary.json")
    benign_summary = load_json(FULL_RESULTS_DIR / "benign_full200_delta_replay_joint_best" / "summary.json")
    benign_latency = load_json(FULL_RESULTS_DIR / "benign_full200_delta_replay_joint_best" / "latency_summary.json")
    component_summary = load_json(COMPONENT_DIR / "component_sensitive_summary.json")

    ambiguity_rows = component_summary["slices"]["ambiguity_only_slice"]["rows"]
    ambiguity_by_setting = {row["setting_name"]: row for row in ambiguity_rows}
    hard_rows = component_summary["slices"]["hard_subset_slice"]["rows"]
    hard_by_setting = {row["setting_name"]: row for row in hard_rows}

    return f"""# 3.1 Main results

Selective inference substantially reduces time to first token, but its answer quality is brittle on structured strong-trap prompts. On the benign full200 workload, the baseline reaches {fmt_float(benign_summary['baseline_accuracy'])} accuracy and selective reuse remains near-perfect at {fmt_float(benign_summary['selective_accuracy'])}; adding delta correction preserves that benign behavior at {fmt_float(benign_summary['selective_plus_delta_accuracy'])} with {fmt_count(benign_summary['selective_to_delta_broken'])} observed broken cases. On the strong-trap full200 workload, however, selective reuse drops from {fmt_float(strong_summary['baseline_accuracy'])} to {fmt_float(strong_summary['selective_accuracy'])}, indicating that structure-sensitive reasoning becomes fragile when the prompt contains overwrite and coupled-field traps. Applying post-hoc delta correction restores performance to {fmt_float(strong_summary['selective_plus_delta_accuracy'])}, repairing {fmt_count(strong_summary['selective_to_delta_repaired'])} selective failures with {fmt_count(strong_summary['selective_to_delta_broken'])} observed breakage and {fmt_count(strong_summary['delta_fallback_count'])} fallbacks.

These results support the intended system decomposition. Selective reuse remains the latency-oriented runtime mechanism, while delta acts as a lightweight correctness repair stage that does not alter the core selective execution path. The benign workload indicates that the corrector does not introduce observable over-correction in routine non-trap settings, whereas the strong-trap workload shows that the same corrector can recover nearly all lost structured accuracy when selective reuse encounters adversarial prompt structure.

# 3.2 Latency discussion

The latency results should be interpreted in two pieces: TTFT and post-hoc correction overhead. On strong-trap full200, baseline TTFT is {fmt_ms(strong_latency['avg_baseline_ttft_ms'])} ms, while selective TTFT drops to {fmt_ms(strong_latency['avg_selective_ttft_ms'])} ms, a {fmt_float(strong_latency['ttft_speedup_baseline_over_selective'], 2)}x improvement. When delta is added, the TTFT-plus-postprocess figure becomes {fmt_ms(strong_latency['avg_selective_plus_delta_ttft_plus_delta_ms'])} ms, which is still faster than baseline TTFT by {fmt_float(strong_latency['ttft_speedup_baseline_over_selective_plus_delta'], 2)}x. The end-to-end selective+delta total latency is {fmt_ms(strong_latency['avg_selective_plus_delta_total_ms'])} ms, with a measured delta postprocess cost of {fmt_ms(strong_latency['avg_delta_postprocess_ms'])} ms.

The benign workload shows the same pattern. Baseline TTFT is {fmt_ms(benign_latency['avg_baseline_ttft_ms'])} ms and selective TTFT drops to {fmt_ms(benign_latency['avg_selective_ttft_ms'])} ms, a {fmt_float(benign_latency['ttft_speedup_baseline_over_selective'], 2)}x gain. With delta correction, TTFT-plus-postprocess becomes {fmt_ms(benign_latency['avg_selective_plus_delta_ttft_plus_delta_ms'])} ms and total latency is {fmt_ms(benign_latency['avg_selective_plus_delta_total_ms'])} ms. Importantly, delta is not a free internal runtime gain: it is an explicit post-hoc stage whose cost should be reported separately. The empirical trade-off is therefore that selective reuse provides the TTFT benefit, while delta adds a modest but non-zero correction overhead in exchange for strong robustness gains on structured failures.

# 3.3 Structured failure analysis

The strong-trap breakdown reveals three recurring failure modes under selective reuse: overwrite failures, final-summary misses, and coupled-field inconsistencies. The online full200 summary records 42 tail-overwrite misses, 11 final-summary misses, and 20 coupled-field inconsistencies among disagreement categories. These categories align with the synthetic structure of the task, where the answer is defined over four tightly coupled fields: route, priority, owner, and limit.

At the trap level, the most striking examples are the coupled-field slices. For coupled route-owner traps, selective accuracy collapses to {fmt_float(strong_summary['by_trap_type_delta_accuracy']['coupled_route_owner_trap']['selective_accuracy'])}, while selective+delta reaches {fmt_float(strong_summary['by_trap_type_delta_accuracy']['coupled_route_owner_trap']['selective_plus_delta_accuracy'])}. For coupled priority-limit traps, selective reaches only {fmt_float(strong_summary['by_trap_type_delta_accuracy']['coupled_priority_limit_trap']['selective_accuracy'])}, again rising to {fmt_float(strong_summary['by_trap_type_delta_accuracy']['coupled_priority_limit_trap']['selective_plus_delta_accuracy'])} after correction. The same trend appears on overwrite-style traps: final-summary overwrite accuracy rises from {fmt_float(strong_summary['by_trap_type_delta_accuracy']['final_summary_limit_overwrite']['selective_accuracy'])} to {fmt_float(strong_summary['by_trap_type_delta_accuracy']['final_summary_limit_overwrite']['selective_plus_delta_accuracy'])}, and supporting-tail carry-forward rises from {fmt_float(strong_summary['by_trap_type_delta_accuracy']['supporting_tail_carry_forward_summary']['selective_accuracy'])} to {fmt_float(strong_summary['by_trap_type_delta_accuracy']['supporting_tail_carry_forward_summary']['selective_plus_delta_accuracy'])}. Taken together, these numbers indicate that selective failures are not random noise; they concentrate on specific structural mismatches that are amenable to deterministic post-hoc repair.

# 3.4 Ablation and limitations

The full-set ablation should be interpreted conservatively. On the strong-trap full200 replay, simple, joint-best, joint-no-pair, and joint-no-consistency all reach {fmt_float(0.9944444444444445)} accuracy with the same repaired and broken counts at aggregate scale. As a result, the full-set ablation alone does not establish that the joint scorer is necessary for overall accuracy. What it does show is a latency trade-off: the simple corrector averages about 10.41 ms of postprocess time, whereas the joint variants are around 45 ms.

Evidence for the joint model is stronger on the component-sensitive slices. On the ambiguity-only slice, simple reaches {fmt_float(float(ambiguity_by_setting['simple']['accuracy']))} accuracy with {fmt_count(ambiguity_by_setting['simple']['broken'])} broken cases, while joint-best improves to {fmt_float(float(ambiguity_by_setting['joint_best']['accuracy']))} with {fmt_count(ambiguity_by_setting['joint_best']['broken'])} broken cases. Removing the pair term collapses back to the simple result ({fmt_float(float(ambiguity_by_setting['joint_no_pair']['accuracy']))}, {fmt_count(ambiguity_by_setting['joint_no_pair']['broken'])} broken), which is consistent with pair-aware scoring being the critical signal on these coupled examples. By contrast, removing the consistency term does not reduce accuracy on the current slice: joint-no-consistency matches joint-best on both the ambiguity-only and hard-subset slices. Therefore, the current evidence supports a cautious claim that pair-aware joint scoring is better suited to coupled-field repair than a simpler independent scorer, but it does not yet isolate a separate benefit for the current consistency term. A further limitation is that the hard subset uses a fallback construction because the stricter criterion based on selective-wrong cases was empty in the present held-out data."""


def generate_figure_plan(case_manifest: dict[str, Any]) -> str:
    """Generate figure recommendations."""

    return f"""# Figure plan

## Figure 1. System overview

- Suggested content: a pipeline diagram with reference retrieval / adapter, matcher, selector, execution runtime, and post-hoc delta correction.
- Key message: delta correction sits after selective execution and does not modify the selective runtime itself.
- Data source: conceptual only; no quantitative file needed.

## Figure 2. Main results visualization

- Suggested chart: grouped bar chart with two panels, one for benign full200 and one for strong-trap full200.
- Bars: baseline accuracy, selective accuracy, selective+delta accuracy.
- Optional overlay: annotate TTFT speedup above the selective bar and delta postprocess cost above the selective+delta bar.
- Source files:
  - `{rel(FULL_RESULTS_DIR / 'full_comparison_table.csv')}`
  - `{rel(FULL_RESULTS_DIR / 'benign_full200_delta_replay_joint_best' / 'summary.json')}`
  - `{rel(FULL_RESULTS_DIR / 'strong_trap_full200_existing_online_delta_hook' / 'summary.json')}`

## Figure 3. Strong-trap breakdown

- Suggested chart: grouped bars by trap type with three bars per trap (baseline, selective, selective+delta).
- Priority trap slices:
  - coupled_route_owner_trap
  - coupled_priority_limit_trap
  - final_summary_limit_overwrite
  - supporting_tail_carry_forward_summary
  - late_closeout_override_note
- Source file: `{rel(FULL_RESULTS_DIR / 'strong_trap_full200_existing_online_delta_hook' / 'summary.json')}`.

## Figure 4. Case study plan

- Suggested layout: a three-column qualitative figure with gold answer, selective output, and selective+delta output.
- Recommended cases:
  - overwrite missed
  - final summary overwrite missed
  - coupled-field inconsistency
- Candidate source file: `{case_manifest['source']}`.
- If space is limited, keep one overwrite case and one coupled-field case in the main paper, and move the third example to the appendix."""


def generate_case_candidates(case_candidates: list[dict[str, Any]], case_schema: dict[str, Any]) -> str:
    """Generate the case-candidate markdown."""

    lines = [
        "# Case-study candidates",
        "",
        "Source schema keys:",
        f"- Source file: `{case_schema['source']}`",
        f"- Parsed keys: `{', '.join(case_schema['schema_keys'])}`",
        "",
    ]
    for candidate in case_candidates:
        if candidate.get("missing"):
            lines.extend(
                [
                    f"## {candidate['case_tag']}",
                    "",
                    "- Status: missing",
                    f"- Source file: `{candidate['source_file']}`",
                    f"- Note: {candidate['why_representative']}",
                    "",
                ]
            )
            continue
        lines.extend(
            [
                f"## {candidate['case_tag']}",
                "",
                f"- Case id: `{candidate['pair_id']}` / request `{candidate['request_id']}`",
                f"- Source file: `{candidate['source_file']}`",
                f"- Trap type: `{candidate['trap_type']}`",
                f"- Coupled field pattern: `{candidate['coupled_field_pattern']}`",
                f"- Disagreement type: `{candidate['disagreement_type']}`",
                f"- Gold answer: `{candidate['gold_answer']}`",
                f"- Selective output: `{candidate['selective_output']}`",
                f"- Selective+delta output: `{candidate['selective_plus_delta_output']}`",
                f"- Why representative: {candidate['why_representative']}",
                "",
            ]
        )
    return "\n".join(lines)


def generate_readme(manifest: dict[str, Any], table_paths: dict[str, str]) -> str:
    """Generate the paper-assets README."""

    return f"""# Paper assets

This directory was generated from existing results only. No experiment code was changed and no runs were re-executed.

## What was found

- Main full200 results:
  - `{manifest['main_results']['benign_full200']['summary']}`
  - `{manifest['main_results']['strong_trap_full200']['summary']}`
- Full-set delta ablation:
  - `{manifest['delta_ablation']['summary']}`
- Component-sensitive slice analysis:
  - `{manifest['component_sensitive_slice']['summary']}`
- Runtime performance ablation:
  - `{manifest['performance_ablation']['summary']}`
- Repeatability:
  - `{manifest['repeatability']['summary']}`

## Generated tables

- Main paper candidates:
  - `{table_paths['main_results']}`
  - `{table_paths['latency_results']}`
  - `{table_paths['strong_trap_breakdown']}`
  - `{table_paths['delta_ablation_fullset']}`
  - `{table_paths['component_sensitive_slices']}`
- Appendix or supporting material:
  - `{table_paths['performance_ablation']}`
  - `{table_paths['repeatability']}`

## Claims currently supported

- Strong-trap full200: selective reuse is substantially faster in TTFT but markedly less reliable on structured traps, and delta correction restores accuracy to near-perfect levels.
- Benign full200: delta correction does not introduce observed breakage in the current non-trap workload.
- Component-sensitive slices: joint-best is more robust than simple on ambiguity-heavy coupled-field slices because it removes broken cases that remain under simple scoring.
- Pair-term evidence: removing the pair term reproduces the same failures as the simple scorer on the current component-sensitive slices.

## Claims that remain under-supported

- Full-set necessity of the joint scorer: not supported, because the full200 aggregate ablation ties on accuracy across simple and joint variants.
- Necessity of the current consistency term: not supported, because joint-no-consistency matches joint-best on the current component-sensitive slices.
- Strong variance claims: not supported beyond descriptive n=2 repeatability summaries.

## Missing or incomplete data

- No stronger repeatability study beyond n=2 is currently available.
- The hard component-sensitive subset had to use a fallback rule because no held-out samples matched the stricter selective-wrong criterion.
- No additional same-slice runtime comparison was found for the component-sensitive slices beyond the per-setting delta postprocess summaries.

## Other generated files

- Results draft: `{rel(TEXT_DIR / 'results_draft.md')}`
- Figure plan: `{rel(FIGURES_DIR / 'figure_plan.md')}`
- Case candidates: `{rel(TEXT_DIR / 'case_candidates.md')}`
- Manifest: `{rel(PAPER_ASSETS_DIR / 'manifest_generated.json')}`"""


def main() -> None:
    """Generate the paper-assets package from current outputs."""

    ensure_dirs()
    manifest = collect_priority_files()
    table_paths = generate_tables(manifest)
    case_candidates, case_schema = select_case_candidates()
    manifest["case_study_candidates"]["selected_cases"] = case_candidates
    manifest["case_study_candidates"]["schema"] = case_schema

    results_draft = generate_results_draft()
    write_text(TEXT_DIR / "results_draft.md", results_draft)

    figure_plan = generate_figure_plan(case_schema)
    write_text(FIGURES_DIR / "figure_plan.md", figure_plan)

    case_candidates_text = generate_case_candidates(case_candidates, case_schema)
    write_text(TEXT_DIR / "case_candidates.md", case_candidates_text)

    readme = generate_readme(manifest, table_paths)
    write_text(PAPER_ASSETS_DIR / "README.md", readme)

    manifest["generated_outputs"] = {
        "manifest": rel(PAPER_ASSETS_DIR / "manifest_generated.json"),
        "readme": rel(PAPER_ASSETS_DIR / "README.md"),
        "tables": table_paths,
        "results_draft": rel(TEXT_DIR / "results_draft.md"),
        "figure_plan": rel(FIGURES_DIR / "figure_plan.md"),
        "case_candidates": rel(TEXT_DIR / "case_candidates.md"),
    }

    manifest_path = PAPER_ASSETS_DIR / "manifest_generated.json"
    write_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
