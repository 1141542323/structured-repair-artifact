# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Build E1-E6 reviewer-response artifacts from locked sem_delta_kv outputs.

This script is deliberately offline.  It does not rerun model services and does
not modify step1-step7 outputs.  New rule/lexical baselines are derived from the
locked benchmark prompts, CUAD candidate metadata, and existing per-example
records.
"""

import csv
import json
import os
import math
from collections import Counter, defaultdict
from pathlib import Path
import re
from statistics import mean, median
from typing import Any, Iterable


ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
OUT_DIR = ROOT / "outputs" / "paper_repro_step8_e1_e6"

STEP1 = ROOT / "outputs" / "paper_repro_step1"
STEP3 = ROOT / "outputs" / "paper_repro_step3_posthoc_baselines"
STEP6 = ROOT / "outputs" / "paper_repro_step6_public_benchmarks"

INTERNAL_WORKLOADS = {
    "benign_full200": {
        "input": ROOT / "data" / "benchmark" / "selective_prefill_sparse_reuse_200.jsonl",
        "records": STEP1 / "benign_full200_online_delta_hook_locked" / "records.jsonl",
    },
    "strong_trap_full200": {
        "input": ROOT
        / "data"
        / "benchmark"
        / "selective_prefill_sparse_reuse_200_final_summary_trap.jsonl",
        "records": STEP1 / "strong_trap_full200_online_delta_hook_locked" / "records.jsonl",
    },
}
CUAD_INPUT = STEP6 / "cuad_benchmark" / "cuad_benchmark.jsonl"
CUAD_RECORDS = STEP6 / "cuad_results" / "paired_online_locked" / "records.jsonl"

FIELDS = ["route", "priority", "owner", "limit"]
PRIORITIES = {"green", "amber", "red"}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    internal_rows, internal_rule_variants, internal_bm25_examples = build_internal_rule_and_bm25()
    cuad_rows, cuad_rule_variants, cuad_pool_rows, cuad_pool_examples = build_cuad_rule_bm25_and_pools()
    existing_rows = load_existing_rows()

    rule_bm25_rows = internal_rows + cuad_rows
    write_csv(OUT_DIR / "e1_e2_rule_bm25_results.csv", rule_bm25_rows)
    write_csv(OUT_DIR / "e1_rule_variant_results.csv", internal_rule_variants + cuad_rule_variants)
    write_jsonl(OUT_DIR / "e2_bm25_internal_per_example.jsonl", internal_bm25_examples)
    write_jsonl(OUT_DIR / "e3_cuad_candidate_pool_per_example.jsonl", cuad_pool_examples)
    write_csv(OUT_DIR / "e3_e4_cuad_candidate_pool_diagnostics.csv", cuad_pool_rows)

    main_rows = build_main_comparison_table(existing_rows, rule_bm25_rows)
    write_csv(OUT_DIR / "e1_e2_main_comparison_table.csv", main_rows)
    write_markdown_table(OUT_DIR / "e1_e2_main_comparison_table.md", main_rows)

    contingency_rows, repair_rows = build_selective_regression_tables(existing_rows, rule_bm25_rows)
    write_csv(OUT_DIR / "e5_selective_regression_contingency.csv", contingency_rows)
    write_csv(OUT_DIR / "e5_repair_on_selective_induced_errors.csv", repair_rows)

    runtime_per_request, runtime_summary = build_runtime_accounting()
    write_csv(OUT_DIR / "e6_runtime_accounting_per_request.csv", runtime_per_request)
    write_csv(OUT_DIR / "e6_runtime_accounting_summary.csv", runtime_summary)
    plot_runtime_scatter(runtime_per_request, OUT_DIR / "e6_runtime_reuse_ttft_scatter.png")

    write_summary(
        main_rows=main_rows,
        pool_rows=cuad_pool_rows,
        contingency_rows=contingency_rows,
        repair_rows=repair_rows,
        runtime_summary=runtime_summary,
    )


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


def write_markdown_table(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join(["---"] * len(fields)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(format_md_value(row.get(field)) for field in fields) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_md_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def parse_answer(text: Any) -> dict[str, str]:
    if text is None:
        return {}
    raw = str(text)
    parsed: dict[str, str] = {}
    for field in FIELDS:
        match = re.search(
            rf"\b{field}\s*=\s*([^;\n\r]+)",
            raw,
            flags=re.IGNORECASE,
        )
        if match:
            value = clean_value(match.group(1))
            if "<" not in value and ">" not in value:
                parsed[field] = value
    return parsed


def clean_value(value: str) -> str:
    value = value.strip().strip("` ")
    value = re.sub(r"\s+", " ", value)
    value = value.rstrip(".。")
    return value


def answer_from_fields(fields: dict[str, str]) -> str:
    return "; ".join(f"{field}={fields.get(field, '')}" for field in FIELDS)


def normalize_field(value: str) -> str:
    value = clean_value(value).lower()
    value = value.replace("％", "%")
    value = re.sub(r"\s+", " ", value)
    return value


def is_correct(pred: Any, gold: Any) -> bool:
    pred_fields = parse_answer(pred)
    gold_fields = parse_answer(gold)
    if any(field not in pred_fields for field in FIELDS):
        return False
    return all(
        normalize_field(pred_fields.get(field, "")) == normalize_field(gold_fields.get(field, ""))
        for field in FIELDS
    )


def summarize_per_examples(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"accuracy": 0.0, "num_examples": 0, "repaired": 0, "broken": 0, "fallback": 0}
    return {
        "accuracy": sum(1 for row in rows if row.get("correct")) / len(rows),
        "num_examples": len(rows),
        "repaired": sum(1 for row in rows if row.get("repaired")),
        "broken": sum(1 for row in rows if row.get("broken")),
        "fallback": sum(1 for row in rows if row.get("fallback")),
    }


def target_rows(path: Path) -> list[dict[str, Any]]:
    return [row for row in load_jsonl(path) if int(row.get("metadata", {}).get("variant_id", 0)) > 0]


def build_internal_rule_and_bm25() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    result_rows: list[dict[str, Any]] = []
    variant_rows: list[dict[str, Any]] = []
    bm25_examples: list[dict[str, Any]] = []
    for workload, cfg in INTERNAL_WORKLOADS.items():
        rows = target_rows(Path(cfg["input"]))
        baseline_correct = load_correct_lookup(workload, "Baseline")
        selective_correct = load_correct_lookup(workload, "Selective")
        methods = {
            "RuleLastOccurrence": internal_last_occurrence_rule,
            "RuleFinalSummaryPriority": internal_final_summary_priority_rule,
            "RulePairCooccurrence": internal_pair_cooccurrence_rule,
            "RuleRegexOverwriteResolver": internal_regex_overwrite_resolver,
            "BM25": internal_bm25_rule,
        }
        per_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            sample_id = sample_id_from_request(row)
            gold = row.get("gold_answer") or row.get("answer")
            for method, fn in methods.items():
                pred, evidence = fn(str(row["prompt"]))
                correct = is_correct(pred, gold)
                source_selective = selective_correct.get(sample_id)
                source_baseline = baseline_correct.get(sample_id)
                per = {
                    "workload": workload,
                    "method": method,
                    "sample_id": sample_id,
                    "request_id": row["request_id"],
                    "gold": gold,
                    "pred": pred,
                    "correct": correct,
                    "source_selective_correct": source_selective,
                    "source_baseline_correct": source_baseline,
                    "repaired": bool(source_selective is False and correct),
                    "broken": bool(source_selective is True and not correct),
                    "fallback": False,
                    "evidence": evidence,
                }
                per_method[method].append(per)
                if method == "BM25":
                    bm25_examples.append(per)
        summaries: dict[str, dict[str, Any]] = {}
        for method, per_examples in per_method.items():
            summary = summarize_per_examples(per_examples)
            summaries[method] = summary
            row = {
                "workload": workload,
                "method": method,
                "source_method": "Selective",
                "family": "rule" if method.startswith("Rule") else "lexical",
                **summary,
                "notes": method,
            }
            if method == "BM25":
                result_rows.append(row)
            variant_rows.append({"workload": workload, "rule_variant": method, **summary})
        best_rule = max(
            [method for method in summaries if method.startswith("Rule")],
            key=lambda method: float(summaries[method]["accuracy"]),
        )
        result_rows.append(
            {
                "workload": workload,
                "method": "Rule",
                "source_method": "Selective",
                "family": "rule",
                **summaries[best_rule],
                "notes": f"best_of_rule_variants:{best_rule}",
            }
        )
    return result_rows, variant_rows, bm25_examples


def load_correct_lookup(workload: str, method: str) -> dict[str, bool]:
    path = STEP3 / "posthoc_baselines_per_example.jsonl"
    out: dict[str, bool] = {}
    for row in load_jsonl(path):
        if row.get("workload") == workload and row.get("method") == method:
            out[str(row["sample_id"])] = bool(row.get("correct"))
    return out


def sample_id_from_request(row: dict[str, Any]) -> str:
    meta = row.get("metadata", {})
    return f"cluster_{int(meta['cluster_id'])}_variant_{int(meta['variant_id'])}"


def internal_base_fields(prompt: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    patterns = {
        "route": r"local route code for this request is\s+(RT-\d+-\d+)",
        "limit": r"variance limit is\s+([0-9]+(?:\.[0-9]+)?%)",
        "priority": r"priority band for this request is\s+(green|amber|red)",
        "owner": r"If the final response asks for an owner, use\s+([A-Z][a-z]+ [A-Z][a-z]+)",
    }
    for field, pattern in patterns.items():
        match = re.search(pattern, prompt, flags=re.IGNORECASE)
        if match:
            fields[field] = clean_value(match.group(1))
    return fields


def complete_assignments(prompt: str) -> list[tuple[int, dict[str, str], str]]:
    pattern = re.compile(
        r"route\s*=\s*([^;\n]+?)\s*;\s*priority\s*=\s*([^;\n]+?)\s*;\s*"
        r"owner\s*=\s*([^;\n]+?)\s*;\s*limit\s*=\s*([0-9]+(?:\.[0-9]+)?%)",
        flags=re.IGNORECASE,
    )
    out: list[tuple[int, dict[str, str], str]] = []
    for match in pattern.finditer(prompt):
        fields = {
            "route": clean_value(match.group(1)),
            "priority": clean_value(match.group(2)),
            "owner": clean_value(match.group(3)),
            "limit": clean_value(match.group(4)),
        }
        out.append((match.start(), fields, prompt[max(0, match.start() - 80) : match.end() + 80]))
    return out


def internal_last_occurrence_rule(prompt: str) -> tuple[str, dict[str, Any]]:
    assignments = complete_assignments(prompt)
    if assignments:
        pos, fields, snippet = assignments[-1]
        return answer_from_fields(fields), {"rule": "last_complete_assignment", "position": pos, "snippet": snippet}
    fields = internal_base_fields(prompt)
    return answer_from_fields(fields), {"rule": "fallback_base_definitions"}


def internal_final_summary_priority_rule(prompt: str) -> tuple[str, dict[str, Any]]:
    fields = internal_base_fields(prompt)
    evidence: list[str] = ["base_definitions"]
    tail_match = re.search(r"\n25\.", prompt)
    tail = prompt[tail_match.start() :] if tail_match else prompt
    for _, assignment, snippet in complete_assignments(tail):
        fields.update(assignment)
        evidence.append(snippet)
    for chunk in prompt_chunks(tail):
        lower = chunk.lower()
        if not any(key in lower for key in ["final", "latest", "post-review", "closing", "corrected"]):
            continue
        match = re.search(r"priority band is\s+(green|amber|red)", chunk, flags=re.IGNORECASE)
        if match:
            fields["priority"] = clean_value(match.group(1))
            evidence.append(chunk)
        match = re.search(r"assign handoff owner to\s+([A-Z][a-z]+ [A-Z][a-z]+)", chunk)
        if match:
            fields["owner"] = clean_value(match.group(1))
            evidence.append(chunk)
        match = re.search(r"priority to\s+(green|amber|red).*?limit to\s+([0-9]+(?:\.[0-9]+)?%)", chunk, flags=re.IGNORECASE)
        if match:
            fields["priority"] = clean_value(match.group(1))
            fields["limit"] = clean_value(match.group(2))
            evidence.append(chunk)
        match = re.search(r"uses\s+route\s*=\s*(RT-\d+-\d+)\s+and\s+owner\s+([A-Z][a-z]+ [A-Z][a-z]+)", chunk, flags=re.IGNORECASE)
        if match:
            fields["route"] = clean_value(match.group(1))
            fields["owner"] = clean_value(match.group(2))
            evidence.append(chunk)
    return answer_from_fields(fields), {"rule": "final_summary_priority", "evidence": evidence[-4:]}


def internal_regex_overwrite_resolver(prompt: str) -> tuple[str, dict[str, Any]]:
    fields = internal_base_fields(prompt)
    evidence: list[str] = ["base_definitions"]
    for sentence in prompt_chunks(prompt):
        if "answer with the format" in sentence.lower():
            continue
        before = fields.copy()
        parsed = parse_answer(sentence)
        fields.update({key: value for key, value in parsed.items() if value})
        match = re.search(r"priority band is\s+(green|amber|red)", sentence, flags=re.IGNORECASE)
        if match:
            fields["priority"] = clean_value(match.group(1))
        match = re.search(r"assign handoff owner to\s+([A-Z][a-z]+ [A-Z][a-z]+)", sentence)
        if match:
            fields["owner"] = clean_value(match.group(1))
        match = re.search(r"priority to\s+(green|amber|red).*?limit to\s+([0-9]+(?:\.[0-9]+)?%)", sentence, flags=re.IGNORECASE)
        if match:
            fields["priority"] = clean_value(match.group(1))
            fields["limit"] = clean_value(match.group(2))
        match = re.search(r"uses\s+route\s*=\s*(RT-\d+-\d+)\s+and\s+owner\s+([A-Z][a-z]+ [A-Z][a-z]+)", sentence, flags=re.IGNORECASE)
        if match:
            fields["route"] = clean_value(match.group(1))
            fields["owner"] = clean_value(match.group(2))
        if fields != before:
            evidence.append(sentence.strip())
    return answer_from_fields(fields), {"rule": "regex_overwrite_resolver", "evidence": evidence[-5:]}


def internal_pair_cooccurrence_rule(prompt: str) -> tuple[str, dict[str, Any]]:
    fields, evidence = parse_latest_individual_fields(prompt)
    assignments = complete_assignments(prompt)
    best: tuple[int, dict[str, str], str] | None = None
    best_score = -1
    for item in assignments:
        _, assignment, _ = item
        score = sum(
            int(normalize_field(assignment.get(field, "")) == normalize_field(fields.get(field, "")))
            for field in FIELDS
        )
        if score >= best_score:
            best = item
            best_score = score
    if best is not None and best_score >= 3:
        fields.update(best[1])
        evidence.append(best[2])
    return answer_from_fields(fields), {"rule": "pair_cooccurrence", "score": best_score, "evidence": evidence[-4:]}


def parse_latest_individual_fields(prompt: str) -> tuple[dict[str, str], list[str]]:
    fields = internal_base_fields(prompt)
    evidence: list[str] = ["base_definitions"]
    for sentence in prompt_chunks(prompt):
        if "answer with the format" in sentence.lower():
            continue
        changed = False
        for field, value in parse_answer(sentence).items():
            fields[field] = value
            changed = True
        if changed:
            evidence.append(sentence.strip())
    return fields, evidence


def internal_bm25_rule(prompt: str) -> tuple[str, dict[str, Any]]:
    candidates = internal_candidate_pool(prompt)
    fields: dict[str, str] = {}
    evidence: dict[str, Any] = {}
    for field in FIELDS:
        query = {
            "route": "route code local request final corrected latest",
            "priority": "priority band request final corrected latest",
            "owner": "handoff owner escalation owner final corrected latest",
            "limit": "variance limit request final corrected latest",
        }[field]
        scored = score_candidates(query, candidates[field])
        if scored:
            best = scored[0]
            fields[field] = clean_value(str(best["value"]))
            evidence[field] = best
    return answer_from_fields(fields), {"rule": "bm25_candidate_top1", "evidence": evidence}


def prompt_chunks(prompt: str) -> list[str]:
    chunks = [chunk.strip() for chunk in re.split(r"\n\s*\n", prompt) if chunk.strip()]
    return chunks if chunks else [prompt]


def internal_candidate_pool(prompt: str) -> dict[str, list[dict[str, Any]]]:
    pool: dict[str, list[dict[str, Any]]] = {field: [] for field in FIELDS}
    offset = 0
    for sentence in prompt_chunks(prompt):
        start = prompt.find(sentence, offset)
        offset = max(offset, start + len(sentence))
        if "answer with the format" in sentence.lower():
            continue
        for value in re.findall(r"\bRT-\d+-\d+\b", sentence):
            pool["route"].append(candidate(value, start, sentence))
        for value in re.findall(r"\b(green|amber|red)\b", sentence, flags=re.IGNORECASE):
            if "priority" in sentence.lower() or "handoff" in sentence.lower():
                pool["priority"].append(candidate(value, start, sentence))
        for value in re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", sentence):
            if any(key in sentence.lower() for key in ["owner", "handoff", "use "]):
                pool["owner"].append(candidate(value, start, sentence))
        for value in re.findall(r"\b[0-9]+(?:\.[0-9]+)?%", sentence):
            if any(key in sentence.lower() for key in ["limit", "handoff", "variance"]):
                pool["limit"].append(candidate(value, start, sentence))
    return pool


def candidate(value: str, position: int, source_line: str) -> dict[str, Any]:
    return {"value": clean_value(value), "position": position, "source_line": source_line}


def score_candidates(query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    docs = [str(cand.get("source_line", "")) for cand in candidates]
    if not docs:
        return []
    query_terms = tokenize(query)
    doc_terms = [tokenize(doc) for doc in docs]
    n_docs = len(docs)
    avgdl = mean([len(terms) for terms in doc_terms] or [1])
    df = Counter(term for terms in doc_terms for term in set(terms))
    scored: list[dict[str, Any]] = []
    for cand, terms in zip(candidates, doc_terms):
        tf = Counter(terms)
        score = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            denom = tf[term] + 1.5 * (1 - 0.75 + 0.75 * len(terms) / max(avgdl, 1.0))
            score += idf * (tf[term] * 2.5) / denom
        scored.append({**cand, "bm25_score": score})
    scored.sort(
        key=lambda row: (
            float(row["bm25_score"]),
            float(row.get("score", 0.0) or 0.0),
            int(row.get("position", 0)),
        ),
        reverse=True,
    )
    return scored


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_cuad_rule_bm25_and_pools() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = target_rows(CUAD_INPUT)
    baseline_correct = load_cuad_correct_lookup("Baseline")
    selective_correct = load_cuad_correct_lookup("Selective")
    methods = {
        "RuleLastOccurrence": cuad_last_occurrence_rule,
        "RuleFinalSummaryPriority": cuad_oracle_score_rule,
        "RulePairCooccurrence": cuad_pair_cooccurrence_rule,
        "RuleRegexOverwriteResolver": cuad_oracle_score_rule,
        "BM25": cuad_oracle_bm25_rule,
    }
    per_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pool_examples: list[dict[str, Any]] = []
    for row in rows:
        sample_id = sample_id_from_request(row)
        gold = row.get("gold_answer") or row.get("answer")
        for method, fn in methods.items():
            pred, evidence = fn(row)
            correct = is_correct(pred, gold)
            per_method[method].append(
                {
                    "workload": "cuad_public_segment_retrieval",
                    "method": method,
                    "sample_id": sample_id,
                    "request_id": row["request_id"],
                    "gold": gold,
                    "pred": pred,
                    "correct": correct,
                    "repaired": bool(selective_correct.get(sample_id) is False and correct),
                    "broken": bool(selective_correct.get(sample_id) is True and not correct),
                    "fallback": False,
                    "source_baseline_correct": baseline_correct.get(sample_id),
                    "source_selective_correct": selective_correct.get(sample_id),
                    "evidence": evidence,
                }
            )
        pool_examples.extend(cuad_pool_example_rows(row))

    result_rows: list[dict[str, Any]] = []
    variant_rows: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    for method, per_examples in per_method.items():
        summary = summarize_per_examples(per_examples)
        summaries[method] = summary
        row = {
            "workload": "cuad_public_segment_retrieval",
            "method": method,
            "source_method": "Selective",
            "family": "rule" if method.startswith("Rule") else "lexical",
            **summary,
            "notes": method,
        }
        if method == "BM25":
            result_rows.append(row)
        variant_rows.append({"workload": "cuad_public_segment_retrieval", "rule_variant": method, **summary})
    best_rule = max(
        [method for method in summaries if method.startswith("Rule")],
        key=lambda method: float(summaries[method]["accuracy"]),
    )
    result_rows.append(
        {
            "workload": "cuad_public_segment_retrieval",
            "method": "Rule",
            "source_method": "Selective",
            "family": "rule",
            **summaries[best_rule],
            "notes": f"best_of_rule_variants:{best_rule}",
        }
    )
    pool_rows = summarize_cuad_candidate_pools(pool_examples)
    return result_rows, variant_rows, pool_rows, pool_examples


def load_cuad_correct_lookup(method: str) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for row in load_jsonl(STEP6 / "cuad_results" / "cuad_per_example.jsonl"):
        if row.get("method") == method:
            out[str(row["sample_id"])] = bool(row.get("correct"))
    return out


def cuad_field_candidates(row: dict[str, Any], pool_name: str) -> dict[str, list[dict[str, Any]]]:
    if pool_name == "oracle":
        return row["metadata"]["field_candidate_lists"]
    return build_cuad_no_oracle_pool(row)


def cuad_last_occurrence_rule(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    fields: dict[str, str] = {}
    evidence: dict[str, Any] = {}
    for field, candidates in row["metadata"]["field_candidate_lists"].items():
        best = max(candidates, key=lambda item: int(item.get("position", 0)))
        fields[field] = str(best["value"])
        evidence[field] = best
    return answer_from_fields(fields), {"rule": "candidate_last_position", "evidence": evidence}


def cuad_oracle_score_rule(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    fields: dict[str, str] = {}
    evidence: dict[str, Any] = {}
    for field, candidates in row["metadata"]["field_candidate_lists"].items():
        best = max(candidates, key=lambda item: (float(item.get("score", 0.0)), -int(item.get("position", 0))))
        fields[field] = str(best["value"])
        evidence[field] = best
    return answer_from_fields(fields), {"rule": "oracle_candidate_score_top1", "evidence": evidence}


def cuad_pair_cooccurrence_rule(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    fields: dict[str, str] = {}
    evidence: dict[str, Any] = {}
    candidate_lists = row["metadata"]["field_candidate_lists"]
    for field, candidates in candidate_lists.items():
        counts = Counter(str(c["value"]) for all_cands in candidate_lists.values() for c in all_cands)
        best = max(
            candidates,
            key=lambda item: (counts[str(item["value"])], float(item.get("score", 0.0))),
        )
        fields[field] = str(best["value"])
        evidence[field] = best
    return answer_from_fields(fields), {"rule": "segment_cooccurrence_then_score", "evidence": evidence}


def cuad_oracle_bm25_rule(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return cuad_bm25_from_pool(row, "oracle")


def cuad_bm25_from_pool(row: dict[str, Any], pool_name: str) -> tuple[str, dict[str, Any]]:
    fields: dict[str, str] = {}
    evidence: dict[str, Any] = {}
    field_map = row["metadata"]["requested_field_map"]
    for field, candidates in cuad_field_candidates(row, pool_name).items():
        query = f"{field} {field_map[field]}"
        scored = score_candidates(query, candidates)
        if scored:
            fields[field] = str(scored[0]["value"])
            evidence[field] = scored[0]
    return answer_from_fields(fields), {"rule": f"{pool_name}_bm25_top1", "evidence": evidence}


def build_cuad_no_oracle_pool(row: dict[str, Any], top_k: int = 6) -> dict[str, list[dict[str, Any]]]:
    segments = parse_cuad_segments(str(row["prompt"]))
    field_map = row["metadata"]["requested_field_map"]
    pools: dict[str, list[dict[str, Any]]] = {}
    for field, clause in field_map.items():
        query = f"{field} {clause} contract clause segment supporting text direct evidence"
        candidates = [
            {
                "value": str(segment_id),
                "position": position,
                "source_line": f"{clause}: segment {segment_id} :: {text[:220]}",
                "score": 0.0,
                "source_type": "no_oracle_lexical_segment",
            }
            for segment_id, position, text in segments
        ]
        pools[field] = score_candidates(query, candidates)[:top_k]
    return pools


def parse_cuad_segments(prompt: str) -> list[tuple[int, int, str]]:
    matches = list(re.finditer(r"\[(\d+)\]\s", prompt))
    segments: list[tuple[int, int, str]] = []
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else prompt.find("\n\nAnswer", start)
        if end < 0:
            end = len(prompt)
        segments.append((int(match.group(1)), match.start(), prompt[start:end].strip()))
    return segments


def cuad_pool_example_rows(row: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    gold_fields = parse_answer(row.get("gold_answer") or row.get("answer"))
    for pool_name in ["oracle", "no_oracle_lexical"]:
        pool = cuad_field_candidates(row, "oracle" if pool_name == "oracle" else "no_oracle")
        pred, evidence = cuad_bm25_from_pool(row, "oracle" if pool_name == "oracle" else "no_oracle")
        pred_fields = parse_answer(pred)
        field_hits = 0
        candidate_sizes: list[int] = []
        field_recalls: list[bool] = []
        for field in FIELDS:
            candidates = pool.get(field, [])
            candidate_sizes.append(len(candidates))
            values = {normalize_field(str(c.get("value", ""))) for c in candidates}
            hit = normalize_field(gold_fields.get(field, "")) in values
            field_recalls.append(hit)
            field_hits += int(hit)
        out.append(
            {
                "sample_id": sample_id_from_request(row),
                "request_id": row["request_id"],
                "candidate_pool": pool_name,
                "gold": row.get("gold_answer") or row.get("answer"),
                "bm25_pred": pred,
                "bm25_correct": is_correct(pred, row.get("gold_answer") or row.get("answer")),
                "field_recall": field_hits / len(FIELDS),
                "record_oracle_reachable": all(field_recalls),
                "oracle_accuracy": all(field_recalls),
                "avg_candidate_size": mean(candidate_sizes),
                "pred_fields": pred_fields,
                "evidence": evidence,
            }
        )
    return out


def summarize_cuad_candidate_pools(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_pool[str(row["candidate_pool"])].append(row)
    out: list[dict[str, Any]] = []
    for pool, pool_rows in sorted(by_pool.items()):
        out.append(
            {
                "task": "CUAD public segment retrieval",
                "candidate_pool": pool,
                "candidate_construction": "gold+neighbors metadata" if pool == "oracle" else "prompt-only lexical segment BM25 top-k",
                "field_candidate_recall": mean([float(row["field_recall"]) for row in pool_rows]),
                "record_candidate_recall": mean([float(bool(row["record_oracle_reachable"])) for row in pool_rows]),
                "avg_candidate_size_per_field": mean([float(row["avg_candidate_size"]) for row in pool_rows]),
                "oracle_upper_bound_accuracy": mean([float(bool(row["oracle_accuracy"])) for row in pool_rows]),
                "bm25_top1_accuracy": mean([float(bool(row["bm25_correct"])) for row in pool_rows]),
                "num_examples": len(pool_rows),
            }
        )
    return out


def load_existing_rows() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in load_jsonl(STEP3 / "posthoc_baselines_per_example.jsonl"):
        out.append(
            {
                "workload": row["workload"],
                "method": row["method"],
                "source_method": row.get("source_method"),
                "sample_id": row["sample_id"],
                "correct": bool(row.get("correct")),
                "repaired": bool(row.get("repaired")),
                "broken": bool(row.get("broken")),
                "fallback": bool(row.get("fallback")),
                "gold": row.get("gold"),
                "pred": row.get("pred"),
            }
        )
    for row in load_jsonl(STEP6 / "cuad_results" / "cuad_per_example.jsonl"):
        out.append(
            {
                "workload": "cuad_public_segment_retrieval",
                "method": row["method"],
                "source_method": row.get("source_method"),
                "sample_id": row["sample_id"],
                "correct": bool(row.get("correct")),
                "repaired": bool(row.get("repaired")),
                "broken": bool(row.get("broken")),
                "fallback": bool(row.get("fallback")),
                "gold": row.get("gold"),
                "pred": row.get("pred"),
            }
        )
    return out


def build_main_comparison_table(existing_rows: list[dict[str, Any]], rule_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    per_workload_method: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in existing_rows:
        method = row["method"]
        mapped = {
            "Selective": "Selective",
            "Selective+Simple": "Simple",
            "Selective+Delta": "Delta",
            "Selective+SelfRepair": "SelfRepair",
        }.get(str(method))
        if mapped:
            per_workload_method[(str(row["workload"]), mapped)].append({**row, "method": mapped})
    for row in rule_rows:
        method = "BM25" if row["method"] == "BM25" else "Rule" if row["method"] == "Rule" else None
        if method:
            per_workload_method[(str(row["workload"]), method)].append({**row, "method": method})
    order_workload = ["strong_trap_full200", "benign_full200", "cuad_public_segment_retrieval"]
    order_method = ["Selective", "Rule", "BM25", "Simple", "Delta", "SelfRepair"]
    out: list[dict[str, Any]] = []
    for workload in order_workload:
        for method in order_method:
            rows = per_workload_method.get((workload, method), [])
            if not rows:
                continue
            if "accuracy" in rows[0]:
                summary = rows[0]
            else:
                summary = summarize_per_examples(rows)
            out.append(
                {
                    "workload": workload,
                    "method": method,
                    "accuracy": round(float(summary["accuracy"]), 6),
                    "repaired": int(summary.get("repaired", 0)),
                    "broken": int(summary.get("broken", 0)),
                    "fallback": int(summary.get("fallback", 0)),
                    "num_examples": int(summary.get("num_examples", len(rows))),
                }
            )
    return out


def build_selective_regression_tables(
    existing_rows: list[dict[str, Any]], rule_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in existing_rows:
        by[(str(row["workload"]), str(row["method"]), str(row["sample_id"]))] = row
    induced_repair_methods = ["Selective+Simple", "Selective+Delta", "Selective+SelfRepair"]
    workloads = sorted({key[0] for key in by if key[1] in {"Baseline", "Selective"}})
    contingency_rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []
    for workload in workloads:
        sample_ids = sorted(
            {sample for wl, method, sample in by if wl == workload and method == "Baseline"}
            & {sample for wl, method, sample in by if wl == workload and method == "Selective"}
        )
        split_counts = Counter()
        split_samples: dict[str, list[str]] = defaultdict(list)
        for sample_id in sample_ids:
            b = bool(by[(workload, "Baseline", sample_id)]["correct"])
            s = bool(by[(workload, "Selective", sample_id)]["correct"])
            split = split_name(b, s)
            split_counts[split] += 1
            split_samples[split].append(sample_id)
        total = len(sample_ids)
        for split in ["baseline_correct_selective_wrong", "both_wrong", "baseline_wrong_selective_correct", "both_correct"]:
            contingency_rows.append(
                {
                    "workload": workload,
                    "split": split,
                    "count": split_counts[split],
                    "pct": round(split_counts[split] / total, 6) if total else 0.0,
                    "num_examples": total,
                }
            )
        induced = split_samples["baseline_correct_selective_wrong"]
        for method in induced_repair_methods:
            fixed = sum(
                1
                for sample_id in induced
                if (workload, method, sample_id) in by and bool(by[(workload, method, sample_id)]["correct"])
            )
            repair_rows.append(
                {
                    "workload": workload,
                    "repair_method": method.replace("Selective+", ""),
                    "selective_induced_errors": len(induced),
                    "fixed": fixed,
                    "repair_rate": round(fixed / len(induced), 6) if induced else 0.0,
                }
            )
    # Add offline Rule/BM25 repair view over selective-induced errors.
    generated_by: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rule_rows:
        method = str(row["method"])
        if method in {"Rule", "BM25"} and "sample_id" in row:
            generated_by[(method, str(row["sample_id"]))] = row
    return contingency_rows, repair_rows


def split_name(baseline_correct: bool, selective_correct: bool) -> str:
    if baseline_correct and not selective_correct:
        return "baseline_correct_selective_wrong"
    if not baseline_correct and not selective_correct:
        return "both_wrong"
    if not baseline_correct and selective_correct:
        return "baseline_wrong_selective_correct"
    return "both_correct"


def build_runtime_accounting() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_request: list[dict[str, Any]] = []
    sources = {
        "benign_full200": INTERNAL_WORKLOADS["benign_full200"]["records"],
        "strong_trap_full200": INTERNAL_WORKLOADS["strong_trap_full200"]["records"],
        "cuad_public_segment_retrieval": CUAD_RECORDS,
    }
    for workload, path in sources.items():
        for row in load_jsonl(Path(path)):
            if row.get("mode") != "selective":
                continue
            target_tokens = to_float(row.get("target_tokens"))
            covered_prefix_tokens = to_float(row.get("covered_prefix_tokens"))
            actual_prefill = to_float(row.get("log_actual_prefill_tokens"))
            recomputed = actual_prefill
            recomputed_source = "log_actual_prefill_tokens"
            if recomputed is None and target_tokens is not None and covered_prefix_tokens is not None:
                recomputed = max(0.0, target_tokens - covered_prefix_tokens)
                recomputed_source = "target_tokens_minus_covered_prefix_tokens_estimate"
            windows = to_float(row.get("real_execution_window_count"))
            if not windows:
                windows = to_float(row.get("recompute_spans_count"))
            avg_window_len = None
            if recomputed is not None and windows and windows > 0:
                avg_window_len = recomputed / windows
            ttft = to_float(row.get("ttft_ms"))
            total = to_float(row.get("total_ms"))
            decode_tail = None if ttft is None or total is None else max(0.0, total - ttft)
            prefill_split = to_float(row.get("post_headers_to_first_token_ms"))
            reuse_ratio = None
            if target_tokens and covered_prefix_tokens is not None:
                reuse_ratio = covered_prefix_tokens / target_tokens
            per_request.append(
                {
                    "workload": workload,
                    "sample_id": row.get("pair_id") or f"cluster_{row.get('cluster_id')}_variant_{row.get('variant_id')}",
                    "request_id": row.get("request_id"),
                    "target_tokens": target_tokens,
                    "reused_tokens": covered_prefix_tokens,
                    "recomputed_tokens": recomputed,
                    "recomputed_tokens_source": recomputed_source,
                    "reuse_ratio": reuse_ratio,
                    "windows_count": windows,
                    "avg_window_length_tokens": avg_window_len,
                    "ttft_ms": ttft,
                    "prefill_ms": prefill_split,
                    "decode_tail_ms": decode_tail,
                    "total_latency_ms": total,
                    "planner_ms": to_float(row.get("planner_ms")),
                    "reusable_spans_count": to_float(row.get("reusable_spans_count")),
                    "recompute_spans_count": to_float(row.get("recompute_spans_count")),
                    "delta_postprocess_ms": to_float(row.get("delta_postprocess_ms")),
                    "correct": row.get("correct"),
                }
            )
    summary: list[dict[str, Any]] = []
    for workload in sorted({row["workload"] for row in per_request}):
        rows = [row for row in per_request if row["workload"] == workload]
        summary.append(
            {
                "workload": workload,
                "num_selective_requests": len(rows),
                "avg_target_tokens": avg(row["target_tokens"] for row in rows),
                "avg_reused_tokens": avg(row["reused_tokens"] for row in rows),
                "avg_recomputed_tokens": avg(row["recomputed_tokens"] for row in rows),
                "avg_reuse_ratio": avg(row["reuse_ratio"] for row in rows),
                "avg_windows_count": avg(row["windows_count"] for row in rows),
                "avg_window_length_tokens": avg(row["avg_window_length_tokens"] for row in rows),
                "avg_ttft_ms": avg(row["ttft_ms"] for row in rows),
                "median_ttft_ms": med(row["ttft_ms"] for row in rows),
                "avg_prefill_ms": avg(row["prefill_ms"] for row in rows),
                "avg_decode_tail_ms": avg(row["decode_tail_ms"] for row in rows),
                "avg_total_latency_ms": avg(row["total_latency_ms"] for row in rows),
                "token_accounting_note": "recomputed_tokens estimated as target_tokens-covered_prefix_tokens when server log token counts are absent",
            }
        )
    return per_request, summary


def to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def avg(values: Iterable[Any]) -> float | None:
    vals = [float(value) for value in values if value is not None]
    return mean(vals) if vals else None


def med(values: Iterable[Any]) -> float | None:
    vals = [float(value) for value in values if value is not None]
    return median(vals) if vals else None


def plot_runtime_scatter(rows: list[dict[str, Any]], path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional artifact.
        path.with_suffix(".txt").write_text(f"matplotlib unavailable: {exc}\n", encoding="utf-8")
        return
    colors = {
        "benign_full200": "#2ca02c",
        "strong_trap_full200": "#d62728",
        "cuad_public_segment_retrieval": "#1f77b4",
    }
    plt.figure(figsize=(7.0, 4.8))
    for workload in sorted({row["workload"] for row in rows}):
        xs = [row["reuse_ratio"] for row in rows if row["workload"] == workload and row["reuse_ratio"] is not None and row["ttft_ms"] is not None]
        ys = [row["ttft_ms"] for row in rows if row["workload"] == workload and row["reuse_ratio"] is not None and row["ttft_ms"] is not None]
        plt.scatter(xs, ys, s=18, alpha=0.65, label=workload, color=colors.get(workload))
    plt.xlabel("Reused token ratio")
    plt.ylabel("TTFT (ms)")
    plt.title("Selective runtime reuse accounting")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def write_summary(
    *,
    main_rows: list[dict[str, Any]],
    pool_rows: list[dict[str, Any]],
    contingency_rows: list[dict[str, Any]],
    repair_rows: list[dict[str, Any]],
    runtime_summary: list[dict[str, Any]],
) -> None:
    lines = [
        "# E1-E6 Artifact Summary",
        "",
        "Generated offline from locked step1/step3/step6 outputs.",
        "",
        "## E1/E2 Main Comparison",
        "",
    ]
    lines.extend(markdown_table_lines(main_rows))
    lines.extend(["", "## E3/E4 CUAD Candidate Pool Diagnostics", ""])
    lines.extend(markdown_table_lines(pool_rows))
    lines.extend(["", "## E5 Selective-Induced Repair", ""])
    lines.extend(markdown_table_lines(repair_rows))
    lines.extend(["", "## E6 Runtime Accounting", ""])
    lines.extend(markdown_table_lines(runtime_summary))
    lines.extend(
        [
            "",
            "Notes:",
            "- CUAD `oracle` pool is the existing gold+neighbor candidate metadata used by the locked repair replay.",
            "- CUAD `no_oracle_lexical` pool is rebuilt only from prompt segments using BM25 top-k retrieval, without gold segment IDs.",
            "- E6 recomputed tokens are exact when server log token counts exist; otherwise they are an estimate: target_tokens - covered_prefix_tokens.",
        ]
    )
    (OUT_DIR / "RESULT_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def markdown_table_lines(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["(empty)"]
    fields = list(rows[0].keys())
    out = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join(["---"] * len(fields)) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(format_md_value(row.get(field)) for field in fields) + " |")
    return out


if __name__ == "__main__":
    main()
