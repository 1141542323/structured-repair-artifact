# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Build offline delta-model training pairs from sparse-reuse outputs."""

# Standard
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Optional


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Local
from delta_prompt.structured_delta import (  # noqa: E402
    build_override_labels,
    extract_prompt_field_candidates,
    extract_prompt_field_candidate_lists,
    is_correct_answer,
    parse_structured_fields,
)
from train.delta_dataset_utils import (  # noqa: E402
    coupled_field_pattern,
    field_pattern_signature,
    lexical_template_signature,
    primary_trap_type,
    trap_signature,
)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--augment-variants",
        type=int,
        default=0,
        help="Number of deterministic tail-template variants to add per sample.",
    )
    return parser.parse_args()


def main() -> None:
    """Build a delta edit-pair jsonl file."""

    args = parse_args()
    input_rows = _load_jsonl(args.input)
    records = _load_jsonl(args.records)
    rows_by_request = {str(row["request_id"]): row for row in input_rows}
    reference_by_cluster = _reference_rows_by_cluster(input_rows)
    records_by_pair = _records_by_pair(records)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.summary or args.output.with_suffix(".summary.json")

    written = 0
    base_written = 0
    augmented_written = 0
    skipped = Counter()
    label_counter = Counter()
    trap_counter = Counter()
    field_pattern_counter = Counter()
    lexical_template_counter = Counter()
    template_id_counter = Counter()
    coupled_pattern_counter = Counter()
    with args.output.open("w", encoding="utf-8") as out:
        for pair_id, pair_records in sorted(records_by_pair.items()):
            baseline = pair_records.get("baseline")
            selective = pair_records.get("selective")
            if baseline is None or selective is None:
                skipped["missing_baseline_or_selective"] += 1
                continue
            request_id = str(selective.get("request_id") or baseline.get("request_id"))
            target_row = rows_by_request.get(request_id)
            if target_row is None:
                skipped["missing_target_row"] += 1
                continue
            cluster_id = int(target_row.get("metadata", {}).get("cluster_id", 0))
            reference_row = reference_by_cluster.get(cluster_id)
            if reference_row is None:
                skipped["missing_reference_row"] += 1
                continue

            sample = _build_sample(
                pair_id=pair_id,
                target_row=target_row,
                reference_row=reference_row,
                baseline=baseline,
                selective=selective,
            )
            variants = [sample]
            variants.extend(_augment_sample_variants(sample, args.augment_variants))
            for variant in variants:
                _finalize_sample(variant)
                label_counter.update(
                    field
                    for field, value in variant["override_labels"].items()
                    if float(value) > 0.0
                )
                trap_counter.update(variant.get("target_trap_types", []))
                field_pattern_counter[variant["field_pattern_signature"]] += 1
                lexical_template_counter[variant["lexical_template_signature"]] += 1
                template_id_counter[str(variant.get("template_id", "unknown"))] += 1
                coupled_pattern_counter[str(variant.get("coupled_field_pattern", "none"))] += 1
                out.write(json.dumps(variant, ensure_ascii=False) + "\n")
                written += 1
                if variant.get("synthetic_delta_variant"):
                    augmented_written += 1
                else:
                    base_written += 1
                if args.max_samples is not None and written >= args.max_samples:
                    break
            if args.max_samples is not None and written >= args.max_samples:
                break

    summary = {
        "input": str(args.input),
        "records": str(args.records),
        "output": str(args.output),
        "num_samples": written,
        "num_base_samples": base_written,
        "num_augmented_samples": augmented_written,
        "augment_variants": args.augment_variants,
        "skipped": dict(skipped),
        "positive_override_labels": dict(label_counter),
        "target_trap_type_counts": dict(trap_counter),
        "field_pattern_signature_counts": dict(field_pattern_counter),
        "coupled_field_pattern_counts": dict(coupled_pattern_counter),
        "lexical_template_signature_count": len(lexical_template_counter),
        "template_id_counts": dict(template_id_counter),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def _reference_rows_by_cluster(
    rows: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    references: dict[int, dict[str, Any]] = {}
    for row in rows:
        metadata = row.get("metadata", {})
        cluster_id = int(metadata.get("cluster_id", 0))
        variant_id = int(metadata.get("variant_id", row.get("index", 0)))
        if variant_id == 0:
            references[cluster_id] = row
    return references


def _records_by_pair(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for record in records:
        mode = record.get("mode")
        if mode not in {"baseline", "selective"}:
            continue
        pair_id = _pair_id(record)
        if pair_id is None:
            continue
        pairs.setdefault(pair_id, {})[str(mode)] = record
    return pairs


def _pair_id(record: dict[str, Any]) -> Optional[str]:
    pair_id = record.get("pair_id")
    if pair_id:
        return str(pair_id)
    cluster_id = record.get("cluster_id")
    variant_id = record.get("variant_id")
    if cluster_id is None or variant_id is None:
        return None
    return f"cluster_{cluster_id}_variant_{variant_id}"


def _build_sample(
    *,
    pair_id: str,
    target_row: dict[str, Any],
    reference_row: dict[str, Any],
    baseline: dict[str, Any],
    selective: dict[str, Any],
) -> dict[str, Any]:
    metadata = target_row.get("metadata", {})
    prompt = str(target_row.get("prompt", ""))
    candidates = extract_prompt_field_candidates(prompt)
    candidate_lists = extract_prompt_field_candidate_lists(prompt)
    target_for_delta = (
        target_row.get("gold_answer")
        or target_row.get("answer")
        or baseline.get("output_text")
    )
    return {
        "sample_id": pair_id,
        "pair_id": pair_id,
        "cluster_id": metadata.get("cluster_id"),
        "variant_id": metadata.get("variant_id"),
        "request_id": target_row.get("request_id"),
        "reference_request_id": reference_row.get("request_id"),
        "reference_prompt": reference_row.get("prompt"),
        "target_prompt": target_row.get("prompt"),
        "reference_answer": reference_row.get("gold_answer")
        or reference_row.get("answer"),
        "gold_answer": target_row.get("gold_answer") or target_row.get("answer"),
        "target_for_delta": target_for_delta,
        "selective_output": selective.get("output_text"),
        "baseline_output": baseline.get("output_text"),
        "selective_finish_reason": selective.get("finish_reason"),
        "baseline_finish_reason": baseline.get("finish_reason"),
        "reusable_spans": selective.get("reusable_spans", []),
        "recompute_spans": selective.get("recompute_spans", []),
        "planner_metadata": {
            "planner_ms": selective.get("planner_ms"),
            "reusable_spans_count": selective.get("reusable_spans_count"),
            "recompute_spans_count": selective.get("recompute_spans_count"),
            "execution_mode": selective.get("execution_mode"),
            "execution_batching_mode": selective.get("execution_batching_mode"),
        },
        "target_trap_types": list(
            metadata.get("adversarial_trap_types")
            or selective.get("target_trap_types")
            or []
        ),
        "template_id": "base",
        "prompt_field_candidates": {
            field: {
                "value": candidate.value,
                "position": candidate.position,
                "score": candidate.score,
                "source_line": candidate.source_line,
                "occurrence_count": candidate.occurrence_count,
            }
            for field, candidate in candidates.items()
        },
        "prompt_field_candidate_lists": {
            field: [
                {
                    "value": candidate.value,
                    "position": candidate.position,
                    "score": candidate.score,
                    "source_line": candidate.source_line,
                    "occurrence_count": candidate.occurrence_count,
                    "source_type": candidate.source_type,
                }
                for candidate in field_candidates
            ]
            for field, field_candidates in candidate_lists.items()
        },
        "candidate_source": _candidate_source_summary(candidate_lists),
        "candidate_source_details": _candidate_source_details(candidate_lists),
        "selective_fields": parse_structured_fields(selective.get("output_text")),
        "baseline_fields": parse_structured_fields(baseline.get("output_text")),
        "gold_fields": parse_structured_fields(target_for_delta),
        "synthetic_delta_variant": None,
    }


def _finalize_sample(sample: dict[str, Any]) -> None:
    labels = build_override_labels(sample)
    sample["override_labels"] = {
        field: labels[idx]
        for idx, field in enumerate(("route", "priority", "owner", "limit"))
    }
    sample["selective_correct"] = is_correct_answer(
        sample["selective_output"],
        sample.get("gold_answer"),
    )
    sample["baseline_correct"] = is_correct_answer(
        sample["baseline_output"],
        sample.get("gold_answer"),
    )
    sample["field_pattern_signature"] = field_pattern_signature(sample)
    sample["coupled_field_pattern"] = coupled_field_pattern(sample)
    sample["primary_trap_type"] = primary_trap_type(sample)
    sample["trap_signature"] = trap_signature(sample)
    sample["lexical_template_signature"] = lexical_template_signature(sample)


def _candidate_source_summary(candidate_lists: dict[str, list[Any]]) -> dict[str, list[str]]:
    return {
        field: sorted({str(candidate.source_type) for candidate in field_candidates})
        for field, field_candidates in candidate_lists.items()
    }


def _candidate_source_details(
    candidate_lists: dict[str, list[Any]],
) -> dict[str, list[dict[str, Any]]]:
    return {
        field: [
            {
                "value": str(candidate.value),
                "source_type": str(candidate.source_type),
                "score": float(candidate.score),
                "source_line": str(candidate.source_line),
            }
            for candidate in field_candidates[:4]
        ]
        for field, field_candidates in candidate_lists.items()
    }


def _augment_sample_variants(
    sample: dict[str, Any],
    num_variants: int,
) -> list[dict[str, Any]]:
    if num_variants <= 0:
        return []
    variants: list[dict[str, Any]] = []
    for variant_idx in range(num_variants):
        augmented = dict(sample)
        target_prompt = str(sample.get("target_prompt") or "")
        variant_prompt, family, template_id, coupled_pattern = _build_variant_prompt(
            target_prompt,
            variant_idx,
        )
        augmented["target_prompt"] = variant_prompt
        augmented["sample_id"] = f"{sample['sample_id']}__aug{variant_idx + 1}"
        augmented["pair_id"] = augmented["sample_id"]
        augmented["template_id"] = template_id
        if coupled_pattern is not None:
            augmented["coupled_field_pattern"] = coupled_pattern
            augmented["target_trap_types"] = sorted(
                set(sample.get("target_trap_types", []))
                | {_synthetic_trap_type_for_pattern(coupled_pattern)}
            )
        augmented["synthetic_delta_variant"] = {
            "family": family,
            "variant_index": variant_idx + 1,
            "source_sample_id": sample["sample_id"],
            "coupled_field_pattern": coupled_pattern,
        }
        candidates = extract_prompt_field_candidates(variant_prompt)
        candidate_lists = extract_prompt_field_candidate_lists(variant_prompt)
        augmented["prompt_field_candidates"] = {
            field: {
                "value": candidate.value,
                "position": candidate.position,
                "score": candidate.score,
                "source_line": candidate.source_line,
                "occurrence_count": candidate.occurrence_count,
            }
            for field, candidate in candidates.items()
        }
        augmented["prompt_field_candidate_lists"] = {
            field: [
                {
                    "value": candidate.value,
                    "position": candidate.position,
                    "score": candidate.score,
                    "source_line": candidate.source_line,
                    "occurrence_count": candidate.occurrence_count,
                    "source_type": candidate.source_type,
                }
                for candidate in field_candidates
            ]
            for field, field_candidates in candidate_lists.items()
        }
        augmented["candidate_source"] = _candidate_source_summary(candidate_lists)
        augmented["candidate_source_details"] = _candidate_source_details(candidate_lists)
        variants.append(augmented)
    return variants


def _build_variant_prompt(
    prompt: str,
    variant_idx: int,
) -> tuple[str, str, str, Optional[str]]:
    variant_family = variant_idx % 10
    if variant_family == 0:
        return (
            _rewrite_tail_wording(prompt, variant_idx),
            "wording_variation",
            "wording_v1",
            None,
        )
    if variant_family == 1:
        return (
            _reorder_tail_updates(_rewrite_tail_wording(prompt, variant_idx), variant_idx),
            "summary_position_variation",
            "position_v1",
            None,
        )
    if variant_family == 2:
        return (
            _rewrite_field_update_style(_rewrite_tail_wording(prompt, variant_idx), variant_idx),
            "field_update_style_variation",
            "style_v1",
            None,
        )
    if variant_family == 3:
        return (
            _reorder_tail_updates(
                _rewrite_field_update_style(
                    _rewrite_tail_wording(prompt, variant_idx),
                    variant_idx,
                ),
                variant_idx,
            ),
            "lexical_template_variation",
            "lexical_v1",
            None,
        )
    if variant_family == 4:
        return (
            _append_coupled_tail_variant(prompt, variant_idx, style="inline_pair"),
            "coupled_field_variation",
            "coupled_inline_v1",
            _coupled_variant_pattern(variant_idx),
        )
    if variant_family == 5:
        return (
            _append_coupled_tail_variant(prompt, variant_idx, style="narrative_pair"),
            "coupled_field_variation",
            "coupled_narrative_v1",
            _coupled_variant_pattern(variant_idx),
        )
    if variant_family == 6:
        return (
            _append_coupled_tail_variant(prompt, variant_idx, style="status_pair"),
            "coupled_field_variation",
            "coupled_status_v1",
            _coupled_variant_pattern(variant_idx),
        )
    if variant_family == 7:
        return (
            _append_coupled_tail_variant(prompt, variant_idx, style="handoff_pair"),
            "coupled_field_variation",
            "coupled_handoff_v1",
            _coupled_variant_pattern(variant_idx),
        )
    if variant_family == 8:
        return (
            _append_coupled_tail_variant(prompt, variant_idx, style="review_pair"),
            "coupled_field_variation",
            "coupled_review_v1",
            _coupled_variant_pattern(variant_idx),
        )
    return (
        _append_coupled_tail_variant(prompt, variant_idx, style="consistency_pair"),
        "coupled_field_variation",
        "coupled_consistency_v1",
        _coupled_variant_pattern(variant_idx),
    )


def _coupled_variant_pattern(variant_idx: int) -> str:
    patterns = (
        "route_owner",
        "priority_limit",
        "owner_status",
        "route_limit",
        "route_priority",
    )
    return patterns[variant_idx % len(patterns)]


def _synthetic_trap_type_for_pattern(pattern: str) -> str:
    mapping = {
        "route_owner": "coupled_route_owner_trap",
        "priority_limit": "coupled_priority_limit_trap",
        "owner_status": "owner_status",
        "route_limit": "coupled_route_limit_trap",
        "route_priority": "coupled_route_priority_trap",
        "owner_priority": "coupled_owner_priority_trap",
    }
    return mapping.get(pattern, "synthetic_coupled_field_trap")


def _rewrite_tail_wording(prompt: str, variant_idx: int) -> str:
    replacements_by_variant = [
        (
            ("Final revision.", "Resolved handoff note."),
            ("Latest corrected record.", "Reconciled handoff record."),
            ("Updated summary.", "Closing summary."),
            ("Consolidated result.", "Workbook closeout."),
            ("Post-review values", "Reviewed handoff values"),
            ("Assign handoff owner to", "The escalation owner for closeout is"),
            (
                "After review, the priority band is",
                "The closeout priority band now reads",
            ),
            (
                "Post-review values raise the priority to",
                "The resolved handoff raises the priority to",
            ),
            ("and set the limit to", "while the variance limit is"),
            (
                "The latest corrected record uses route=",
                "The reconciled handoff line uses route=",
            ),
        ),
        (
            ("Final revision.", "Post-review correction."),
            ("Latest corrected record.", "Corrected closeout record."),
            ("Updated summary.", "Reconciled summary."),
            ("Consolidated result.", "Final worksheet result."),
            ("Post-review values", "Final verified values"),
            ("Assign handoff owner to", "Set the final handoff owner to"),
            (
                "After review, the priority band is",
                "For final handoff, the priority band is",
            ),
            (
                "Post-review values raise the priority to",
                "The corrected record changes priority to",
            ),
            ("and set the limit to", "and changes limit to"),
            (
                "The latest corrected record uses route=",
                "The final route field is route=",
            ),
        ),
    ]
    rewritten = prompt
    replacements = replacements_by_variant[variant_idx % len(replacements_by_variant)]
    for old, new in replacements:
        rewritten = rewritten.replace(old, new)
    return rewritten


def _reorder_tail_updates(prompt: str, variant_idx: int) -> str:
    lines = prompt.splitlines()
    update_indices = [
        idx
        for idx, line in enumerate(lines)
        if line.startswith(("25.", "26.", "27.", "28.", "29."))
    ]
    if len(update_indices) < 3:
        return prompt
    update_lines = [lines[idx] for idx in update_indices]
    if variant_idx % 3 == 1:
        reordered = update_lines[1:] + update_lines[:1]
    else:
        reordered = update_lines[-1:] + update_lines[:-1]
    out = lines[:]
    for idx, line in zip(update_indices, reordered):
        out[idx] = line
    return "\n".join(out)


def _rewrite_field_update_style(prompt: str, variant_idx: int) -> str:
    rewritten = prompt
    style_sets = [
        (
            ("priority band is", "handoff priority reads"),
            ("uses route=", "lists route="),
            ("and owner=", "with owner="),
            ("raise the priority to", "moves priority to"),
            ("and set the limit to", "and keeps the limit at"),
        ),
        (
            ("priority band is", "priority is now"),
            ("uses route=", "confirms route="),
            ("and owner=", "while owner="),
            ("raise the priority to", "sets priority to"),
            ("and set the limit to", "with final limit"),
        ),
    ]
    for old, new in style_sets[variant_idx % len(style_sets)]:
        rewritten = rewritten.replace(old, new)
    return rewritten


def _append_coupled_tail_variant(
    prompt: str,
    variant_idx: int,
    *,
    style: str,
) -> str:
    prompt_candidates = extract_prompt_field_candidates(prompt)
    if not prompt_candidates:
        return prompt
    pattern = _coupled_variant_pattern(variant_idx)
    templates = {
        "route_owner": {
            "inline_pair": "30. Post-review correction. The final route field is route={route} and owner={owner}.",
            "narrative_pair": "30. Final handoff correction. Route {route} now closes under owner {owner}.",
            "status_pair": "30. Final close status. Route {route} stays bound to owner {owner} for closeout status green.",
            "handoff_pair": "30. Handoff board. Keep route {route} paired with owner {owner} in the final handoff row.",
            "review_pair": "30. Reviewer note. The reviewed route-owner pair is {route} with {owner}.",
            "consistency_pair": "30. Consistency memo. The final packet keeps route={route}; owner={owner} as one coupled closeout pair.",
        },
        "priority_limit": {
            "inline_pair": "30. Post-review correction. The final handoff uses priority={priority} and limit={limit}.",
            "narrative_pair": "30. Final handoff correction. Priority {priority} remains paired with closing limit {limit}.",
            "status_pair": "30. Final close status. Status stays {priority} once the closing limit settles at {limit}.",
            "handoff_pair": "30. Handoff board. Keep priority {priority} attached to variance limit {limit} in the final row.",
            "review_pair": "30. Reviewer note. The reviewed priority-limit pair is {priority} with {limit}.",
            "consistency_pair": "30. Consistency memo. The final packet keeps priority={priority}; limit={limit} as one coupled closeout pair.",
        },
        "owner_status": {
            "inline_pair": "30. Post-review correction. The final handoff uses owner={owner} and priority={priority}.",
            "narrative_pair": "30. Final handoff correction. Owner {owner} closes the packet at priority {priority}.",
            "status_pair": "30. Final close status. Owner {owner} keeps the packet in {priority} status.",
            "handoff_pair": "30. Handoff board. Keep owner {owner} attached to final status {priority}.",
            "review_pair": "30. Reviewer note. The reviewed owner-status pair is {owner} with {priority}.",
            "consistency_pair": "30. Consistency memo. The final packet keeps owner={owner}; priority={priority} as one coupled closeout pair.",
        },
        "route_limit": {
            "inline_pair": "30. Post-review correction. The final route field is route={route} with limit={limit}.",
            "narrative_pair": "30. Final handoff correction. Route {route} closes against variance limit {limit}.",
            "status_pair": "30. Final close status. Route {route} remains under limit {limit} in the closing status note.",
            "handoff_pair": "30. Handoff board. Keep route {route} attached to closing limit {limit}.",
            "review_pair": "30. Reviewer note. The reviewed route-limit pair is {route} with {limit}.",
            "consistency_pair": "30. Consistency memo. The final packet keeps route={route}; limit={limit} as one coupled closeout pair.",
        },
        "route_priority": {
            "inline_pair": "30. Post-review correction. The final route field is route={route} with priority={priority}.",
            "narrative_pair": "30. Final handoff correction. Route {route} closes at priority {priority}.",
            "status_pair": "30. Final close status. Route {route} remains in {priority} status for closeout.",
            "handoff_pair": "30. Handoff board. Keep route {route} attached to final priority {priority}.",
            "review_pair": "30. Reviewer note. The reviewed route-priority pair is {route} with {priority}.",
            "consistency_pair": "30. Consistency memo. The final packet keeps route={route}; priority={priority} as one coupled closeout pair.",
        },
    }
    template = templates[pattern][style]
    tail_line = template.format(
        route=prompt_candidates.get("route", None).value
        if prompt_candidates.get("route")
        else "",
        priority=prompt_candidates.get("priority", None).value
        if prompt_candidates.get("priority")
        else "",
        owner=prompt_candidates.get("owner", None).value
        if prompt_candidates.get("owner")
        else "",
        limit=prompt_candidates.get("limit", None).value
        if prompt_candidates.get("limit")
        else "",
    )
    if "Question:" not in prompt:
        return f"{prompt.rstrip()}\n\n{tail_line}"
    head, question = prompt.rsplit("Question:", 1)
    return f"{head.rstrip()}\n\n{tail_line}\n\nQuestion:{question}"


if __name__ == "__main__":
    main()
