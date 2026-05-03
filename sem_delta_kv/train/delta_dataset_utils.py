# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Dataset split and signature helpers for offline delta evaluation."""

# Standard
import random
import re
from typing import Any, Optional


def positive_override_fields(sample: dict[str, Any]) -> list[str]:
    """Return fields with positive override labels for a sample."""

    labels = sample.get("override_labels") or {}
    if isinstance(labels, dict):
        return sorted(
            str(field)
            for field, value in labels.items()
            if float(value) > 0.0
        )
    return []


def coupled_field_pattern(sample: dict[str, Any]) -> str:
    """Return the primary coupled-field pattern for a sample."""

    explicit = sample.get("coupled_field_pattern")
    if explicit:
        return str(explicit)
    traps = set(str(value) for value in (sample.get("target_trap_types") or []))
    if "coupled_route_owner_trap" in traps:
        return "route_owner"
    if "coupled_priority_limit_trap" in traps:
        return "priority_limit"
    if "coupled_route_limit_trap" in traps or "route_limit" in traps:
        return "route_limit"
    if "owner_status" in traps:
        return "owner_status"
    if "coupled_owner_priority_trap" in traps:
        return "owner_priority"
    if "coupled_route_priority_trap" in traps or "route_priority" in traps:
        return "route_priority"
    return "none"


def field_pattern_signature(sample: dict[str, Any]) -> str:
    """Return a compact signature of which fields require correction."""

    positive = positive_override_fields(sample)
    return "none" if not positive else "+".join(positive)


def primary_trap_type(sample: dict[str, Any]) -> str:
    """Return a primary trap family for trap-heldout evaluation."""

    traps = sorted(str(value) for value in (sample.get("target_trap_types") or []))
    return traps[0] if traps else "no_trap"


def trap_signature(sample: dict[str, Any]) -> str:
    """Return a stable full trap signature."""

    traps = sorted(str(value) for value in (sample.get("target_trap_types") or []))
    return "|".join(traps) if traps else "no_trap"


def lexical_template_signature(sample: dict[str, Any]) -> str:
    """Return a masked lexical template signature from prompt candidates."""

    raw_candidates = sample.get("prompt_field_candidates") or {}
    masked_lines: list[str] = []
    if isinstance(raw_candidates, dict):
        for field, payload in sorted(raw_candidates.items()):
            if not isinstance(payload, dict):
                continue
            source_line = str(payload.get("source_line") or "")
            value = str(payload.get("value") or "")
            if not source_line:
                continue
            masked = source_line
            if value:
                masked = masked.replace(value, f"<{field.upper()}>")
                masked = masked.replace(value.upper(), f"<{field.upper()}>")
            masked = re.sub(r"\bRT-\d{2}-\d{2}\b", "<ROUTE>", masked, flags=re.I)
            masked = re.sub(
                r"[-+]?\d[\d,]*(?:\.\d+)?%",
                "<LIMIT>",
                masked,
                flags=re.I,
            )
            masked = re.sub(r"\b(green|amber|red|blue)\b", "<PRIORITY>", masked, flags=re.I)
            masked = re.sub(r"^\d+\.\s*", "N. ", masked.strip().lower())
            masked_lines.append(masked)
    if not masked_lines:
        return "no_candidate_template"
    return " || ".join(sorted(dict.fromkeys(masked_lines)))


def split_group_value(sample: dict[str, Any], split_mode: str) -> str:
    """Map a sample to the grouping key for a requested split mode."""

    if split_mode == "cluster":
        return f"cluster_{sample.get('cluster_id', 'unknown')}"
    if split_mode == "trap_type":
        return primary_trap_type(sample)
    if split_mode == "trap_signature":
        return trap_signature(sample)
    if split_mode == "field_pattern":
        return field_pattern_signature(sample)
    if split_mode == "lexical_template":
        return lexical_template_signature(sample)
    if split_mode == "coupled_field_pattern":
        return coupled_field_pattern(sample)
    raise ValueError(f"Unsupported split_mode: {split_mode}")


def build_group_split(
    samples: list[dict[str, Any]],
    *,
    split_mode: str,
    holdout_fraction: float,
    seed: int,
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Build a train/heldout split using grouped sample keys."""

    groups: dict[str, list[int]] = {}
    for idx, sample in enumerate(samples):
        groups.setdefault(split_group_value(sample, split_mode), []).append(idx)

    group_names = list(groups)
    rng = random.Random(seed)
    rng.shuffle(group_names)
    holdout_group_count = max(1, int(round(len(group_names) * holdout_fraction)))
    holdout_groups = set(group_names[:holdout_group_count])
    heldout_idx = [
        idx
        for group in sorted(holdout_groups)
        for idx in groups.get(group, [])
    ]
    train_idx = [
        idx
        for group in group_names
        if group not in holdout_groups
        for idx in groups[group]
    ]
    if not train_idx:
        train_idx = list(range(len(samples)))
    summary = {
        "split_mode": split_mode,
        "num_groups": len(group_names),
        "holdout_fraction": holdout_fraction,
        "num_train_samples": len(train_idx),
        "num_heldout_samples": len(heldout_idx),
        "heldout_groups": sorted(holdout_groups),
        "group_sizes": {group: len(indices) for group, indices in sorted(groups.items())},
    }
    return train_idx, heldout_idx, summary
