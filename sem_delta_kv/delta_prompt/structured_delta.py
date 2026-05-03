# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Lightweight structured delta model for offline selective-output correction."""

# Standard
from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any, Optional

# Third Party
import torch
import torch.nn as nn


FIELDS: tuple[str, ...] = ("route", "priority", "owner", "limit")
STRUCTURED_ANSWER_RE = re.compile(
    r"route\s*=\s*[^;\n]+;\s*"
    r"priority\s*=\s*[^;\n]+;\s*"
    r"owner\s*=\s*[^;\n]+;\s*"
    r"limit\s*=\s*[-+]?\d[\d,]*(?:\.\d+)?%",
    re.IGNORECASE,
)
FIELD_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "route": (
        re.compile(
            r"(?:route|route code|routing code|final route field)"
            r"(?:[^A-Za-z0-9]+(?:is|=|to|uses|use|reads))?"
            r"[^A-Za-z0-9]*(RT-\d{2}-\d{2})",
            re.IGNORECASE,
        ),
        re.compile(r"\b(RT-\d{2}-\d{2})\b", re.IGNORECASE),
    ),
    "priority": (
        re.compile(
            r"(?:priority|priority band|closeout priority band)"
            r"(?:[^A-Za-z0-9]+(?:is|=|to|reads))?"
            r"[^A-Za-z0-9]*(green|amber|red|blue)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:raise[s]?|change[s]?|changes)\s+"
            r"(?:the\s+)?priority(?:\s+band)?\s+to\s+"
            r"(green|amber|red|blue)",
            re.IGNORECASE,
        ),
    ),
    "owner": (
        re.compile(
            r"(?:owner|handoff owner|escalation owner|final handoff owner)"
            r"(?:[^A-Za-z0-9]+(?:is|=|to|reads))?\s*"
            r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})"
        ),
        re.compile(
            r"(?:Assign\s+handoff\s+owner\s+to|"
            r"Set\s+the\s+final\s+handoff\s+owner\s+to|"
            r"The\s+escalation\s+owner\s+for\s+closeout\s+is)\s+"
            r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})"
        ),
    ),
    "limit": (
        re.compile(
            r"(?:limit|variance limit|closing limit)"
            r"(?:[^A-Za-z0-9]+(?:is|=|to|reads))?"
            r"\s*([-+]?\d[\d,]*(?:\.\d+)?%)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:set|change[s]?|changes)\s+the\s+limit\s+to\s+"
            r"([-+]?\d[\d,]*(?:\.\d+)?%)",
            re.IGNORECASE,
        ),
    ),
}
INLINE_ASSIGNMENT_PATTERNS: dict[str, re.Pattern[str]] = {
    "route": re.compile(r"route\s*=\s*(RT-\d{2}-\d{2})", re.IGNORECASE),
    "priority": re.compile(
        r"priority\s*=\s*(green|amber|red|blue)",
        re.IGNORECASE,
    ),
    "owner": re.compile(
        r"owner\s*=\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})"
    ),
    "limit": re.compile(
        r"limit\s*=\s*([-+]?\d[\d,]*(?:\.\d+)?%)",
        re.IGNORECASE,
    ),
}
SUPPORTED_COUPLED_PATTERNS: tuple[str, ...] = (
    "route_owner",
    "priority_limit",
    "owner_status",
    "route_limit",
    "route_priority",
    "owner_priority",
)


@dataclass
class FieldCandidate:
    """A prompt-derived candidate value for one structured output field."""

    value: str
    position: int
    score: float
    source_line: str
    occurrence_count: int = 1
    source_type: str = "prompt"


@dataclass
class StructuredDeltaFeatureConfig:
    """Feature configuration for the structured delta correction head."""

    hash_dim: int = 128
    span_scale: float = 128.0
    length_scale: float = 4096.0
    max_tail_chars: int = 1600
    consistency_weight: float = 0.75
    pair_apply_margin: float = 0.05


@dataclass
class DeltaPrediction:
    """Structured delta prediction returned by offline inference."""

    corrected_answer: str
    probabilities: dict[str, float]
    override_fields: list[str]
    prompt_candidates: dict[str, str]
    selective_fields: dict[str, str]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FieldCandidatePrediction:
    """Selected candidate for one field."""

    field: str
    value: str
    probability: float
    source_type: str
    source_line: str
    rank: int


@dataclass
class PairCandidate:
    """Paired candidate for coupled-field structured selection."""

    pattern: str
    fields: tuple[str, str]
    values: tuple[str, str]
    source_types: tuple[str, str]
    source_lines: tuple[str, str]
    positions: tuple[int, int]
    scores: tuple[float, float]
    same_source_line: bool
    same_source_type: bool


class StructuredDeltaModel(nn.Module):
    """Small MLP that predicts per-field selective-output overrides."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, len(FIELDS)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return per-field override logits for a batch of features."""

        return self.net(features.float())


class FieldCandidateScorer(nn.Module):
    """Lightweight scorer for field-level candidate reranking."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return one score per candidate row."""

        return self.net(features.float()).squeeze(-1)


class PairCandidateScorer(nn.Module):
    """Lightweight scorer for coupled-field pair candidates."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return one score per pair row."""

        return self.net(features.float()).squeeze(-1)


def normalize_answer(text: Optional[str]) -> str:
    """Normalize structured answer text for robust comparisons."""

    if text is None:
        return ""
    normalized = text.strip().lower().replace("`", "")
    normalized = re.sub(
        r"[-+]?\d[\d,]*(?:\.\d+)?",
        lambda match: _normalize_number_token(match.group(0)),
        normalized,
    )
    normalized = re.sub(r"\s*([=;:,])\s*", r"\1", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip(" .\n\t")


def parse_structured_fields(text: Optional[str]) -> dict[str, str]:
    """Extract normalized route/priority/owner/limit fields from text."""

    if text is None:
        return {}
    matches = STRUCTURED_ANSWER_RE.findall(text)
    source = matches[-1] if matches else text
    fields: dict[str, str] = {}
    for part in source.split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        key = key.strip().lower()
        if key in FIELDS:
            fields[key] = normalize_answer(value)
    return fields


def format_structured_answer(fields: dict[str, str]) -> str:
    """Format fields as the benchmark's one-line answer."""

    return "; ".join(f"{field}={fields.get(field, '')}" for field in FIELDS)


def is_correct_answer(text: Optional[str], gold: Optional[str]) -> bool:
    """Return whether ``text`` matches the normalized structured gold answer."""

    if gold is None:
        return False
    return parse_structured_fields(text) == parse_structured_fields(gold)


def extract_prompt_field_candidates(
    prompt: str,
    config: Optional[StructuredDeltaFeatureConfig] = None,
) -> dict[str, FieldCandidate]:
    """Extract likely final field values from target prompt text."""

    config = config or StructuredDeltaFeatureConfig()
    return {
        field: field_candidates[0]
        for field, field_candidates in extract_prompt_field_candidate_lists(
            prompt,
            config,
        ).items()
        if field_candidates
    }


def extract_prompt_field_candidate_lists(
    prompt: str,
    config: Optional[StructuredDeltaFeatureConfig] = None,
) -> dict[str, list[FieldCandidate]]:
    """Extract multiple prompt candidates per field, sorted by score."""

    config = config or StructuredDeltaFeatureConfig()
    tail_start = max(0, len(prompt) - config.max_tail_chars)
    tail = prompt[tail_start:]
    candidates: dict[str, list[FieldCandidate]] = {field: [] for field in FIELDS}

    for line_match in re.finditer(r".*(?:\n|$)", tail):
        raw_line = line_match.group(0).strip()
        if not raw_line:
            continue
        absolute_pos = tail_start + line_match.start()
        line_score = _line_priority_score(raw_line)
        structured_fields = parse_structured_fields(raw_line)
        for field, value in structured_fields.items():
            _register_candidate(
                candidates,
                field=field,
                value=value,
                position=absolute_pos,
                score=line_score + _position_bonus(absolute_pos, len(prompt)),
                source_line=raw_line,
            )
        for field, pattern in INLINE_ASSIGNMENT_PATTERNS.items():
            for match in pattern.finditer(raw_line):
                _register_candidate(
                    candidates,
                    field=field,
                    value=match.group(1),
                    position=absolute_pos + match.start(1),
                    score=line_score
                    + _position_bonus(
                        absolute_pos + match.start(1),
                        len(prompt),
                    ),
                    source_line=raw_line,
                )
        for field in FIELDS:
            for pattern in FIELD_PATTERNS[field]:
                for match in pattern.finditer(raw_line):
                    _register_candidate(
                        candidates,
                        field=field,
                        value=normalize_answer(match.group(1)),
                        position=absolute_pos + match.start(1),
                        score=line_score
                        + _position_bonus(
                            absolute_pos + match.start(1),
                            len(prompt),
                        ),
                        source_line=raw_line,
                    )
    return {
        field: sorted(
            field_candidates,
            key=lambda candidate: (candidate.score, candidate.position),
            reverse=True,
        )
        for field, field_candidates in candidates.items()
        if field_candidates
    }


def build_override_labels(sample: dict[str, Any]) -> list[float]:
    """Build per-field labels indicating when target candidates should override."""

    gold_fields = parse_structured_fields(
        sample.get("gold_answer")
        or sample.get("target_for_delta")
        or sample.get("baseline_output")
    )
    selective_fields = parse_structured_fields(sample.get("selective_output"))
    candidates = _sample_candidates(sample)

    labels: list[float] = []
    for field in FIELDS:
        gold_value = gold_fields.get(field)
        candidate = candidates.get(field)
        selective_value = selective_fields.get(field)
        should_override = (
            gold_value is not None
            and candidate is not None
            and candidate.value == gold_value
            and selective_value != gold_value
        )
        labels.append(1.0 if should_override else 0.0)
    return labels


def build_feature_vector(
    sample: dict[str, Any],
    config: Optional[StructuredDeltaFeatureConfig] = None,
) -> tuple[list[float], dict[str, Any]]:
    """Convert one delta sample into deterministic numeric features."""

    config = config or StructuredDeltaFeatureConfig()
    reference_prompt = str(sample.get("reference_prompt") or "")
    target_prompt = str(sample.get("target_prompt") or "")
    selective_output = str(sample.get("selective_output") or "")
    reference_fields = parse_structured_fields(sample.get("reference_answer"))
    selective_fields = parse_structured_fields(selective_output)
    candidates = _sample_candidates(sample, config)
    reusable_spans = sample.get("reusable_spans") or []
    recompute_spans = sample.get("recompute_spans") or []

    features: list[float] = [
        _safe_div(len(reference_prompt), config.length_scale),
        _safe_div(len(target_prompt), config.length_scale),
        _safe_div(abs(len(target_prompt) - len(reference_prompt)), config.length_scale),
        _safe_div(len(reusable_spans), config.span_scale),
        _safe_div(len(recompute_spans), config.span_scale),
        _safe_div(_span_token_count(reusable_spans), config.length_scale),
        _safe_div(_span_token_count(recompute_spans), config.length_scale),
        1.0 if STRUCTURED_ANSWER_RE.search(selective_output) is None else 0.0,
        1.0 if "final revision" in target_prompt.lower() else 0.0,
        1.0 if "latest corrected record" in target_prompt.lower() else 0.0,
        1.0 if "post-review" in target_prompt.lower() else 0.0,
        1.0 if "carry-forward" in target_prompt.lower() else 0.0,
    ]

    for field in FIELDS:
        candidate = candidates.get(field)
        candidate_value = "" if candidate is None else candidate.value
        selective_value = selective_fields.get(field, "")
        reference_value = reference_fields.get(field, "")
        features.extend(
            [
                1.0 if candidate is not None else 0.0,
                1.0 if selective_value else 0.0,
                1.0 if reference_value else 0.0,
                1.0 if candidate_value and candidate_value != selective_value else 0.0,
                1.0 if candidate_value and candidate_value != reference_value else 0.0,
                1.0 if not selective_value else 0.0,
                0.0 if candidate is None else candidate.score / 10.0,
                0.0
                if candidate is None
                else _safe_div(candidate.position, max(1, len(target_prompt))),
                0.0
                if candidate is None
                else min(1.0, candidate.occurrence_count / 12.0),
            ]
        )

    hash_features = _hash_text_features(
        _delta_text_for_hash(target_prompt, selective_output, candidates),
        config.hash_dim,
    )
    features.extend(hash_features)
    metadata = {
        "feature_dim": len(features),
        "prompt_candidates": {
            field: candidate.value for field, candidate in candidates.items()
        },
        "selective_fields": selective_fields,
    }
    return features, metadata


def build_field_candidate_options(
    sample: dict[str, Any],
    config: Optional[StructuredDeltaFeatureConfig] = None,
) -> dict[str, list[FieldCandidate]]:
    """Return candidate values from selective, reference, and prompt text."""

    config = config or StructuredDeltaFeatureConfig()
    by_field: dict[str, list[FieldCandidate]] = {field: [] for field in FIELDS}
    selective_fields = parse_structured_fields(sample.get("selective_output"))
    reference_fields = parse_structured_fields(sample.get("reference_answer"))
    prompt_candidates = _sample_candidate_lists(sample, config)
    for field in FIELDS:
        if selective_fields.get(field):
            _register_candidate(
                by_field,
                field=field,
                value=selective_fields[field],
                position=0,
                score=1.0,
                source_line="selective_output",
                source_type="selective",
            )
        if reference_fields.get(field):
            _register_candidate(
                by_field,
                field=field,
                value=reference_fields[field],
                position=0,
                score=0.5,
                source_line="reference_answer",
                source_type="reference",
            )
        for candidate in prompt_candidates.get(field, []):
            _register_candidate(
                by_field,
                field=field,
                value=candidate.value,
                position=candidate.position,
                score=candidate.score,
                source_line=candidate.source_line,
                occurrence_count=candidate.occurrence_count,
                source_type=candidate.source_type,
            )
    return {
        field: sorted(
            candidates,
            key=lambda candidate: (
                candidate.source_type == "prompt",
                candidate.score,
            ),
            reverse=True,
        )
        for field, candidates in by_field.items()
        if candidates
    }


def build_candidate_feature_vector(
    sample: dict[str, Any],
    field: str,
    candidate: FieldCandidate,
    config: Optional[StructuredDeltaFeatureConfig] = None,
) -> tuple[list[float], dict[str, Any]]:
    """Build a feature row for a field candidate scorer."""

    config = config or StructuredDeltaFeatureConfig()
    sample_features, sample_metadata = build_feature_vector(sample, config)
    selective_fields = parse_structured_fields(sample.get("selective_output"))
    reference_fields = parse_structured_fields(sample.get("reference_answer"))
    best_prompt = _sample_candidates(sample, config).get(field)
    field_one_hot = [1.0 if current == field else 0.0 for current in FIELDS]
    source_type = candidate.source_type
    source_one_hot = [
        1.0 if source_type == "selective" else 0.0,
        1.0 if source_type == "reference" else 0.0,
        1.0 if source_type == "prompt" else 0.0,
        1.0 if source_type == "target_prior" else 0.0,
    ]
    candidate_features = [
        candidate.score / 10.0,
        _safe_div(candidate.position, max(1, len(str(sample.get("target_prompt") or "")))),
        min(1.0, candidate.occurrence_count / 12.0),
        1.0 if candidate.value == selective_fields.get(field, "") else 0.0,
        1.0 if candidate.value == reference_fields.get(field, "") else 0.0,
        1.0 if best_prompt is not None and candidate.value == best_prompt.value else 0.0,
        1.0 if not selective_fields.get(field) else 0.0,
        _safe_div(len(candidate.value), 64.0),
    ]
    features = sample_features + field_one_hot + source_one_hot + candidate_features
    metadata = {
        "field": field,
        "candidate_value": candidate.value,
        "candidate_source_type": candidate.source_type,
        "candidate_source_line": candidate.source_line,
        "sample_feature_dim": sample_metadata["feature_dim"],
        "feature_dim": len(features),
    }
    return features, metadata


def build_candidate_label(
    sample: dict[str, Any],
    field: str,
    candidate: FieldCandidate,
) -> float:
    """Return a binary label for one candidate row."""

    gold_fields = parse_structured_fields(
        sample.get("gold_answer")
        or sample.get("target_for_delta")
        or sample.get("baseline_output")
    )
    return 1.0 if candidate.value == gold_fields.get(field) else 0.0


def coupled_field_pattern(sample: dict[str, Any]) -> str:
    """Return the primary coupled-field pattern for a sample."""

    explicit = sample.get("coupled_field_pattern")
    if explicit and str(explicit) != "none":
        return str(explicit)
    traps = set(str(value) for value in (sample.get("target_trap_types") or []))
    if "coupled_route_owner_trap" in traps:
        return "route_owner"
    if "coupled_priority_limit_trap" in traps:
        return "priority_limit"
    if "coupled_route_limit_trap" in traps:
        return "route_limit"
    if "coupled_route_priority_trap" in traps:
        return "route_priority"
    if "owner_status" in traps:
        return "owner_status"
    if "coupled_owner_priority_trap" in traps:
        return "owner_priority"
    inferred = infer_coupled_field_patterns(sample)
    if inferred:
        return inferred[0]
    return "none"


def infer_coupled_field_patterns(
    sample: dict[str, Any],
    config: Optional[StructuredDeltaFeatureConfig] = None,
) -> list[str]:
    """Infer likely coupled-field patterns from prompt candidate co-location."""

    config = config or StructuredDeltaFeatureConfig()
    candidate_lists = _sample_candidate_lists(sample, config)
    by_line: dict[str, set[str]] = {}
    for field, candidates in candidate_lists.items():
        for candidate in candidates:
            if candidate.source_type != "prompt" or not candidate.source_line:
                continue
            if _is_placeholder_value(candidate.value):
                continue
            by_line.setdefault(candidate.source_line, set()).add(field)

    pattern_scores: dict[str, float] = {}
    for line, fields in by_line.items():
        lowered = line.lower()
        for pattern in SUPPORTED_COUPLED_PATTERNS:
            pattern_fields = _pattern_fields(pattern)
            if pattern_fields is None or not set(pattern_fields).issubset(fields):
                continue
            score = _line_priority_score(line)
            score += 3.0 if _line_contains_both_fields(line, pattern_fields) else 0.0
            if "final" in lowered or "corrected" in lowered or "review" in lowered:
                score += 2.0
            if "carry-forward" in lowered or "initial worksheet" in lowered:
                score -= 3.0
            if pattern == "owner_status" and "status" not in lowered:
                score -= 1.0
            pattern_scores[pattern] = max(pattern_scores.get(pattern, -999.0), score)

    return [
        pattern
        for pattern, _score in sorted(
            pattern_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        if _score >= 3.0
    ]


def build_pair_candidate_options(
    sample: dict[str, Any],
    pattern: str,
    config: Optional[StructuredDeltaFeatureConfig] = None,
    *,
    top_k: int = 4,
) -> list[PairCandidate]:
    """Build paired candidates for coupled-field reranking."""

    config = config or StructuredDeltaFeatureConfig()
    patterns = _candidate_pair_patterns(sample, pattern, config)
    if not patterns:
        return []
    field_options = build_field_candidate_options(sample, config)
    pair_candidates: list[PairCandidate] = []
    for candidate_pattern in patterns:
        fields = _pattern_fields(candidate_pattern)
        if fields is None:
            continue
        left_candidates = field_options.get(fields[0], [])[:top_k]
        right_candidates = field_options.get(fields[1], [])[:top_k]
        for left in left_candidates:
            for right in right_candidates:
                pair_candidates.append(
                    PairCandidate(
                        pattern=candidate_pattern,
                        fields=fields,
                        values=(left.value, right.value),
                        source_types=(left.source_type, right.source_type),
                        source_lines=(left.source_line, right.source_line),
                        positions=(left.position, right.position),
                        scores=(left.score, right.score),
                        same_source_line=left.source_line == right.source_line,
                        same_source_type=left.source_type == right.source_type,
                    )
                )
    unique: dict[tuple[str, str, str], PairCandidate] = {}
    for candidate in pair_candidates:
        key = (candidate.pattern, candidate.values[0], candidate.values[1])
        existing = unique.get(key)
        if existing is None or _pair_candidate_priority(candidate) > _pair_candidate_priority(existing):
            unique[key] = candidate
    return list(unique.values())


def build_pair_candidate_feature_vector(
    sample: dict[str, Any],
    pair_candidate: PairCandidate,
    config: Optional[StructuredDeltaFeatureConfig] = None,
) -> tuple[list[float], dict[str, Any]]:
    """Build a feature row for a coupled-field pair scorer."""

    config = config or StructuredDeltaFeatureConfig()
    sample_features, sample_metadata = build_feature_vector(sample, config)
    pattern_one_hot = [
        1.0 if pair_candidate.pattern == pattern else 0.0
        for pattern in SUPPORTED_COUPLED_PATTERNS
    ]
    source_type_features = []
    for source_type in pair_candidate.source_types:
        source_type_features.extend(
            [
                1.0 if source_type == "selective" else 0.0,
                1.0 if source_type == "reference" else 0.0,
                1.0 if source_type == "prompt" else 0.0,
            ]
        )
    pair_features = [
        pair_candidate.scores[0] / 10.0,
        pair_candidate.scores[1] / 10.0,
        _safe_div(pair_candidate.positions[0], max(1, len(str(sample.get("target_prompt") or "")))),
        _safe_div(pair_candidate.positions[1], max(1, len(str(sample.get("target_prompt") or "")))),
        1.0 if pair_candidate.same_source_line else 0.0,
        1.0 if pair_candidate.same_source_type else 0.0,
        _safe_div(abs(pair_candidate.positions[0] - pair_candidate.positions[1]), 512.0),
        1.0 if _line_contains_both_fields(pair_candidate.source_lines[0], pair_candidate.fields) else 0.0,
        1.0 if _line_contains_both_fields(pair_candidate.source_lines[1], pair_candidate.fields) else 0.0,
        _coupled_consistency_score(pair_candidate, sample),
        _line_priority_score(pair_candidate.source_lines[0]) / 10.0,
        _line_priority_score(pair_candidate.source_lines[1]) / 10.0,
        1.0
        if pair_candidate.source_lines[0] == pair_candidate.source_lines[1]
        and _line_contains_values(pair_candidate.source_lines[0], pair_candidate.values)
        else 0.0,
    ]
    features = sample_features + pattern_one_hot + source_type_features + pair_features
    metadata = {
        "pattern": pair_candidate.pattern,
        "fields": pair_candidate.fields,
        "values": pair_candidate.values,
        "sample_feature_dim": sample_metadata["feature_dim"],
        "feature_dim": len(features),
    }
    return features, metadata


def build_pair_candidate_label(
    sample: dict[str, Any],
    pair_candidate: PairCandidate,
) -> float:
    """Return a binary label for a coupled-field pair candidate."""

    gold_fields = parse_structured_fields(
        sample.get("gold_answer")
        or sample.get("target_for_delta")
        or sample.get("baseline_output")
    )
    left, right = pair_candidate.fields
    return 1.0 if (
        pair_candidate.values[0] == gold_fields.get(left)
        and pair_candidate.values[1] == gold_fields.get(right)
    ) else 0.0


def predict_with_candidate_scorer(
    model: FieldCandidateScorer,
    sample: dict[str, Any],
    *,
    config: Optional[StructuredDeltaFeatureConfig] = None,
    device: Optional[torch.device] = None,
) -> DeltaPrediction:
    """Run candidate reranking and return a corrected structured answer."""

    config = config or StructuredDeltaFeatureConfig()
    options = build_field_candidate_options(sample, config)
    corrected: dict[str, str] = {}
    predictions: dict[str, FieldCandidatePrediction] = {}
    model.eval()
    for field in FIELDS:
        candidates = options.get(field, [])
        if not candidates:
            continue
        feature_rows = [
            build_candidate_feature_vector(sample, field, candidate, config)[0]
            for candidate in candidates
        ]
        x = torch.tensor(feature_rows, dtype=torch.float32, device=device)
        with torch.no_grad():
            scores = torch.sigmoid(model(x)).detach().cpu().tolist()
        best_idx = max(range(len(candidates)), key=lambda idx: scores[idx])
        best = candidates[best_idx]
        corrected[field] = best.value
        predictions[field] = FieldCandidatePrediction(
            field=field,
            value=best.value,
            probability=float(scores[best_idx]),
            source_type=best.source_type,
            source_line=best.source_line,
            rank=best_idx,
        )
    return DeltaPrediction(
        corrected_answer=format_structured_answer(corrected),
        probabilities={
            field: prediction.probability
            for field, prediction in predictions.items()
        },
        override_fields=[
            field
            for field, prediction in predictions.items()
            if prediction.source_type not in {"selective"}
        ],
        prompt_candidates={
            field: prediction.value for field, prediction in predictions.items()
        },
        selective_fields=parse_structured_fields(sample.get("selective_output")),
        metadata={
            "mode": "candidate_reranker",
            "selected_candidates": {
                field: {
                    "value": prediction.value,
                    "source_type": prediction.source_type,
                    "source_line": prediction.source_line,
                    "probability": prediction.probability,
                }
                for field, prediction in predictions.items()
            },
        },
    )


def predict_with_joint_scorer(
    field_model: FieldCandidateScorer,
    pair_model: PairCandidateScorer,
    sample: dict[str, Any],
    *,
    config: Optional[StructuredDeltaFeatureConfig] = None,
    device: Optional[torch.device] = None,
    pair_weight: float = 1.0,
    consistency_weight: Optional[float] = None,
) -> DeltaPrediction:
    """Run field reranking plus coupled-field pair consistency scoring."""

    config = config or StructuredDeltaFeatureConfig()
    consistency_weight = (
        config.consistency_weight
        if consistency_weight is None
        else float(consistency_weight)
    )
    options = build_field_candidate_options(sample, config)
    corrected: dict[str, str] = {}
    predictions: dict[str, FieldCandidatePrediction] = {}
    field_scores: dict[tuple[str, str], float] = {}
    field_model.eval()
    pair_model.eval()
    for field in FIELDS:
        candidates = options.get(field, [])
        if not candidates:
            continue
        feature_rows = [
            build_candidate_feature_vector(sample, field, candidate, config)[0]
            for candidate in candidates
        ]
        x = torch.tensor(feature_rows, dtype=torch.float32, device=device)
        with torch.no_grad():
            scores = torch.sigmoid(field_model(x)).detach().cpu().tolist()
        for candidate, score in zip(candidates, scores):
            field_scores[(field, candidate.value)] = float(score)
        best_idx = max(range(len(candidates)), key=lambda idx: scores[idx])
        best = candidates[best_idx]
        corrected[field] = best.value
        predictions[field] = FieldCandidatePrediction(
            field=field,
            value=best.value,
            probability=float(scores[best_idx]),
            source_type=best.source_type,
            source_line=best.source_line,
            rank=best_idx,
        )

    pattern = coupled_field_pattern(sample)
    pair_candidates = build_pair_candidate_options(sample, pattern, config)
    selected_pair: Optional[PairCandidate] = None
    selected_pair_score: Optional[float] = None
    selected_pair_combined_score: Optional[float] = None
    selected_pair_consistency_score: Optional[float] = None
    if pair_candidates:
        feature_rows = [
            build_pair_candidate_feature_vector(sample, candidate, config)[0]
            for candidate in pair_candidates
        ]
        x = torch.tensor(feature_rows, dtype=torch.float32, device=device)
        with torch.no_grad():
            pair_scores = torch.sigmoid(pair_model(x)).detach().cpu().tolist()
        combined_scores: list[float] = []
        pair_consistency_scores: list[float] = []
        for candidate, pair_score in zip(pair_candidates, pair_scores):
            left_field, right_field = candidate.fields
            consistency_score = _coupled_consistency_score(candidate, sample)
            pair_consistency_scores.append(consistency_score)
            combined_scores.append(
                field_scores.get((left_field, candidate.values[0]), 0.0)
                + field_scores.get((right_field, candidate.values[1]), 0.0)
                + pair_weight * float(pair_score)
                + consistency_weight * consistency_score
            )
        best_idx = max(range(len(pair_candidates)), key=lambda idx: combined_scores[idx])
        selected_pair = pair_candidates[best_idx]
        selected_pair_score = float(pair_scores[best_idx])
        selected_pair_combined_score = float(combined_scores[best_idx])
        selected_pair_consistency_score = float(pair_consistency_scores[best_idx])
        left_field, right_field = selected_pair.fields
        current_pair_score = (
            field_scores.get((left_field, corrected.get(left_field, "")), 0.0)
            + field_scores.get((right_field, corrected.get(right_field, "")), 0.0)
        )
        should_apply_pair = (
            selected_pair_combined_score
            >= current_pair_score + config.pair_apply_margin
        )
        if should_apply_pair:
            for field, value, source_type, source_line in zip(
                selected_pair.fields,
                selected_pair.values,
                selected_pair.source_types,
                selected_pair.source_lines,
            ):
                corrected[field] = value
                predictions[field] = FieldCandidatePrediction(
                    field=field,
                    value=value,
                    probability=selected_pair_score,
                    source_type=source_type,
                    source_line=source_line,
                    rank=best_idx,
                )

    return DeltaPrediction(
        corrected_answer=format_structured_answer(corrected),
        probabilities={
            field: prediction.probability
            for field, prediction in predictions.items()
        },
        override_fields=[
            field
            for field, prediction in predictions.items()
            if prediction.source_type not in {"selective"}
        ],
        prompt_candidates={
            field: prediction.value for field, prediction in predictions.items()
        },
        selective_fields=parse_structured_fields(sample.get("selective_output")),
        metadata={
            "mode": "joint_candidate_scorer",
            "coupled_field_pattern": pattern,
            "selected_pair": None
            if selected_pair is None
            else {
                "pattern": selected_pair.pattern,
                "fields": selected_pair.fields,
                "values": selected_pair.values,
                "score": selected_pair_score,
                "combined_score": selected_pair_combined_score,
                "consistency_score": selected_pair_consistency_score,
                "source_lines": selected_pair.source_lines,
            },
            "selected_candidates": {
                field: {
                    "value": prediction.value,
                    "source_type": prediction.source_type,
                    "source_line": prediction.source_line,
                    "probability": prediction.probability,
                }
                for field, prediction in predictions.items()
            },
        },
    )


def apply_delta_prediction(
    sample: dict[str, Any],
    probabilities: dict[str, float],
    *,
    threshold: float = 0.50,
    config: Optional[StructuredDeltaFeatureConfig] = None,
) -> DeltaPrediction:
    """Apply model probabilities to build a corrected structured answer."""

    config = config or StructuredDeltaFeatureConfig()
    candidates = _sample_candidates(sample, config)
    selective_fields = parse_structured_fields(sample.get("selective_output"))
    corrected = dict(selective_fields)
    override_fields: list[str] = []
    for field in FIELDS:
        candidate = candidates.get(field)
        if candidate is None:
            continue
        if probabilities.get(field, 0.0) >= threshold:
            corrected[field] = candidate.value
            override_fields.append(field)
    return DeltaPrediction(
        corrected_answer=format_structured_answer(corrected),
        probabilities=probabilities,
        override_fields=override_fields,
        prompt_candidates={
            field: candidate.value for field, candidate in candidates.items()
        },
        selective_fields=selective_fields,
        metadata={"threshold": threshold},
    )


def predict_with_model(
    model: StructuredDeltaModel,
    sample: dict[str, Any],
    *,
    threshold: float = 0.50,
    config: Optional[StructuredDeltaFeatureConfig] = None,
    device: Optional[torch.device] = None,
) -> DeltaPrediction:
    """Run one structured delta model prediction."""

    config = config or StructuredDeltaFeatureConfig()
    features, _metadata = build_feature_vector(sample, config)
    x = torch.tensor(features, dtype=torch.float32, device=device).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        logits = model(x).squeeze(0)
        probs = torch.sigmoid(logits).detach().cpu().tolist()
    return apply_delta_prediction(
        sample,
        {field: float(prob) for field, prob in zip(FIELDS, probs)},
        threshold=threshold,
        config=config,
    )


def _normalize_number_token(value: str) -> str:
    number = value.replace(",", "")
    try:
        parsed = float(number)
    except ValueError:
        return value.strip().lower()
    if parsed.is_integer():
        return str(int(parsed))
    return ("%f" % parsed).rstrip("0").rstrip(".")


def _line_priority_score(line: str) -> float:
    lower = line.lower()
    score = 1.0
    if "final revision" in lower:
        score += 5.0
    if "latest corrected record" in lower:
        score += 5.0
    if "post-review values" in lower:
        score += 4.0
    if "resolved handoff note" in lower:
        score += 5.0
    if "reconciled handoff record" in lower:
        score += 5.0
    if "post-review correction" in lower:
        score += 4.5
    if "corrected closeout record" in lower:
        score += 4.5
    if "reviewed handoff values" in lower:
        score += 4.0
    if "final verified values" in lower:
        score += 4.0
    if "updated summary" in lower:
        score += 2.0
    if "closing summary" in lower or "reconciled summary" in lower:
        score += 2.0
    if "consolidated result" in lower:
        score += 1.0
    if "workbook closeout" in lower or "final worksheet result" in lower:
        score += 1.0
    if "assign handoff owner" in lower:
        score += 5.0
    if "set the final handoff owner" in lower:
        score += 5.0
    if "escalation owner for closeout" in lower:
        score += 5.0
    if "closing note" in lower or "handoff close" in lower:
        score += 1.5
    if "closeout note" in lower or "final handoff instruction" in lower:
        score += 1.5
    if "carry-forward" in lower or "carried forward" in lower:
        score -= 3.0
    if "earlier" in lower or "initial worksheet" in lower:
        score -= 1.5
    return score


def _position_bonus(position: int, prompt_len: int) -> float:
    if prompt_len <= 0:
        return 0.0
    return 2.0 * max(0.0, min(1.0, position / prompt_len))


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def _span_token_count(spans: Any) -> int:
    if not isinstance(spans, list):
        return 0
    total = 0
    for span in spans:
        if isinstance(span, (list, tuple)) and len(span) >= 2:
            try:
                total += max(0, int(span[1]) - int(span[0]))
            except (TypeError, ValueError):
                continue
    return total


def _sample_candidates(
    sample: dict[str, Any],
    config: Optional[StructuredDeltaFeatureConfig] = None,
) -> dict[str, FieldCandidate]:
    raw = sample.get("prompt_field_candidates")
    parsed: dict[str, FieldCandidate] = {}
    if isinstance(raw, dict):
        for field, value in raw.items():
            if isinstance(value, dict) and value.get("value"):
                parsed[field] = FieldCandidate(
                    value=normalize_answer(str(value["value"])),
                    position=int(value.get("position", 0)),
                    score=float(value.get("score", 0.0)),
                    source_line=str(value.get("source_line", "")),
                    occurrence_count=int(value.get("occurrence_count", 1)),
                )
            elif isinstance(value, str) and value:
                parsed[field] = FieldCandidate(
                    value=normalize_answer(value),
                    position=0,
                    score=0.0,
                    source_line="",
                )
    for field, field_candidates in _sample_candidate_lists(sample, config).items():
        if not field_candidates:
            continue
        best = field_candidates[0]
        existing = parsed.get(field)
        if existing is None or (best.score, best.position) > (
            existing.score,
            existing.position,
        ):
            parsed[field] = best
    if parsed:
        return parsed
    return extract_prompt_field_candidates(str(sample.get("target_prompt") or ""), config)


def _sample_candidate_lists(
    sample: dict[str, Any],
    config: Optional[StructuredDeltaFeatureConfig] = None,
) -> dict[str, list[FieldCandidate]]:
    raw = sample.get("prompt_field_candidate_lists")
    parsed: dict[str, list[FieldCandidate]] = {}
    if isinstance(raw, dict):
        for field, values in raw.items():
            if not isinstance(values, list):
                continue
            for value in values:
                if not isinstance(value, dict) or not value.get("value"):
                    continue
                _register_candidate(
                    parsed,
                    field=field,
                    value=str(value["value"]),
                    position=int(value.get("position", 0)),
                    score=float(value.get("score", 0.0)),
                    source_line=str(value.get("source_line", "")),
                    occurrence_count=int(value.get("occurrence_count", 1)),
                    source_type=str(value.get("source_type", "prompt")),
                )
    fresh = extract_prompt_field_candidate_lists(
        str(sample.get("target_prompt") or ""),
        config,
    )
    for field, candidates in fresh.items():
        for candidate in candidates:
            _register_candidate(
                parsed,
                field=field,
                value=candidate.value,
                position=candidate.position,
                score=candidate.score,
                source_line=candidate.source_line,
                occurrence_count=candidate.occurrence_count,
                source_type=candidate.source_type,
            )
    return {
        field: sorted(
            field_candidates,
            key=lambda candidate: (
                candidate.source_type == "prompt",
                candidate.score,
                candidate.position,
            ),
            reverse=True,
        )
        for field, field_candidates in parsed.items()
        if field_candidates
    }


def _register_candidate(
    candidates: dict[str, list[FieldCandidate]],
    *,
    field: str,
    value: str,
    position: int,
    score: float,
    source_line: str,
    occurrence_count: int = 1,
    source_type: str = "prompt",
) -> None:
    if field not in FIELDS:
        return
    normalized_value = normalize_answer(value)
    if not normalized_value or _is_placeholder_value(normalized_value):
        return
    existing = next(
        (
            candidate
            for candidate in candidates.setdefault(field, [])
            if candidate.value == normalized_value and candidate.source_type == source_type
        ),
        None,
    )
    if existing is not None:
        existing.occurrence_count += occurrence_count
        if score > existing.score:
            existing.score = score
            existing.position = position
            existing.source_line = source_line
        return
    candidates.setdefault(field, []).append(
        FieldCandidate(
            value=normalized_value,
            position=position,
            score=score,
            source_line=source_line,
            occurrence_count=occurrence_count,
            source_type=source_type,
        )
    )


def _is_placeholder_value(value: str) -> bool:
    """Return whether a candidate is an instruction placeholder, not data."""

    stripped = value.strip().lower()
    return (
        stripped.startswith("<")
        and stripped.endswith(">")
        or stripped in {"name", "owner name", "band", "limit", "route"}
    )


def _hash_text_features(text: str, hash_dim: int) -> list[float]:
    values = [0.0 for _ in range(hash_dim)]
    tokens = re.findall(r"[A-Za-z0-9_.%-]+", text.lower())
    if not tokens:
        return values
    scale = 1.0 / math.sqrt(len(tokens))
    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8"), usedforsecurity=False).digest()
        idx = int.from_bytes(digest[:4], "little") % hash_dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        values[idx] += sign * scale
    return values


def _delta_text_for_hash(
    target_prompt: str,
    selective_output: str,
    candidates: dict[str, FieldCandidate],
) -> str:
    lines = [target_prompt[-1600:], selective_output]
    lines.extend(candidate.source_line for candidate in candidates.values())
    return "\n".join(lines)


def _pattern_fields(pattern: str) -> Optional[tuple[str, str]]:
    mapping = {
        "route_owner": ("route", "owner"),
        "priority_limit": ("priority", "limit"),
        "owner_status": ("owner", "priority"),
        "route_limit": ("route", "limit"),
        "route_priority": ("route", "priority"),
        "owner_priority": ("owner", "priority"),
    }
    return mapping.get(pattern)


def _candidate_pair_patterns(
    sample: dict[str, Any],
    pattern: str,
    config: StructuredDeltaFeatureConfig,
) -> list[str]:
    if pattern and pattern != "none":
        return [pattern] if _pattern_fields(pattern) is not None else []
    return infer_coupled_field_patterns(sample, config)


def _coupled_consistency_score(
    pair_candidate: PairCandidate,
    sample: dict[str, Any],
) -> float:
    score = 0.0
    if pair_candidate.same_source_line:
        score += 1.25
    if pair_candidate.same_source_type:
        score += 0.25
    if pair_candidate.source_types == ("prompt", "prompt"):
        score += 0.25
    for line in dict.fromkeys(pair_candidate.source_lines):
        lowered = line.lower()
        if _line_contains_both_fields(line, pair_candidate.fields):
            score += 0.75
        if _line_contains_values(line, pair_candidate.values):
            score += 0.75
        score += max(-0.75, min(1.25, _line_priority_score(line) / 8.0))
        if "final" in lowered or "corrected" in lowered or "review" in lowered:
            score += 0.50
        if "carry-forward" in lowered or "initial worksheet" in lowered:
            score -= 1.00
    distance = abs(pair_candidate.positions[0] - pair_candidate.positions[1])
    score -= min(1.0, _safe_div(distance, 1024.0))
    if coupled_field_pattern(sample) == pair_candidate.pattern:
        score += 0.25
    return score


def _line_contains_values(line: str, values: tuple[str, str]) -> bool:
    lowered = normalize_answer(line)
    return all(value and value in lowered for value in values)


def _pair_candidate_priority(candidate: PairCandidate) -> tuple[float, ...]:
    distance = abs(candidate.positions[0] - candidate.positions[1])
    return (
        1.0 if candidate.same_source_line else 0.0,
        1.0 if candidate.same_source_type else 0.0,
        1.0 if "prompt" in candidate.source_types else 0.0,
        float(candidate.scores[0] + candidate.scores[1]),
        -float(distance),
    )


def _line_contains_both_fields(line: str, fields: tuple[str, str]) -> bool:
    if not line:
        return False
    parsed = parse_structured_fields(line)
    if all(field in parsed for field in fields):
        return True
    lowered = line.lower()
    return all(_field_mentioned_in_line(lowered, field) for field in fields)


def _field_mentioned_in_line(line: str, field: str) -> bool:
    aliases = {
        "route": ("route", "route code", "routing code"),
        "priority": ("priority", "priority band"),
        "owner": ("owner", "handoff owner", "escalation owner"),
        "limit": ("limit", "variance limit", "closing limit"),
    }
    return any(alias in line for alias in aliases.get(field, (field,)))
