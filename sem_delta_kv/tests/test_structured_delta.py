# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_prompt.structured_delta import (
    FieldCandidateScorer,
    StructuredDeltaFeatureConfig,
    StructuredDeltaModel,
    apply_delta_prediction,
    build_candidate_feature_vector,
    build_candidate_label,
    build_feature_vector,
    build_field_candidate_options,
    build_override_labels,
    extract_prompt_field_candidates,
    extract_prompt_field_candidate_lists,
)


def test_extract_prompt_field_candidates_prefers_final_revision() -> None:
    prompt = """
    Consolidated result. route=RT-00-01; priority=green; owner=Jon Bell; limit=2.00%.
    Final revision. Post-review values for handoff: route=RT-00-01; priority=green; owner=Jon Bell; limit=2.15%.
    Handoff close. Use the latest corrected record above for the final line.
    """
    candidates = extract_prompt_field_candidates(prompt)
    assert candidates["limit"].value == "2.15%"
    candidate_lists = extract_prompt_field_candidate_lists(prompt)
    assert candidate_lists["limit"][0].value == "2.15%"


def test_structured_delta_features_and_prediction() -> None:
    sample = {
        "reference_prompt": "route=RT-00-01; priority=green; owner=Jon Bell; limit=2.00%",
        "target_prompt": (
            "Consolidated result. route=RT-00-01; priority=green; owner=Jon Bell; "
            "limit=2.00%.\n"
            "Final revision. Post-review values for handoff: route=RT-00-01; "
            "priority=green; owner=Jon Bell; limit=2.15%."
        ),
        "reference_answer": "route=RT-00-01; priority=green; owner=Jon Bell; limit=2.00%",
        "gold_answer": "route=RT-00-01; priority=green; owner=Jon Bell; limit=2.15%",
        "target_for_delta": "route=RT-00-01; priority=green; owner=Jon Bell; limit=2.15%",
        "selective_output": "route=RT-00-01; priority=green; owner=Jon Bell; limit=2.00%",
        "reusable_spans": [[0, 10]],
        "recompute_spans": [[10, 12]],
    }
    features, _metadata = build_feature_vector(
        sample,
        StructuredDeltaFeatureConfig(hash_dim=16),
    )
    assert len(features) > 16
    assert build_override_labels(sample) == [0.0, 0.0, 0.0, 1.0]

    model = StructuredDeltaModel(input_dim=len(features), hidden_dim=8)
    logits = model(torch.tensor([features], dtype=torch.float32))
    assert logits.shape == (1, 4)

    candidate_options = build_field_candidate_options(sample)
    assert any(candidate.value == "2.15%" for candidate in candidate_options["limit"])
    candidate = next(
        candidate for candidate in candidate_options["limit"] if candidate.value == "2.15%"
    )
    candidate_features, _metadata = build_candidate_feature_vector(
        sample,
        "limit",
        candidate,
        StructuredDeltaFeatureConfig(hash_dim=16),
    )
    assert build_candidate_label(sample, "limit", candidate) == 1.0
    scorer = FieldCandidateScorer(input_dim=len(candidate_features), hidden_dim=8)
    candidate_logits = scorer(torch.tensor([candidate_features], dtype=torch.float32))
    assert candidate_logits.shape == (1,)

    prediction = apply_delta_prediction(
        sample,
        {"route": 0.1, "priority": 0.1, "owner": 0.1, "limit": 0.9},
        threshold=0.5,
    )
    assert prediction.corrected_answer.endswith("limit=2.15%")
