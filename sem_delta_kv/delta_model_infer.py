# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Standalone inference helper for the structured delta correction model."""

# Standard
import argparse
import json
from pathlib import Path
import sys
from typing import Any, Optional

# Third Party
import torch


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Local
from delta_prompt.structured_delta import (  # noqa: E402
    DeltaPrediction,
    FieldCandidateScorer,
    PairCandidateScorer,
    StructuredDeltaFeatureConfig,
    StructuredDeltaModel,
    predict_with_candidate_scorer,
    predict_with_joint_scorer,
    predict_with_model,
)


class DeltaModelInference:
    """Load and run the offline structured delta correction model."""

    def __init__(
        self,
        model: Any,
        feature_config: StructuredDeltaFeatureConfig,
        threshold: float,
        device: torch.device,
        model_kind: str,
    ) -> None:
        self.model = model
        self.feature_config = feature_config
        self.threshold = threshold
        self.device = device
        self.model_kind = model_kind

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        *,
        device: str = "auto",
        threshold: Optional[float] = None,
    ) -> "DeltaModelInference":
        """Create an inference helper from a saved checkpoint."""

        resolved_device = _resolve_device(device)
        checkpoint = torch.load(checkpoint_path, map_location=resolved_device)
        model_kind = str(checkpoint.get("model_kind", "override_head"))
        if model_kind == "joint_scorer":
            model_config = dict(checkpoint["model_config"])
            field_model = FieldCandidateScorer(
                **model_config["field_model_config"]
            ).to(resolved_device)
            pair_model = PairCandidateScorer(
                **model_config["pair_model_config"]
            ).to(resolved_device)
            field_model.load_state_dict(checkpoint["state_dict"]["field_model"])
            pair_model.load_state_dict(checkpoint["state_dict"]["pair_model"])
            field_model.eval()
            pair_model.eval()
            model = {
                "field_model": field_model,
                "pair_model": pair_model,
                "pair_weight": float(model_config.get("pair_weight", 1.0)),
                "consistency_weight": float(
                    model_config.get("consistency_weight", 0.75)
                ),
            }
        elif model_kind == "candidate_scorer":
            model = FieldCandidateScorer(**checkpoint["model_config"]).to(
                resolved_device
            )
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
        else:
            model = StructuredDeltaModel(**checkpoint["model_config"]).to(
                resolved_device
            )
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
        feature_config = StructuredDeltaFeatureConfig(**checkpoint["feature_config"])
        return cls(
            model=model,
            feature_config=feature_config,
            threshold=float(
                checkpoint.get("threshold", 0.50) if threshold is None else threshold
            ),
            device=resolved_device,
            model_kind=model_kind,
        )

    def predict(
        self,
        *,
        reference_prompt: str,
        target_prompt: str,
        selective_output: str,
        reusable_spans: Optional[list[list[int]]] = None,
        recompute_spans: Optional[list[list[int]]] = None,
        planner_metadata: Optional[dict[str, Any]] = None,
        reference_answer: Optional[str] = None,
    ) -> DeltaPrediction:
        """Return a corrected structured answer proposal for one request."""

        sample = {
            "reference_prompt": reference_prompt,
            "target_prompt": target_prompt,
            "selective_output": selective_output,
            "reusable_spans": reusable_spans or [],
            "recompute_spans": recompute_spans or [],
            "planner_metadata": planner_metadata or {},
            "reference_answer": reference_answer,
        }
        if self.model_kind == "joint_scorer":
            return predict_with_joint_scorer(
                self.model["field_model"],
                self.model["pair_model"],
                sample,
                config=self.feature_config,
                device=self.device,
                pair_weight=float(self.model.get("pair_weight", 1.0)),
                consistency_weight=float(
                    self.model.get("consistency_weight", 0.75)
                ),
            )
        if self.model_kind == "candidate_scorer":
            return predict_with_candidate_scorer(
                self.model,
                sample,
                config=self.feature_config,
                device=self.device,
            )
        return predict_with_model(
            self.model,
            sample,
            threshold=self.threshold,
            config=self.feature_config,
            device=self.device,
        )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sample-json", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    """Run standalone structured delta inference for one sample JSON file."""

    args = parse_args()
    sample = json.loads(args.sample_json.read_text(encoding="utf-8"))
    runner = DeltaModelInference.from_checkpoint(
        args.checkpoint,
        threshold=args.threshold,
        device=args.device,
    )
    prediction = runner.predict(
        reference_prompt=str(sample.get("reference_prompt", "")),
        target_prompt=str(sample.get("target_prompt", "")),
        selective_output=str(sample.get("selective_output", "")),
        reusable_spans=sample.get("reusable_spans"),
        recompute_spans=sample.get("recompute_spans"),
        planner_metadata=sample.get("planner_metadata"),
        reference_answer=sample.get("reference_answer"),
    )
    print(
        json.dumps(
            {
                "corrected_answer": prediction.corrected_answer,
                "override_fields": prediction.override_fields,
                "probabilities": prediction.probabilities,
                "prompt_candidates": prediction.prompt_candidates,
                "selective_fields": prediction.selective_fields,
                "metadata": prediction.metadata,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


if __name__ == "__main__":
    main()
