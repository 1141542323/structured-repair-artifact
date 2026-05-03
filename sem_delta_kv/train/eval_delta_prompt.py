# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Offline evaluation for selective output plus structured delta correction."""

# Standard
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Optional

# Third Party
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Local
from delta_prompt.structured_delta import (  # noqa: E402
    FIELDS,
    FieldCandidateScorer,
    PairCandidateScorer,
    StructuredDeltaFeatureConfig,
    StructuredDeltaModel,
    coupled_field_pattern,
    format_structured_answer,
    is_correct_answer,
    parse_structured_fields,
    predict_with_candidate_scorer,
    predict_with_joint_scorer,
    predict_with_model,
)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument(
        "--subset",
        choices=["all", "train", "heldout"],
        default="all",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pair-weight", type=float, default=None)
    parser.add_argument("--consistency-weight", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    """Evaluate a trained structured delta checkpoint."""

    args = parse_args()
    samples = _load_jsonl(args.data)
    samples = _filter_samples_by_subset(samples, args.split_manifest, args.subset)
    model, feature_config, checkpoint_threshold, model_kind = _load_model(
        args.checkpoint,
        _resolve_device(args.device),
    )
    _apply_joint_weight_overrides(
        model,
        model_kind,
        pair_weight=args.pair_weight,
        consistency_weight=args.consistency_weight,
    )
    threshold = checkpoint_threshold if args.threshold is None else args.threshold
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / "delta_predictions.jsonl"
    summary_path = args.output_dir / "delta_summary.json"

    summary = _evaluate_samples(
        samples=samples,
        model=model,
        feature_config=feature_config,
        threshold=threshold,
        predictions_path=predictions_path,
        model_kind=model_kind,
    )
    summary.update(
        {
            "data": str(args.data),
            "checkpoint": str(args.checkpoint),
            "predictions_path": str(predictions_path),
            "threshold": threshold,
            "subset": args.subset,
            "split_manifest": None
            if args.split_manifest is None
            else str(args.split_manifest),
            "model_kind": model_kind,
            "pair_weight": (
                None
                if model_kind != "joint_scorer"
                else float(model.get("pair_weight", 1.0))
            ),
            "consistency_weight": (
                None
                if model_kind != "joint_scorer"
                else float(model.get("consistency_weight", 0.75))
            ),
        }
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def _load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[Any, StructuredDeltaFeatureConfig, float, str]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = dict(checkpoint["model_config"])
    model_kind = str(checkpoint.get("model_kind", "override_head"))
    if model_kind == "joint_scorer":
        field_model = FieldCandidateScorer(
            **model_config["field_model_config"]
        ).to(device)
        pair_model = PairCandidateScorer(
            **model_config["pair_model_config"]
        ).to(device)
        field_model.load_state_dict(checkpoint["state_dict"]["field_model"])
        pair_model.load_state_dict(checkpoint["state_dict"]["pair_model"])
        field_model.eval()
        pair_model.eval()
        model = {
            "field_model": field_model,
            "pair_model": pair_model,
            "pair_weight": float(model_config.get("pair_weight", 1.0)),
            "consistency_weight": float(model_config.get("consistency_weight", 0.75)),
        }
    elif model_kind == "candidate_scorer":
        model = FieldCandidateScorer(**model_config).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
    else:
        model = StructuredDeltaModel(**model_config).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
    feature_config = StructuredDeltaFeatureConfig(**checkpoint["feature_config"])
    return model, feature_config, float(checkpoint.get("threshold", 0.50)), model_kind


def _apply_joint_weight_overrides(
    model: Any,
    model_kind: str,
    *,
    pair_weight: Optional[float],
    consistency_weight: Optional[float],
) -> None:
    """Apply optional joint-scorer weight overrides in-place."""

    if model_kind != "joint_scorer":
        return
    if pair_weight is not None:
        model["pair_weight"] = float(pair_weight)
    if consistency_weight is not None:
        model["consistency_weight"] = float(consistency_weight)


def _evaluate_samples(
    *,
    samples: list[dict[str, Any]],
    model: StructuredDeltaModel,
    feature_config: StructuredDeltaFeatureConfig,
    threshold: float,
    predictions_path: Path,
    model_kind: str,
) -> dict[str, Any]:
    selective_correct = 0
    baseline_correct = 0
    delta_correct = 0
    repaired = 0
    broken = 0
    compared = 0
    override_counter: Counter[str] = Counter()
    trap_counter: Counter[str] = Counter()
    disagreement_counter: Counter[str] = Counter()
    baseline_selective_agree = 0
    baseline_delta_agree = 0
    selective_delta_agree = 0
    field_totals = Counter()
    field_baseline_correct = Counter()
    field_selective_correct = Counter()
    field_delta_correct = Counter()
    failure_cases: list[dict[str, Any]] = []
    overcorrection_cases: list[dict[str, Any]] = []
    delta_postprocess_ms_values: list[Optional[float]] = []

    with predictions_path.open("w", encoding="utf-8") as out:
        for sample in samples:
            gold = sample.get("gold_answer") or sample.get("target_for_delta")
            baseline_fields = parse_structured_fields(sample.get("baseline_output"))
            selective_fields = parse_structured_fields(sample.get("selective_output"))
            before = is_correct_answer(sample.get("selective_output"), gold)
            baseline_ok = is_correct_answer(sample.get("baseline_output"), gold)
            delta_started = time.perf_counter()
            if model_kind == "joint_scorer":
                prediction = predict_with_joint_scorer(
                    model["field_model"],
                    model["pair_model"],
                    sample,
                    config=feature_config,
                    device=next(model["field_model"].parameters()).device,
                    pair_weight=float(model.get("pair_weight", 1.0)),
                    consistency_weight=float(model.get("consistency_weight", 0.75)),
                )
            elif model_kind == "candidate_scorer":
                prediction = predict_with_candidate_scorer(
                    model,
                    sample,
                    config=feature_config,
                    device=next(model.parameters()).device,
                )
            else:
                prediction = predict_with_model(
                    model,
                    sample,
                    threshold=threshold,
                    config=feature_config,
                    device=next(model.parameters()).device,
                )
            delta_postprocess_ms = (time.perf_counter() - delta_started) * 1000.0
            delta_postprocess_ms_values.append(delta_postprocess_ms)
            delta_fields = parse_structured_fields(prediction.corrected_answer)
            gold_fields = parse_structured_fields(gold)
            after = is_correct_answer(prediction.corrected_answer, gold)
            selective_correct += int(before)
            baseline_correct += int(baseline_ok)
            delta_correct += int(after)
            repaired += int((not before) and after)
            broken += int(before and (not after))
            compared += 1
            override_counter.update(prediction.override_fields)
            trap_counter.update(sample.get("target_trap_types", []))
            baseline_selective_agree += int(
                format_structured_answer(baseline_fields)
                == format_structured_answer(selective_fields)
            )
            baseline_delta_agree += int(
                format_structured_answer(baseline_fields)
                == format_structured_answer(delta_fields)
            )
            selective_delta_agree += int(
                format_structured_answer(selective_fields)
                == format_structured_answer(delta_fields)
            )
            for field in FIELDS:
                if field not in gold_fields:
                    continue
                field_totals[field] += 1
                field_baseline_correct[field] += int(
                    baseline_fields.get(field) == gold_fields.get(field)
                )
                field_selective_correct[field] += int(
                    selective_fields.get(field) == gold_fields.get(field)
                )
                field_delta_correct[field] += int(
                    delta_fields.get(field) == gold_fields.get(field)
                )
            disagreement = _disagreement_type(baseline_ok, before, after)
            disagreement_counter[disagreement] += 1
            if (not after) and len(failure_cases) < 20:
                failure_cases.append(
                    _case_record(
                        sample=sample,
                        prediction=prediction,
                        gold=gold,
                        baseline_ok=baseline_ok,
                        selective_ok=before,
                        delta_ok=after,
                    )
                )
            if before and (not after) and len(overcorrection_cases) < 20:
                overcorrection_cases.append(
                    _case_record(
                        sample=sample,
                        prediction=prediction,
                        gold=gold,
                        baseline_ok=baseline_ok,
                        selective_ok=before,
                        delta_ok=after,
                    )
                )
            out.write(
                json.dumps(
                    {
                        "sample_id": sample.get("sample_id"),
                        "pair_id": sample.get("pair_id"),
                        "cluster_id": sample.get("cluster_id"),
                        "variant_id": sample.get("variant_id"),
                        "request_id": sample.get("request_id"),
                        "target_trap_types": sample.get("target_trap_types", []),
                        "coupled_field_pattern": _sample_coupled_field_pattern(sample),
                        "gold_answer": gold,
                        "baseline_output": sample.get("baseline_output"),
                        "selective_output": sample.get("selective_output"),
                        "selective_plus_delta_output": prediction.corrected_answer,
                        "baseline_correct": baseline_ok,
                        "selective_correct": before,
                        "selective_plus_delta_correct": after,
                        "delta_postprocess_ms": delta_postprocess_ms,
                        "override_fields": prediction.override_fields,
                        "probabilities": prediction.probabilities,
                        "prompt_candidates": prediction.prompt_candidates,
                        "selective_fields": prediction.selective_fields,
                        "gold_fields": gold_fields,
                        "disagreement_type": disagreement,
                        "prediction_metadata": prediction.metadata,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    return {
        "num_samples": compared,
        "baseline_accuracy": _ratio(baseline_correct, compared),
        "selective_accuracy": _ratio(selective_correct, compared),
        "selective_plus_delta_accuracy": _ratio(delta_correct, compared),
        "repaired_cases": repaired,
        "broken_cases": broken,
        "net_gain": repaired - broken,
        "avg_delta_postprocess_ms": _mean(delta_postprocess_ms_values),
        "median_delta_postprocess_ms": _median(delta_postprocess_ms_values),
        "p95_delta_postprocess_ms": _percentile(
            delta_postprocess_ms_values,
            0.95,
        ),
        "baseline_selective_agreement": _ratio(baseline_selective_agree, compared),
        "baseline_delta_agreement": _ratio(baseline_delta_agree, compared),
        "selective_delta_agreement": _ratio(selective_delta_agree, compared),
        "override_field_counts": dict(override_counter),
        "target_trap_type_counts": dict(trap_counter),
        "disagreement_type_counts": dict(disagreement_counter),
        "by_field_accuracy": {
            field: {
                "baseline_accuracy": _ratio(field_baseline_correct[field], field_totals[field]),
                "selective_accuracy": _ratio(field_selective_correct[field], field_totals[field]),
                "selective_plus_delta_accuracy": _ratio(field_delta_correct[field], field_totals[field]),
                "num_samples": field_totals[field],
            }
            for field in FIELDS
        },
        "by_trap_type_accuracy": _by_trap_type_accuracy(samples, predictions_path),
        "by_coupled_field_pattern_accuracy": _by_coupled_field_pattern_accuracy(
            predictions_path
        ),
        "failure_cases": failure_cases,
        "overcorrection_cases": overcorrection_cases,
        "feature_dim": _feature_dim(model, model_kind),
        "fields": list(FIELDS),
    }


def _filter_samples_by_subset(
    samples: list[dict[str, Any]],
    split_manifest_path: Optional[Path],
    subset: str,
) -> list[dict[str, Any]]:
    if subset == "all" or split_manifest_path is None:
        return samples
    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    wanted = (
        set(manifest.get("train_sample_ids", []))
        if subset == "train"
        else set(manifest.get("heldout_sample_ids", []))
    )
    return [sample for sample in samples if sample.get("sample_id") in wanted]


def _by_trap_type_accuracy(
    samples: list[dict[str, Any]],
    predictions_path: Path,
) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in predictions_path.open(encoding="utf-8")]
    stats: dict[str, Counter[str]] = {}
    for row in rows:
        for trap in row.get("target_trap_types", []) or ["no_trap"]:
            counter = stats.setdefault(str(trap), Counter())
            counter["num_samples"] += 1
            counter["baseline_correct"] += int(row.get("baseline_correct", False))
            counter["selective_correct"] += int(row.get("selective_correct", False))
            counter["delta_correct"] += int(
                row.get("selective_plus_delta_correct", False)
            )
            counter["repaired"] += int(
                (not row.get("selective_correct", False))
                and row.get("selective_plus_delta_correct", False)
            )
            counter["broken"] += int(
                row.get("selective_correct", False)
                and (not row.get("selective_plus_delta_correct", False))
            )
    return {
        trap: {
            "num_samples": counter["num_samples"],
            "baseline_accuracy": _ratio(counter["baseline_correct"], counter["num_samples"]),
            "selective_accuracy": _ratio(counter["selective_correct"], counter["num_samples"]),
            "selective_plus_delta_accuracy": _ratio(counter["delta_correct"], counter["num_samples"]),
            "repaired_cases": counter["repaired"],
            "broken_cases": counter["broken"],
            "net_gain": counter["repaired"] - counter["broken"],
        }
        for trap, counter in sorted(stats.items())
    }


def _by_coupled_field_pattern_accuracy(
    predictions_path: Path,
) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in predictions_path.open(encoding="utf-8")]
    stats: dict[str, Counter[str]] = {}
    for row in rows:
        pattern = str(row.get("coupled_field_pattern") or "none")
        counter = stats.setdefault(pattern, Counter())
        counter["num_samples"] += 1
        counter["baseline_correct"] += int(row.get("baseline_correct", False))
        counter["selective_correct"] += int(row.get("selective_correct", False))
        counter["delta_correct"] += int(
            row.get("selective_plus_delta_correct", False)
        )
        counter["repaired"] += int(
            (not row.get("selective_correct", False))
            and row.get("selective_plus_delta_correct", False)
        )
        counter["broken"] += int(
            row.get("selective_correct", False)
            and (not row.get("selective_plus_delta_correct", False))
        )
    return {
        pattern: {
            "num_samples": counter["num_samples"],
            "baseline_accuracy": _ratio(
                counter["baseline_correct"],
                counter["num_samples"],
            ),
            "selective_accuracy": _ratio(
                counter["selective_correct"],
                counter["num_samples"],
            ),
            "selective_plus_delta_accuracy": _ratio(
                counter["delta_correct"],
                counter["num_samples"],
            ),
            "repaired_cases": counter["repaired"],
            "broken_cases": counter["broken"],
            "net_gain": counter["repaired"] - counter["broken"],
        }
        for pattern, counter in sorted(stats.items())
    }


def _sample_coupled_field_pattern(sample: dict[str, Any]) -> str:
    """Return the explicit pattern label when available."""

    explicit = sample.get("coupled_field_pattern")
    if explicit:
        return str(explicit)
    return coupled_field_pattern(sample)


def _disagreement_type(
    baseline_ok: bool,
    selective_ok: bool,
    delta_ok: bool,
) -> str:
    if selective_ok == delta_ok == baseline_ok:
        return "all_same"
    if (not selective_ok) and delta_ok:
        return "repaired"
    if selective_ok and (not delta_ok):
        return "overcorrection"
    if baseline_ok and (not selective_ok) and (not delta_ok):
        return "still_wrong_vs_baseline"
    return "other"


def _case_record(
    *,
    sample: dict[str, Any],
    prediction: Any,
    gold: Optional[str],
    baseline_ok: bool,
    selective_ok: bool,
    delta_ok: bool,
) -> dict[str, Any]:
    return {
        "sample_id": sample.get("sample_id"),
        "request_id": sample.get("request_id"),
        "cluster_id": sample.get("cluster_id"),
        "variant_id": sample.get("variant_id"),
        "target_trap_types": sample.get("target_trap_types", []),
        "gold_answer": gold,
        "baseline_output": sample.get("baseline_output"),
        "selective_output": sample.get("selective_output"),
        "selective_plus_delta_output": prediction.corrected_answer,
        "override_fields": prediction.override_fields,
        "probabilities": prediction.probabilities,
        "baseline_correct": baseline_ok,
        "selective_correct": selective_ok,
        "selective_plus_delta_correct": delta_ok,
    }


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    if denominator == 0:
        return None
    return numerator / denominator


def _mean(values: list[Optional[float]]) -> Optional[float]:
    vals = [float(value) for value in values if value is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _median(values: list[Optional[float]]) -> Optional[float]:
    vals = [float(value) for value in values if value is not None]
    if not vals:
        return None
    return float(statistics.median(vals))


def _percentile(
    values: list[Optional[float]],
    quantile: float,
) -> Optional[float]:
    vals = sorted(float(value) for value in values if value is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    index = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * quantile))))
    return vals[index]


def _feature_dim(model: Any, model_kind: str) -> int:
    if model_kind == "joint_scorer":
        return int(model["field_model"].input_dim)
    return int(getattr(model, "input_dim", 0))


if __name__ == "__main__":
    main()
