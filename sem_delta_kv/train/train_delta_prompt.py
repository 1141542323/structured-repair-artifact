# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Train the lightweight structured delta correction head."""

# Standard
import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any

# Third Party
import torch
import torch.nn.functional as F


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
    apply_delta_prediction,
    build_candidate_feature_vector,
    build_candidate_label,
    build_feature_vector,
    build_field_candidate_options,
    build_override_labels,
    build_pair_candidate_feature_vector,
    build_pair_candidate_label,
    build_pair_candidate_options,
    is_correct_answer,
    predict_with_candidate_scorer,
    predict_with_joint_scorer,
)
from train.delta_dataset_utils import build_group_split  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument(
        "--split-mode",
        choices=[
            "cluster",
            "trap_type",
            "trap_signature",
            "field_pattern",
            "lexical_template",
            "coupled_field_pattern",
        ],
        default="cluster",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hash-dim", type=int, default=128)
    parser.add_argument(
        "--model-kind",
        choices=["candidate_scorer", "override_head", "joint_scorer"],
        default="joint_scorer",
    )
    parser.add_argument("--pair-weight", type=float, default=1.0)
    parser.add_argument("--consistency-weight", type=float, default=0.75)
    return parser.parse_args()


def main() -> None:
    """Train and save a structured delta checkpoint."""

    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    samples = _load_jsonl(args.train_data)
    if not samples:
        raise ValueError(f"No samples found in {args.train_data}")

    feature_config = StructuredDeltaFeatureConfig(
        hash_dim=args.hash_dim,
        consistency_weight=args.consistency_weight,
    )
    train_idx, val_idx, split_summary = build_group_split(
        samples,
        split_mode=args.split_mode,
        holdout_fraction=args.val_fraction,
        seed=args.seed,
    )
    if args.model_kind == "candidate_scorer":
        _train_candidate_scorer(
            args=args,
            samples=samples,
            feature_config=feature_config,
            train_idx=train_idx,
            val_idx=val_idx,
            split_summary=split_summary,
        )
        return
    if args.model_kind == "joint_scorer":
        _train_joint_scorer(
            args=args,
            samples=samples,
            feature_config=feature_config,
            train_idx=train_idx,
            val_idx=val_idx,
            split_summary=split_summary,
        )
        return

    features, labels = _tensorize(samples, feature_config)
    device = _resolve_device(args.device)
    model = StructuredDeltaModel(
        input_dim=features.size(1),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = train_idx[:]
        random.shuffle(shuffled)
        train_losses: list[float] = []
        for start in range(0, len(shuffled), args.batch_size):
            batch_idx = shuffled[start : start + args.batch_size]
            x = features[batch_idx].to(device)
            y = labels[batch_idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = _weighted_bce_with_logits(logits, y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu().item()))
        metrics = {
            "epoch": epoch,
            "train_loss": sum(train_losses) / max(1, len(train_losses)),
        }
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics.update(
                _evaluate(
                    model,
                    samples,
                    features,
                    labels,
                    train_idx,
                    val_idx,
                    device,
                )
            )
        history.append(metrics)

    threshold, threshold_metrics = _tune_threshold(
        model,
        samples,
        features,
        val_idx,
        device,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "structured_delta_checkpoint.pt"
    metrics_path = args.output_dir / "train_metrics.json"
    split_manifest_path = args.output_dir / "split_manifest.json"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": {
                "input_dim": features.size(1),
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
            },
            "feature_config": {
                "hash_dim": feature_config.hash_dim,
                "span_scale": feature_config.span_scale,
                "length_scale": feature_config.length_scale,
                "max_tail_chars": feature_config.max_tail_chars,
                "consistency_weight": feature_config.consistency_weight,
                "pair_apply_margin": feature_config.pair_apply_margin,
            },
            "split_mode": args.split_mode,
            "threshold": threshold,
            "fields": list(FIELDS),
            "model_kind": args.model_kind,
        },
        checkpoint_path,
    )
    split_manifest = {
        "split_mode": args.split_mode,
        "train_sample_ids": [samples[idx].get("sample_id") for idx in train_idx],
        "heldout_sample_ids": [samples[idx].get("sample_id") for idx in val_idx],
        "summary": split_summary,
    }
    split_manifest_path.write_text(json.dumps(split_manifest, ensure_ascii=False, indent=2))
    summary = {
        "train_data": str(args.train_data),
        "checkpoint_path": str(checkpoint_path),
        "split_manifest_path": str(split_manifest_path),
        "num_samples": len(samples),
        "num_train_samples": len(train_idx),
        "num_val_samples": len(val_idx),
        "feature_dim": features.size(1),
        "model_kind": args.model_kind,
        "split_mode": args.split_mode,
        "split_summary": split_summary,
        "threshold": threshold,
        "final_epoch": history[-1],
        "threshold_metrics": threshold_metrics,
        "history": history,
    }
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def _tensorize(
    samples: list[dict[str, Any]],
    feature_config: StructuredDeltaFeatureConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    feature_rows: list[list[float]] = []
    label_rows: list[list[float]] = []
    for sample in samples:
        feature_rows.append(build_feature_vector(sample, feature_config)[0])
        label_rows.append(build_override_labels(sample))
    return (
        torch.tensor(feature_rows, dtype=torch.float32),
        torch.tensor(label_rows, dtype=torch.float32),
    )


def _train_candidate_scorer(
    *,
    args: argparse.Namespace,
    samples: list[dict[str, Any]],
    feature_config: StructuredDeltaFeatureConfig,
    train_idx: list[int],
    val_idx: list[int],
    split_summary: dict[str, Any],
) -> None:
    candidate_features, candidate_labels, candidate_sample_indices = _tensorize_candidates(
        samples,
        feature_config,
    )
    train_sample_set = set(train_idx)
    val_sample_set = set(val_idx)
    train_candidate_idx = [
        idx
        for idx, sample_idx in enumerate(candidate_sample_indices)
        if sample_idx in train_sample_set
    ]
    val_candidate_idx = [
        idx
        for idx, sample_idx in enumerate(candidate_sample_indices)
        if sample_idx in val_sample_set
    ]
    device = _resolve_device(args.device)
    model = FieldCandidateScorer(
        input_dim=candidate_features.size(1),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = train_candidate_idx[:]
        random.shuffle(shuffled)
        train_losses: list[float] = []
        for start in range(0, len(shuffled), args.batch_size):
            batch_idx = shuffled[start : start + args.batch_size]
            x = candidate_features[batch_idx].to(device)
            y = candidate_labels[batch_idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = _weighted_bce_with_logits(logits, y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu().item()))
        metrics = {
            "epoch": epoch,
            "train_loss": sum(train_losses) / max(1, len(train_losses)),
        }
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics.update(
                _evaluate_candidate_scorer(
                    model,
                    samples,
                    candidate_features,
                    candidate_labels,
                    train_candidate_idx,
                    val_candidate_idx,
                    train_idx,
                    val_idx,
                    device,
                )
            )
        history.append(metrics)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "structured_delta_checkpoint.pt"
    metrics_path = args.output_dir / "train_metrics.json"
    split_manifest_path = args.output_dir / "split_manifest.json"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": {
                "input_dim": candidate_features.size(1),
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
            },
            "feature_config": {
                "hash_dim": feature_config.hash_dim,
                "span_scale": feature_config.span_scale,
                "length_scale": feature_config.length_scale,
                "max_tail_chars": feature_config.max_tail_chars,
                "consistency_weight": feature_config.consistency_weight,
                "pair_apply_margin": feature_config.pair_apply_margin,
            },
            "split_mode": args.split_mode,
            "threshold": 0.0,
            "fields": list(FIELDS),
            "model_kind": args.model_kind,
        },
        checkpoint_path,
    )
    split_manifest = {
        "split_mode": args.split_mode,
        "train_sample_ids": [samples[idx].get("sample_id") for idx in train_idx],
        "heldout_sample_ids": [samples[idx].get("sample_id") for idx in val_idx],
        "summary": split_summary,
    }
    split_manifest_path.write_text(json.dumps(split_manifest, ensure_ascii=False, indent=2))
    summary = {
        "train_data": str(args.train_data),
        "checkpoint_path": str(checkpoint_path),
        "split_manifest_path": str(split_manifest_path),
        "num_samples": len(samples),
        "num_train_samples": len(train_idx),
        "num_val_samples": len(val_idx),
        "num_candidate_rows": len(candidate_sample_indices),
        "num_train_candidate_rows": len(train_candidate_idx),
        "num_val_candidate_rows": len(val_candidate_idx),
        "feature_dim": candidate_features.size(1),
        "model_kind": args.model_kind,
        "split_mode": args.split_mode,
        "split_summary": split_summary,
        "threshold": None,
        "final_epoch": history[-1],
        "threshold_metrics": history[-1].get("val_correction_metrics", {}),
        "history": history,
    }
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _train_joint_scorer(
    *,
    args: argparse.Namespace,
    samples: list[dict[str, Any]],
    feature_config: StructuredDeltaFeatureConfig,
    train_idx: list[int],
    val_idx: list[int],
    split_summary: dict[str, Any],
) -> None:
    candidate_features, candidate_labels, candidate_sample_indices = _tensorize_candidates(
        samples,
        feature_config,
    )
    pair_features, pair_labels, pair_sample_indices = _tensorize_pair_candidates(
        samples,
        feature_config,
    )
    train_sample_set = set(train_idx)
    val_sample_set = set(val_idx)
    train_candidate_idx = [
        idx
        for idx, sample_idx in enumerate(candidate_sample_indices)
        if sample_idx in train_sample_set
    ]
    val_candidate_idx = [
        idx
        for idx, sample_idx in enumerate(candidate_sample_indices)
        if sample_idx in val_sample_set
    ]
    train_pair_idx = [
        idx
        for idx, sample_idx in enumerate(pair_sample_indices)
        if sample_idx in train_sample_set
    ]
    val_pair_idx = [
        idx
        for idx, sample_idx in enumerate(pair_sample_indices)
        if sample_idx in val_sample_set
    ]
    device = _resolve_device(args.device)
    field_model = FieldCandidateScorer(
        input_dim=candidate_features.size(1),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    pair_model = PairCandidateScorer(
        input_dim=pair_features.size(1),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    field_optimizer = torch.optim.AdamW(
        field_model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    pair_optimizer = torch.optim.AdamW(
        pair_model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        field_model.train()
        pair_model.train()
        field_shuffled = train_candidate_idx[:]
        random.shuffle(field_shuffled)
        pair_shuffled = train_pair_idx[:]
        random.shuffle(pair_shuffled)
        field_losses: list[float] = []
        pair_losses: list[float] = []
        for start in range(0, len(field_shuffled), args.batch_size):
            batch_idx = field_shuffled[start : start + args.batch_size]
            x = candidate_features[batch_idx].to(device)
            y = candidate_labels[batch_idx].to(device)
            field_optimizer.zero_grad(set_to_none=True)
            logits = field_model(x)
            loss = _weighted_bce_with_logits(logits, y)
            loss.backward()
            field_optimizer.step()
            field_losses.append(float(loss.detach().cpu().item()))
        for start in range(0, len(pair_shuffled), args.batch_size):
            batch_idx = pair_shuffled[start : start + args.batch_size]
            x = pair_features[batch_idx].to(device)
            y = pair_labels[batch_idx].to(device)
            pair_optimizer.zero_grad(set_to_none=True)
            logits = pair_model(x)
            loss = _weighted_bce_with_logits(logits, y)
            loss.backward()
            pair_optimizer.step()
            pair_losses.append(float(loss.detach().cpu().item()))
        metrics = {
            "epoch": epoch,
            "field_train_loss": sum(field_losses) / max(1, len(field_losses)),
            "pair_train_loss": sum(pair_losses) / max(1, len(pair_losses)),
        }
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics.update(
                _evaluate_joint_scorer(
                    field_model,
                    pair_model,
                    samples,
                    candidate_features,
                    candidate_labels,
                    pair_features,
                    pair_labels,
                    train_candidate_idx,
                    val_candidate_idx,
                    train_pair_idx,
                    val_pair_idx,
                    train_idx,
                    val_idx,
                    device,
                    args.pair_weight,
                    args.consistency_weight,
                )
            )
        history.append(metrics)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "structured_delta_checkpoint.pt"
    metrics_path = args.output_dir / "train_metrics.json"
    split_manifest_path = args.output_dir / "split_manifest.json"
    torch.save(
        {
            "state_dict": {
                "field_model": field_model.state_dict(),
                "pair_model": pair_model.state_dict(),
            },
            "model_config": {
                "field_model_config": {
                    "input_dim": candidate_features.size(1),
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                },
                "pair_model_config": {
                    "input_dim": pair_features.size(1),
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                },
                "pair_weight": args.pair_weight,
                "consistency_weight": args.consistency_weight,
            },
            "feature_config": {
                "hash_dim": feature_config.hash_dim,
                "span_scale": feature_config.span_scale,
                "length_scale": feature_config.length_scale,
                "max_tail_chars": feature_config.max_tail_chars,
                "consistency_weight": feature_config.consistency_weight,
                "pair_apply_margin": feature_config.pair_apply_margin,
            },
            "split_mode": args.split_mode,
            "threshold": 0.0,
            "fields": list(FIELDS),
            "model_kind": args.model_kind,
        },
        checkpoint_path,
    )
    split_manifest = {
        "split_mode": args.split_mode,
        "train_sample_ids": [samples[idx].get("sample_id") for idx in train_idx],
        "heldout_sample_ids": [samples[idx].get("sample_id") for idx in val_idx],
        "summary": split_summary,
    }
    split_manifest_path.write_text(json.dumps(split_manifest, ensure_ascii=False, indent=2))
    summary = {
        "train_data": str(args.train_data),
        "checkpoint_path": str(checkpoint_path),
        "split_manifest_path": str(split_manifest_path),
        "num_samples": len(samples),
        "num_train_samples": len(train_idx),
        "num_val_samples": len(val_idx),
        "num_candidate_rows": len(candidate_sample_indices),
        "num_pair_rows": len(pair_sample_indices),
        "num_train_candidate_rows": len(train_candidate_idx),
        "num_val_candidate_rows": len(val_candidate_idx),
        "num_train_pair_rows": len(train_pair_idx),
        "num_val_pair_rows": len(val_pair_idx),
        "field_feature_dim": candidate_features.size(1),
        "pair_feature_dim": pair_features.size(1),
        "model_kind": args.model_kind,
        "pair_weight": args.pair_weight,
        "consistency_weight": args.consistency_weight,
        "split_mode": args.split_mode,
        "split_summary": split_summary,
        "threshold": None,
        "final_epoch": history[-1],
        "threshold_metrics": history[-1].get("val_correction_metrics", {}),
        "history": history,
    }
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _tensorize_candidates(
    samples: list[dict[str, Any]],
    feature_config: StructuredDeltaFeatureConfig,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    feature_rows: list[list[float]] = []
    label_rows: list[float] = []
    sample_indices: list[int] = []
    for sample_idx, sample in enumerate(samples):
        options = build_field_candidate_options(sample, feature_config)
        for field, candidates in options.items():
            for candidate in candidates:
                feature_rows.append(
                    build_candidate_feature_vector(
                        sample,
                        field,
                        candidate,
                        feature_config,
                    )[0]
                )
                label_rows.append(build_candidate_label(sample, field, candidate))
                sample_indices.append(sample_idx)
    return (
        torch.tensor(feature_rows, dtype=torch.float32),
        torch.tensor(label_rows, dtype=torch.float32),
        sample_indices,
    )


def _tensorize_pair_candidates(
    samples: list[dict[str, Any]],
    feature_config: StructuredDeltaFeatureConfig,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    feature_rows: list[list[float]] = []
    label_rows: list[float] = []
    sample_indices: list[int] = []
    for sample_idx, sample in enumerate(samples):
        pattern = sample.get("coupled_field_pattern") or "none"
        for candidate in build_pair_candidate_options(sample, str(pattern), feature_config):
            feature_rows.append(
                build_pair_candidate_feature_vector(
                    sample,
                    candidate,
                    feature_config,
                )[0]
            )
            label_rows.append(build_pair_candidate_label(sample, candidate))
            sample_indices.append(sample_idx)
    if not feature_rows:
        return (
            torch.zeros((0, 1), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.float32),
            [],
        )
    return (
        torch.tensor(feature_rows, dtype=torch.float32),
        torch.tensor(label_rows, dtype=torch.float32),
        sample_indices,
    )


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _evaluate(
    model: StructuredDeltaModel,
    samples: list[dict[str, Any]],
    features: torch.Tensor,
    labels: torch.Tensor,
    train_idx: list[int],
    val_idx: list[int],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        logits = model(features.to(device)).detach().cpu()
        loss_by_row = F.binary_cross_entropy_with_logits(
            logits,
            labels,
            reduction="none",
        ).mean(dim=1)
    return {
        "train_bce": _mean([float(loss_by_row[idx]) for idx in train_idx]),
        "val_bce": _mean([float(loss_by_row[idx]) for idx in val_idx]),
        "val_field_label_accuracy": _field_label_accuracy(
            logits[val_idx],
            labels[val_idx],
        ),
    }


def _evaluate_candidate_scorer(
    model: FieldCandidateScorer,
    samples: list[dict[str, Any]],
    candidate_features: torch.Tensor,
    candidate_labels: torch.Tensor,
    train_candidate_idx: list[int],
    val_candidate_idx: list[int],
    train_sample_idx: list[int],
    val_sample_idx: list[int],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        logits = model(candidate_features.to(device)).detach().cpu()
        loss_by_row = F.binary_cross_entropy_with_logits(
            logits,
            candidate_labels,
            reduction="none",
        )
    return {
        "train_bce": _mean([float(loss_by_row[idx]) for idx in train_candidate_idx]),
        "val_bce": _mean([float(loss_by_row[idx]) for idx in val_candidate_idx]),
        "val_candidate_label_accuracy": _binary_label_accuracy(
            logits[val_candidate_idx],
            candidate_labels[val_candidate_idx],
        ),
        "val_correction_metrics": _candidate_correction_metrics(
            model,
            samples,
            val_sample_idx,
            device,
        ),
        "train_correction_metrics": _candidate_correction_metrics(
            model,
            samples,
            train_sample_idx,
            device,
        ),
    }


def _evaluate_joint_scorer(
    field_model: FieldCandidateScorer,
    pair_model: PairCandidateScorer,
    samples: list[dict[str, Any]],
    candidate_features: torch.Tensor,
    candidate_labels: torch.Tensor,
    pair_features: torch.Tensor,
    pair_labels: torch.Tensor,
    train_candidate_idx: list[int],
    val_candidate_idx: list[int],
    train_pair_idx: list[int],
    val_pair_idx: list[int],
    train_sample_idx: list[int],
    val_sample_idx: list[int],
    device: torch.device,
    pair_weight: float,
    consistency_weight: float,
) -> dict[str, Any]:
    field_model.eval()
    pair_model.eval()
    with torch.no_grad():
        candidate_logits = field_model(candidate_features.to(device)).detach().cpu()
        candidate_loss_by_row = F.binary_cross_entropy_with_logits(
            candidate_logits,
            candidate_labels,
            reduction="none",
        )
        if pair_features.numel() > 0:
            pair_logits = pair_model(pair_features.to(device)).detach().cpu()
            pair_loss_by_row = F.binary_cross_entropy_with_logits(
                pair_logits,
                pair_labels,
                reduction="none",
            )
        else:
            pair_logits = torch.zeros((0,), dtype=torch.float32)
            pair_loss_by_row = torch.zeros((0,), dtype=torch.float32)
    return {
        "field_train_bce": _mean(
            [float(candidate_loss_by_row[idx]) for idx in train_candidate_idx]
        ),
        "field_val_bce": _mean(
            [float(candidate_loss_by_row[idx]) for idx in val_candidate_idx]
        ),
        "pair_train_bce": _mean(
            [float(pair_loss_by_row[idx]) for idx in train_pair_idx]
        ),
        "pair_val_bce": _mean(
            [float(pair_loss_by_row[idx]) for idx in val_pair_idx]
        ),
        "val_candidate_label_accuracy": _binary_label_accuracy(
            candidate_logits[val_candidate_idx],
            candidate_labels[val_candidate_idx],
        ),
        "val_pair_label_accuracy": _binary_label_accuracy(
            pair_logits[val_pair_idx],
            pair_labels[val_pair_idx],
        ) if val_pair_idx else 0.0,
        "val_correction_metrics": _joint_correction_metrics(
            field_model,
            pair_model,
            samples,
            val_sample_idx,
            device,
            pair_weight,
            consistency_weight,
        ),
        "train_correction_metrics": _joint_correction_metrics(
            field_model,
            pair_model,
            samples,
            train_sample_idx,
            device,
            pair_weight,
            consistency_weight,
        ),
    }


def _tune_threshold(
    model: StructuredDeltaModel,
    samples: list[dict[str, Any]],
    features: torch.Tensor,
    val_idx: list[int],
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(features.to(device))).detach().cpu()
    best_threshold = 0.50
    best_metrics: dict[str, Any] = {}
    best_score = -1
    for threshold in thresholds:
        metrics = _correction_metrics(samples, probs, val_idx, threshold)
        score = metrics["selective_plus_delta_correct"]
        if score > best_score:
            best_threshold = threshold
            best_metrics = metrics
            best_score = score
    return best_threshold, best_metrics


def _correction_metrics(
    samples: list[dict[str, Any]],
    probs: torch.Tensor,
    indices: list[int],
    threshold: float,
) -> dict[str, Any]:
    selective_correct = 0
    delta_correct = 0
    repaired = 0
    broken = 0
    for idx in indices:
        sample = samples[idx]
        gold = sample.get("gold_answer") or sample.get("target_for_delta")
        before = is_correct_answer(sample.get("selective_output"), gold)
        prob_map = {
            field: float(probs[idx, field_idx])
            for field_idx, field in enumerate(FIELDS)
        }
        prediction = apply_delta_prediction(sample, prob_map, threshold=threshold)
        after = is_correct_answer(prediction.corrected_answer, gold)
        selective_correct += int(before)
        delta_correct += int(after)
        repaired += int((not before) and after)
        broken += int(before and (not after))
    total = len(indices)
    return {
        "threshold": threshold,
        "num_samples": total,
        "selective_correct": selective_correct,
        "selective_plus_delta_correct": delta_correct,
        "selective_accuracy": selective_correct / total if total else 0.0,
        "selective_plus_delta_accuracy": delta_correct / total if total else 0.0,
        "repaired_cases": repaired,
        "broken_cases": broken,
        "net_gain": repaired - broken,
    }


def _field_label_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    if labels.numel() == 0:
        return 0.0
    preds = (torch.sigmoid(logits) >= 0.5).float()
    return float((preds == labels).float().mean().item())


def _binary_label_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    if labels.numel() == 0:
        return 0.0
    preds = (torch.sigmoid(logits) >= 0.5).float()
    return float((preds == labels).float().mean().item())


def _candidate_correction_metrics(
    model: FieldCandidateScorer,
    samples: list[dict[str, Any]],
    indices: list[int],
    device: torch.device,
) -> dict[str, Any]:
    selective_correct = 0
    delta_correct = 0
    repaired = 0
    broken = 0
    for idx in indices:
        sample = samples[idx]
        gold = sample.get("gold_answer") or sample.get("target_for_delta")
        before = is_correct_answer(sample.get("selective_output"), gold)
        prediction = predict_with_candidate_scorer(
            model,
            sample,
            device=device,
        )
        after = is_correct_answer(prediction.corrected_answer, gold)
        selective_correct += int(before)
        delta_correct += int(after)
        repaired += int((not before) and after)
        broken += int(before and (not after))
    total = len(indices)
    return {
        "num_samples": total,
        "selective_correct": selective_correct,
        "selective_plus_delta_correct": delta_correct,
        "selective_accuracy": selective_correct / total if total else 0.0,
        "selective_plus_delta_accuracy": delta_correct / total if total else 0.0,
        "repaired_cases": repaired,
        "broken_cases": broken,
        "net_gain": repaired - broken,
    }


def _joint_correction_metrics(
    field_model: FieldCandidateScorer,
    pair_model: PairCandidateScorer,
    samples: list[dict[str, Any]],
    indices: list[int],
    device: torch.device,
    pair_weight: float,
    consistency_weight: float,
) -> dict[str, Any]:
    selective_correct = 0
    delta_correct = 0
    repaired = 0
    broken = 0
    for idx in indices:
        sample = samples[idx]
        gold = sample.get("gold_answer") or sample.get("target_for_delta")
        before = is_correct_answer(sample.get("selective_output"), gold)
        prediction = predict_with_joint_scorer(
            field_model,
            pair_model,
            sample,
            device=device,
            pair_weight=pair_weight,
            consistency_weight=consistency_weight,
        )
        after = is_correct_answer(prediction.corrected_answer, gold)
        selective_correct += int(before)
        delta_correct += int(after)
        repaired += int((not before) and after)
        broken += int(before and (not after))
    total = len(indices)
    return {
        "num_samples": total,
        "selective_correct": selective_correct,
        "selective_plus_delta_correct": delta_correct,
        "selective_accuracy": selective_correct / total if total else 0.0,
        "selective_plus_delta_accuracy": delta_correct / total if total else 0.0,
        "repaired_cases": repaired,
        "broken_cases": broken,
        "net_gain": repaired - broken,
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _weighted_bce_with_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    positives = float(labels.sum().item())
    negatives = float(labels.numel() - positives)
    if positives <= 0.0 or negatives <= 0.0:
        return F.binary_cross_entropy_with_logits(logits, labels)
    pos_weight = torch.tensor(
        [max(1.0, min(20.0, negatives / positives))],
        device=logits.device,
        dtype=logits.dtype,
    )
    return F.binary_cross_entropy_with_logits(
        logits,
        labels,
        pos_weight=pos_weight,
    )


if __name__ == "__main__":
    main()
