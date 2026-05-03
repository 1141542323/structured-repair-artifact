# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
import re
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import PlannerFlags


class FusionPipeline:
    """
    End-to-end experiment pipeline:
    request -> retrieval -> matching -> alignment -> selector -> prompt augmentation -> backend generate

    Notes:
    - This is an experiment-layer end-to-end system.
    - It records SemShare/CacheBlend/KVShare planning stats and supports clean ablations.
    - It does NOT patch vLLM kernel internals by itself.
    """

    def __init__(
        self,
        token_adapter,
        reference_store,
        exact_matcher=None,
        semantic_matcher=None,
        aligner=None,
        cacheblend_selector=None,
        kvshare_selector=None,
        hybrid_selector=None,
        delta_prompt_generator=None,
        backend=None,
    ):
        self.token_adapter = token_adapter
        self.reference_store = reference_store
        self.exact_matcher = exact_matcher
        self.semantic_matcher = semantic_matcher
        self.aligner = aligner
        self.cacheblend_selector = cacheblend_selector
        self.kvshare_selector = kvshare_selector
        self.hybrid_selector = hybrid_selector
        self.delta_prompt_generator = delta_prompt_generator
        self.backend = backend

    @staticmethod
    def _safe_prompt_embedding(token_embeddings: np.ndarray) -> Optional[np.ndarray]:
        if token_embeddings is None or token_embeddings.size == 0:
            return None
        return token_embeddings.mean(axis=0)

    @staticmethod
    def _safe_matched_ratio(alignment_result: Any) -> float:
        if alignment_result is None:
            return 0.0
        stats = getattr(alignment_result, "stats", None)
        if isinstance(stats, dict):
            return float(stats.get("matched_ratio", 0.0))
        if hasattr(stats, "matched_ratio"):
            return float(getattr(stats, "matched_ratio"))
        return 0.0

    @staticmethod
    def _safe_num_mismatched(alignment_result: Any) -> int:
        if alignment_result is None:
            return 0
        mismatch_mask = getattr(alignment_result, "mismatch_mask", None)
        if mismatch_mask is None:
            return 0
        try:
            return int(np.asarray(mismatch_mask).astype(np.int32).sum())
        except Exception:
            return 0

    @staticmethod
    def _safe_indices_count(selection_result: Any) -> int:
        if selection_result is None:
            return 0
        for key in ["selected_indices", "indices", "recompute_indices"]:
            value = getattr(selection_result, key, None)
            if value is not None:
                try:
                    return len(value)
                except Exception:
                    pass
        if isinstance(selection_result, dict):
            for key in ["selected_indices", "indices", "recompute_indices"]:
                value = selection_result.get(key)
                if value is not None:
                    return len(value)
        return 0

    @staticmethod
    def _extract_final_answer(text: str) -> str:
        if text is None:
            return ""
        m = re.search(r"####\s*([-+]?\d+(?:[\.,]\d+)?)", text)
        if m:
            return m.group(1).replace(",", "")
        nums = re.findall(r"[-+]?\d+(?:[\.,]\d+)?", text)
        if nums:
            return nums[-1].replace(",", "")
        return text.strip()

    def _retrieve_reference(
        self,
        flags: PlannerFlags,
        target_token_ids: Sequence[int],
        target_prompt_emb: Optional[np.ndarray],
    ):
        if not flags.use_reference_retrieval:
            return None, None
        candidate = self.reference_store.find_best(
            target_token_ids=target_token_ids,
            target_prompt_emb=target_prompt_emb,
        )
        if candidate is None:
            return None, None
        item = self.reference_store.get_by_index(candidate.request_index)
        return candidate, item

    def _build_alignment(
        self,
        flags: PlannerFlags,
        target_token_ids: Sequence[int],
        ref_token_ids: Sequence[int],
        target_embeddings: np.ndarray,
        ref_embeddings: np.ndarray,
    ):
        exact_spans = []
        semantic_candidates = {}

        if flags.use_exact_match and self.exact_matcher is not None:
            exact_spans = self.exact_matcher.match(
                target_tokens=target_token_ids,
                ref_tokens=ref_token_ids,
            )

        if flags.use_semantic_match and self.semantic_matcher is not None:
            semantic_candidates = self.semantic_matcher.match(
                target_tokens=target_token_ids,
                ref_tokens=ref_token_ids,
                target_embeddings=target_embeddings,
                ref_embeddings=ref_embeddings,
            )

        if self.aligner is None:
            return None, exact_spans, semantic_candidates

        alignment_result = self.aligner.align(
            target_tokens=target_token_ids,
            ref_tokens=ref_token_ids,
            exact_spans=exact_spans,
            semantic_candidates=semantic_candidates,
        )
        return alignment_result, exact_spans, semantic_candidates

    def _select_tokens(self, flags: PlannerFlags, alignment_result: Any) -> Tuple[str, Any]:
        if alignment_result is None:
            return "none", None

        if flags.use_hybrid_selector and self.hybrid_selector is not None:
            return "hybrid", self.hybrid_selector.select(alignment_result)

        if flags.use_kvshare_selector and self.kvshare_selector is not None:
            return "kvshare", self.kvshare_selector.select(alignment_result)

        if flags.use_cacheblend_selector and self.cacheblend_selector is not None:
            return "cacheblend", self.cacheblend_selector.select(alignment_result)

        return "none", None

    def _augment_prompt(
        self,
        flags: PlannerFlags,
        original_prompt: str,
        ref_item: Any,
        selection_result: Any,
    ) -> str:
        if not flags.use_delta_prompt or self.delta_prompt_generator is None or ref_item is None:
            return original_prompt

        ref_text = getattr(ref_item, "prompt", "")
        try:
            delta_text = self.delta_prompt_generator.generate_delta_prompt(
                source_prompt=ref_text,
                target_prompt=original_prompt,
                selection_result=selection_result,
            )
            if delta_text:
                return f"{delta_text}\n\n{original_prompt}"
        except Exception:
            return original_prompt
        return original_prompt

    @staticmethod
    def _build_reuse_plan(
        item: Dict[str, Any],
        ref_item: Any,
        alignment_result: Any,
        selection_result: Any,
    ):
        if alignment_result is None or selection_result is None:
            return None

        try:
            from runtime.reuse_plan import ReuseExecutionPlan
        except ImportError:  # pragma: no cover - package execution fallback
            from ..runtime.reuse_plan import ReuseExecutionPlan

        confidence = float(
            getattr(alignment_result, "stats", {}).get("avg_match_score", 0.0) or 0.0
        )
        return ReuseExecutionPlan.from_alignment_and_selection(
            alignment_result=alignment_result,
            selection_result=selection_result,
            request_id=item.get("request_id"),
            ref_request_id=getattr(ref_item, "request_id", None),
            confidence=confidence,
            metadata={
                "selection_name": getattr(selection_result, "stats", {}),
                "source": "FusionPipeline._build_reuse_plan",
            },
        )

    def run_one(self, item: Dict[str, Any], flags: PlannerFlags) -> Dict[str, Any]:
        encoded = self.token_adapter.encode_and_embed(item["prompt"])
        target_prompt_emb = self._safe_prompt_embedding(encoded.embeddings)

        ref_candidate, ref_item = self._retrieve_reference(
            flags=flags,
            target_token_ids=encoded.token_ids,
            target_prompt_emb=target_prompt_emb,
        )

        alignment_result = None
        exact_spans = []
        semantic_candidates = {}
        selection_name = "none"
        selection_result = None
        modified_prompt = item["prompt"]

        if ref_item is not None:
            ref_embeddings = ref_item.metadata.get("token_embeddings")
            alignment_result, exact_spans, semantic_candidates = self._build_alignment(
                flags=flags,
                target_token_ids=encoded.token_ids,
                ref_token_ids=ref_item.token_ids,
                target_embeddings=encoded.embeddings,
                ref_embeddings=ref_embeddings,
            )
            selection_name, selection_result = self._select_tokens(flags, alignment_result)
            modified_prompt = self._augment_prompt(flags, item["prompt"], ref_item, selection_result)

        reuse_plan = None
        if ref_item is not None and selection_result is not None:
            reuse_plan = self._build_reuse_plan(
                item=item,
                ref_item=ref_item,
                alignment_result=alignment_result,
                selection_result=selection_result,
            )

        if reuse_plan is not None and getattr(
            self.backend, "supports_reuse_execution", False
        ):
            service_result = self.backend.generate(
                modified_prompt,
                request_id=item.get("request_id"),
                reuse_plan=reuse_plan,
                ref_item=ref_item,
                encoded=encoded,
            )
        else:
            service_result = self.backend.generate(modified_prompt)
        pred_final = self._extract_final_answer(service_result.output_text)
        gold_final = str(item.get("gold_answer", item.get("answer", ""))).strip()
        correct = pred_final == gold_final

        matched_ratio = self._safe_matched_ratio(alignment_result)
        mismatched = self._safe_num_mismatched(alignment_result)
        selected_count = self._safe_indices_count(selection_result)
        total_tokens = max(1, len(encoded.token_ids))
        pseudo_reuse_ratio = matched_ratio
        pseudo_recompute_ratio = float(selected_count) / float(total_tokens)

        record = {
            "request_id": item.get("request_id"),
            "dataset": item.get("dataset"),
            "split": item.get("split"),
            "index": item.get("index"),
            "question": item.get("question"),
            "gold_answer": gold_final,
            "prediction": service_result.output_text,
            "prediction_final_answer": pred_final,
            "gsm8k_correct": correct,
            "ok": service_result.ok,
            "error": service_result.error,
            "latency_sec": service_result.latency_sec,
            "reference_id": getattr(ref_item, "request_id", None),
            "reference_score": getattr(ref_candidate, "score", None) if ref_candidate else None,
            "selection_name": selection_name,
            "matched_ratio": matched_ratio,
            "pseudo_reuse_ratio": pseudo_reuse_ratio,
            "pseudo_recompute_ratio": pseudo_recompute_ratio,
            "num_mismatched_tokens": mismatched,
            "num_selected_tokens": selected_count,
            "num_exact_spans": len(exact_spans),
            "num_semantic_candidates": sum(len(v) for v in semantic_candidates.values()) if semantic_candidates else 0,
            "flags": asdict(flags),
        }
        reuse_execution = service_result.raw_response.get("reuse_execution")
        if isinstance(reuse_execution, dict):
            record["executor_stats"] = reuse_execution.get("stats", {})
        return record, encoded, target_prompt_emb
