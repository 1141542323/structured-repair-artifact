# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

# Standard
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import hashlib
import json
import re
import urllib.error
import urllib.request

try:
    from transformers import AutoTokenizer
except Exception:  # pragma: no cover
    AutoTokenizer = None

try:
    from matcher.aligner import AlignmentConfig, MatchType, TokenAligner
    from matcher.exact_matcher import (
        ExactMatcher,
        ExactMatcherConfig,
        longest_exact_prefix_length,
    )
    from matcher.semantic_matcher import (
        HAS_NUMPY,
        SemanticMatcher,
        SemanticMatcherConfig,
    )
    from runtime.reuse_plan import ReuseExecutionPlan
    from runtime.scheduler import RuntimeScheduler, RuntimeSchedulerConfig
    from selector.hybrid_selector import HybridSelector, HybridSelectorConfig
except ImportError:  # pragma: no cover - package execution fallback
    from ..matcher.aligner import AlignmentConfig, MatchType, TokenAligner
    from ..matcher.exact_matcher import (
        ExactMatcher,
        ExactMatcherConfig,
        longest_exact_prefix_length,
    )
    from ..matcher.semantic_matcher import (
        HAS_NUMPY,
        SemanticMatcher,
        SemanticMatcherConfig,
    )
    from ..runtime.reuse_plan import ReuseExecutionPlan
    from ..runtime.scheduler import RuntimeScheduler, RuntimeSchedulerConfig
    from ..selector.hybrid_selector import HybridSelector, HybridSelectorConfig

_SPACE_TOKEN_MARKERS = {
    "Ġ": " ",
    "▁": " ",
    "Ċ": "\n",
    "<0x0A>": "\n",
}


@dataclass
class PromptTokenization:
    """Tokenized prompt plus token surface strings."""

    text: str
    token_ids: List[int]
    token_texts: List[str]


@dataclass
class SelectivePrefillPlannerConfig:
    """Configuration for request-ready selective prefill planning."""

    tokenizer_name_or_path: Optional[str] = None
    server_base_url: Optional[str] = None
    served_model_name: Optional[str] = None
    trust_remote_code: bool = True
    enable_semantic_match: bool = True
    semantic_embedding_dim: int = 64
    exact_matcher_config: ExactMatcherConfig = field(default_factory=ExactMatcherConfig)
    semantic_matcher_config: SemanticMatcherConfig = field(
        default_factory=lambda: SemanticMatcherConfig(
            use_rope=False,
            use_lsh=False,
            top_k=4,
            min_score=0.55,
            exact_token_bonus=0.10,
            locality_bias=0.002,
        )
    )
    alignment_config: AlignmentConfig = field(
        default_factory=lambda: AlignmentConfig(
            preserve_query_prefix=True,
            query_prefix_len=0,
            prefer_exact=True,
            allow_ref_reuse=False,
            min_semantic_score=0.55,
        )
    )
    selector_config: HybridSelectorConfig = field(
        default_factory=lambda: HybridSelectorConfig(
            combine_mode="weighted_sum",
            selection_mode="threshold",
            score_threshold=0.60,
            always_include_unmatched=True,
        )
    )


@dataclass
class SelectivePrefillPlan:
    """Planner output that can be sent to the current LMCache request path."""

    reference_token_count: int
    target_token_count: int
    exact_prefix_tokens: int
    covered_prefix_tokens: int
    missing_from_token: int
    fallback_reason: Optional[str]
    loaded_block_ids: List[int]
    reusable_spans: List[Tuple[int, int]]
    recompute_spans: List[Tuple[int, int]]
    planner_retrieve_ranges: List[Tuple[int, int]]
    runtime_retrieve_ranges: List[Tuple[int, int]]
    effective_runtime_retrieve_ranges: List[Tuple[int, int]]
    effective_runtime_recompute_ranges: List[Tuple[int, int]]
    multi_span_runtime_enabled: bool
    multi_span_fallback_reason: Optional[str]
    multi_span_recompute_enabled: bool
    multi_span_recompute_fallback_reason: Optional[str]
    multi_span_plan: Dict[str, Any]
    request_ready_config: Dict[str, Any]
    single_cut_fallback_plan: Dict[str, Any]
    execution_plan: ReuseExecutionPlan
    alignment_stats: Dict[str, float]
    selection_stats: Dict[str, float]
    metadata: Dict[str, Any] = field(default_factory=dict)


class _PromptTokenizer:
    """Tokenizer adapter that falls back to simple lexical tokenization."""

    def __init__(
        self,
        tokenizer_name_or_path: Optional[str],
        server_base_url: Optional[str],
        served_model_name: Optional[str],
        trust_remote_code: bool,
    ) -> None:
        self.tokenizer_name_or_path = tokenizer_name_or_path
        self.server_base_url = server_base_url
        self.served_model_name = served_model_name
        self.trust_remote_code = trust_remote_code
        self._tokenizer = None
        self._fallback_vocab: Dict[str, int] = {}

    def encode(self, prompt: str) -> PromptTokenization:
        server_tokenization = self._encode_via_server(prompt)
        if server_tokenization is not None:
            return server_tokenization

        tokenizer = self._load_tokenizer()
        if tokenizer is not None:
            token_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
            token_texts = list(tokenizer.convert_ids_to_tokens(token_ids))
            return PromptTokenization(
                text=prompt,
                token_ids=token_ids,
                token_texts=[str(token) for token in token_texts],
            )

        pieces = re.findall(r"\s+|[A-Za-z0-9_]+|[^\w\s]", prompt)
        token_ids: List[int] = []
        for piece in pieces:
            if piece not in self._fallback_vocab:
                self._fallback_vocab[piece] = len(self._fallback_vocab) + 1
            token_ids.append(self._fallback_vocab[piece])
        return PromptTokenization(text=prompt, token_ids=token_ids, token_texts=pieces)

    def _load_tokenizer(self) -> Any:
        if self._tokenizer is not None:
            return self._tokenizer
        if self.tokenizer_name_or_path is None or AutoTokenizer is None:
            return None
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_name_or_path,
            trust_remote_code=self.trust_remote_code,
        )
        return self._tokenizer

    def _encode_via_server(self, prompt: str) -> Optional[PromptTokenization]:
        if self.server_base_url is None or self.served_model_name is None:
            return None

        payload = json.dumps(
            {
                "model": self.served_model_name,
                "prompt": prompt,
                "add_special_tokens": False,
                "return_token_strs": True,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.server_base_url.rstrip("/") + "/tokenize",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
            return None

        token_ids = list(body.get("tokens") or [])
        token_texts = list(body.get("token_strs") or [])
        if len(token_texts) != len(token_ids):
            token_texts = [str(token_id) for token_id in token_ids]
        return PromptTokenization(
            text=prompt,
            token_ids=[int(token_id) for token_id in token_ids],
            token_texts=[str(token_text) for token_text in token_texts],
        )


class SelectivePrefillPlanner:
    """Build a request-ready selective prefill plan from reference and target prompts."""

    def __init__(self, config: Optional[SelectivePrefillPlannerConfig] = None) -> None:
        self.config = config or SelectivePrefillPlannerConfig()
        self.prompt_tokenizer = _PromptTokenizer(
            tokenizer_name_or_path=self.config.tokenizer_name_or_path,
            server_base_url=self.config.server_base_url,
            served_model_name=self.config.served_model_name,
            trust_remote_code=self.config.trust_remote_code,
        )
        self.exact_matcher = ExactMatcher(self.config.exact_matcher_config)
        self.semantic_matcher = SemanticMatcher(self.config.semantic_matcher_config)
        self.aligner = TokenAligner(self.config.alignment_config)
        self.selector = HybridSelector(self.config.selector_config)
        self.scheduler = RuntimeScheduler(RuntimeSchedulerConfig(num_layers=1))

    def plan(
        self,
        *,
        reference_prompt: str,
        target_prompt: str,
        request_id: Optional[str] = None,
        ref_request_id: Optional[str] = None,
    ) -> SelectivePrefillPlan:
        """Produce a request-ready config for the current LMCache server path."""

        reference = self.prompt_tokenizer.encode(reference_prompt)
        target = self.prompt_tokenizer.encode(target_prompt)
        exact_prefix_tokens = longest_exact_prefix_length(
            target.token_ids,
            reference.token_ids,
        )
        exact_spans = self.exact_matcher.match(target.token_ids, reference.token_ids)
        semantic_candidates = self._build_semantic_candidates(reference, target)
        alignment_result = self.aligner.align(
            target_tokens=target.token_ids,
            ref_tokens=reference.token_ids,
            exact_spans=exact_spans,
            semantic_candidates=semantic_candidates,
        )
        schedule_result = self.scheduler.schedule(
            alignment_result=alignment_result,
            selector=self.selector,
            request_id=request_id,
            ref_request_id=ref_request_id,
        )
        execution_plan = schedule_result.execution_plan
        if execution_plan is None:
            execution_plan = ReuseExecutionPlan.from_alignment_and_selection(
                alignment_result=alignment_result,
                request_id=request_id,
                ref_request_id=ref_request_id,
                metadata={"source": "SelectivePrefillPlanner.plan"},
            )

        covered_prefix_tokens = self._compute_request_ready_prefix(
            exact_prefix_tokens=exact_prefix_tokens,
            alignment_result=alignment_result,
            execution_plan=execution_plan,
        )
        fallback_reason = self._build_fallback_reason(
            target_len=len(target.token_ids),
            exact_prefix_tokens=exact_prefix_tokens,
            covered_prefix_tokens=covered_prefix_tokens,
            execution_plan=execution_plan,
        )
        loaded_block_ids: List[int] = []
        multi_span_plan = execution_plan.build_multi_span_plan(
            covered_prefix_tokens=covered_prefix_tokens,
            fallback_reason=fallback_reason,
            loaded_block_ids=loaded_block_ids,
        )
        request_ready_config = execution_plan.build_multi_span_request_config(
            covered_prefix_tokens=covered_prefix_tokens,
            fallback_reason=fallback_reason,
            loaded_block_ids=loaded_block_ids,
        )
        single_cut_fallback_plan = execution_plan.build_single_cut_fallback_config(
            covered_prefix_tokens=covered_prefix_tokens,
            fallback_reason=fallback_reason,
            loaded_block_ids=loaded_block_ids,
        )

        return SelectivePrefillPlan(
            reference_token_count=len(reference.token_ids),
            target_token_count=len(target.token_ids),
            exact_prefix_tokens=exact_prefix_tokens,
            covered_prefix_tokens=covered_prefix_tokens,
            missing_from_token=covered_prefix_tokens,
            fallback_reason=fallback_reason,
            loaded_block_ids=loaded_block_ids,
            reusable_spans=list(execution_plan.planner_reuse_ranges),
            recompute_spans=execution_plan.recompute_ranges(),
            planner_retrieve_ranges=list(execution_plan.planner_reuse_ranges),
            runtime_retrieve_ranges=list(execution_plan.planner_reuse_ranges),
            effective_runtime_retrieve_ranges=list(
                execution_plan.planner_reuse_ranges
            ),
            effective_runtime_recompute_ranges=execution_plan.recompute_ranges(),
            multi_span_runtime_enabled=len(execution_plan.planner_reuse_ranges) > 1,
            multi_span_fallback_reason=None,
            multi_span_recompute_enabled=bool(execution_plan.recompute_ranges()),
            multi_span_recompute_fallback_reason=None,
            multi_span_plan=multi_span_plan,
            request_ready_config=request_ready_config,
            single_cut_fallback_plan=single_cut_fallback_plan,
            execution_plan=execution_plan,
            alignment_stats=dict(alignment_result.stats),
            selection_stats=dict(schedule_result.layers[-1].selection_result.stats),
            metadata={
                "semantic_candidate_count": float(
                    sum(len(items) for items in semantic_candidates.values())
                ),
                "semantic_segment_count": float(len(execution_plan.semantic_segments)),
                "exact_segment_count": float(len(execution_plan.exact_segments)),
            },
        )

    def _build_semantic_candidates(
        self,
        reference: PromptTokenization,
        target: PromptTokenization,
    ) -> Dict[int, List[Tuple[int, float]]]:
        if (
            not self.config.enable_semantic_match
            or not HAS_NUMPY
            or not reference.token_ids
            or not target.token_ids
        ):
            return {}

        target_embeddings = _build_surface_embeddings(
            target.token_texts,
            dim=self.config.semantic_embedding_dim,
        )
        reference_embeddings = _build_surface_embeddings(
            reference.token_texts,
            dim=self.config.semantic_embedding_dim,
        )
        return self.semantic_matcher.match(
            target_tokens=target.token_ids,
            ref_tokens=reference.token_ids,
            target_embeddings=target_embeddings,
            ref_embeddings=reference_embeddings,
        )

    @staticmethod
    def _compute_request_ready_prefix(
        *,
        exact_prefix_tokens: int,
        alignment_result: Any,
        execution_plan: ReuseExecutionPlan,
    ) -> int:
        recompute = set(execution_plan.recompute_indices)
        covered_prefix_tokens = 0
        limit = min(exact_prefix_tokens, int(alignment_result.target_len))
        while covered_prefix_tokens < limit:
            target_idx = covered_prefix_tokens
            if target_idx in recompute:
                break
            if int(alignment_result.match_map[target_idx]) != target_idx:
                break
            if alignment_result.match_types[target_idx] not in (
                MatchType.EXACT,
                MatchType.QUERY_PRESERVE,
            ):
                break
            covered_prefix_tokens += 1
        return covered_prefix_tokens

    @staticmethod
    def _build_fallback_reason(
        *,
        target_len: int,
        exact_prefix_tokens: int,
        covered_prefix_tokens: int,
        execution_plan: ReuseExecutionPlan,
    ) -> Optional[str]:
        if target_len <= 0:
            return "empty_target_prompt"
        if covered_prefix_tokens > 0:
            return None
        if exact_prefix_tokens <= 0 and execution_plan.semantic_segments:
            return "semantic_matches_not_prefix_safe"
        if execution_plan.planner_reuse_ranges:
            return "planner_found_only_non_prefix_reuse"
        return "no_reusable_prefix"


def _normalize_token_text(token_text: str) -> str:
    text = token_text
    for marker, replacement in _SPACE_TOKEN_MARKERS.items():
        text = text.replace(marker, replacement)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text or "<ws>"


def _surface_ngrams(token_text: str) -> List[str]:
    normalized = _normalize_token_text(token_text)
    wrapped = f"^{normalized}$"
    grams = [normalized]
    for ngram_len in (1, 2, 3):
        if len(wrapped) < ngram_len:
            continue
        for idx in range(len(wrapped) - ngram_len + 1):
            grams.append(wrapped[idx : idx + ngram_len])
    return grams


def _stable_hash(text: str) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _build_surface_embeddings(
    token_texts: Sequence[str],
    *,
    dim: int,
) -> List[List[float]]:
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")

    embeddings: List[List[float]] = []
    for token_text in token_texts:
        vector = [0.0] * dim
        for gram in _surface_ngrams(token_text):
            hashed = _stable_hash(gram)
            index = hashed % dim
            sign = 1.0 if (hashed >> 8) % 2 == 0 else -1.0
            vector[index] += sign
        norm = sum(value * value for value in vector) ** 0.5
        if norm > 0:
            vector = [value / norm for value in vector]
        embeddings.append(vector)
    return embeddings
