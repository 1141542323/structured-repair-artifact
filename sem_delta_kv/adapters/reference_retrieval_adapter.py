# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def cosine_sim(a: Optional[np.ndarray], b: Optional[np.ndarray], eps: float = 1e-12) -> float:
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.ndim != 1 or b.ndim != 1 or a.shape[0] != b.shape[0]:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@dataclass
class HistoryItem:
    request_index: int
    request_id: str
    prompt: str
    token_ids: List[int]
    prompt_embedding: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReferenceCandidate:
    request_index: int
    request_id: str
    score: float
    lexical_overlap: float
    prefix_ratio: float
    length_ratio: float
    semantic_similarity: float


@dataclass
class ReferenceRetrievalConfig:
    history_window: int = 64
    lexical_weight: float = 0.35
    prefix_weight: float = 0.30
    length_weight: float = 0.10
    semantic_weight: float = 0.25
    min_reference_score: float = 0.10
    top_k: int = 1
    use_semantic_prompt_embedding: bool = True


class ReferenceStore:
    def __init__(self, config: Optional[ReferenceRetrievalConfig] = None):
        self.config = config or ReferenceRetrievalConfig()
        self.items: List[HistoryItem] = []

    def add(self, item: HistoryItem) -> None:
        self.items.append(item)
        if self.config.history_window > 0 and len(self.items) > self.config.history_window:
            self.items = self.items[-self.config.history_window:]

    def clear(self) -> None:
        self.items.clear()

    def __len__(self) -> int:
        return len(self.items)

    def get_by_index(self, request_index: int) -> Optional[HistoryItem]:
        """Return the most recent history item with the given request index."""
        for item in reversed(self.items):
            if item.request_index == request_index:
                return item
        return None

    def find_by_request_id(self, request_id: str) -> Optional[HistoryItem]:
        """Return the most recent history item with the given request id."""
        for item in reversed(self.items):
            if item.request_id == request_id:
                return item
        return None

    def get(self, request_id: str) -> Optional[HistoryItem]:
        """Dict-like helper used by smoke executor components."""
        return self.find_by_request_id(request_id)

    def _score_pair(
        self,
        target_token_ids: Sequence[int],
        ref_token_ids: Sequence[int],
        target_prompt_emb: Optional[np.ndarray],
        ref_prompt_emb: Optional[np.ndarray],
    ) -> Tuple[float, float, float, float, float]:
        target_set = set(target_token_ids)
        ref_set = set(ref_token_ids)
        union = len(target_set | ref_set)
        lexical_overlap = (len(target_set & ref_set) / union) if union > 0 else 0.0
        prefix = common_prefix_len(target_token_ids, ref_token_ids)
        prefix_ratio = prefix / max(1, min(len(target_token_ids), len(ref_token_ids)))
        length_ratio = min(len(target_token_ids), len(ref_token_ids)) / max(1, max(len(target_token_ids), len(ref_token_ids)))
        semantic_similarity = 0.0
        if self.config.use_semantic_prompt_embedding:
            semantic_similarity = cosine_sim(target_prompt_emb, ref_prompt_emb)
        score = (
            self.config.lexical_weight * lexical_overlap
            + self.config.prefix_weight * prefix_ratio
            + self.config.length_weight * length_ratio
            + self.config.semantic_weight * semantic_similarity
        )
        return score, lexical_overlap, prefix_ratio, length_ratio, semantic_similarity

    def find_best(
        self,
        target_token_ids: Sequence[int],
        target_prompt_emb: Optional[np.ndarray] = None,
    ) -> Optional[ReferenceCandidate]:
        if not self.items:
            return None
        best = None
        best_score = float('-inf')
        for item in self.items:
            score, lexical, prefix_ratio, length_ratio, semantic = self._score_pair(
                target_token_ids=target_token_ids,
                ref_token_ids=item.token_ids,
                target_prompt_emb=target_prompt_emb,
                ref_prompt_emb=item.prompt_embedding,
            )
            if score > best_score:
                best_score = score
                best = ReferenceCandidate(
                    request_index=item.request_index,
                    request_id=item.request_id,
                    score=float(score),
                    lexical_overlap=float(lexical),
                    prefix_ratio=float(prefix_ratio),
                    length_ratio=float(length_ratio),
                    semantic_similarity=float(semantic),
                )
        if best is None or best.score < self.config.min_reference_score:
            return None
        return best
