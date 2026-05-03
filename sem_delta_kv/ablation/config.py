from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class PlannerFlags:
    use_reference_retrieval: bool = True
    use_exact_match: bool = True
    use_semantic_match: bool = True
    use_cacheblend_selector: bool = True
    use_kvshare_selector: bool = False
    use_hybrid_selector: bool = False
    use_delta_prompt: bool = False
    use_decode_recompute: bool = False


@dataclass
class ExecutionConfig:
    # service_baseline: only call service, planner stats still recorded
    # service_augmented: service call + optional delta-prompt augmentation
    executor_mode: str = "service_baseline"
    service_base_url: str = "http://127.0.0.1:8001"
    service_endpoint: str = "/v1/completions"
    model_name: str = "/path/to/model/Qwen3-32B"
    temperature: float = 0.0
    max_tokens: int = 256
    timeout: int = 600


@dataclass
class DataConfig:
    input_path: str = "data/benchmark/gsm8k_online_requests.jsonl"
    output_path: str = "outputs/sem_delta_ablation_records.jsonl"
    summary_path: str = "outputs/sem_delta_ablation_summary.json"
    limit: Optional[int] = None
    resume: bool = True
    history_window: int = 64
    min_reference_score: float = 0.10


@dataclass
class ModelConfig:
    model_name_or_path: str = "/path/to/model/Qwen3-32B"
    tokenizer_name_or_path: Optional[str] = None
    trust_remote_code: bool = True
    dtype: str = "auto"
    device: str = "auto"
    padding_side: str = "left"
    embedding_source: str = "input_embeddings"
    hidden_state_layer: int = -1


@dataclass
class ExperimentPreset:
    name: str
    description: str
    flags: PlannerFlags = field(default_factory=PlannerFlags)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "flags": asdict(self.flags),
        }


@dataclass
class AblationConfig:
    experiment_name: str = "sem_delta_ablation"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    presets: List[ExperimentPreset] = field(default_factory=list)

    def ensure_default_presets(self) -> None:
        if self.presets:
            return
        self.presets = [
            ExperimentPreset(
                name="baseline",
                description="No semantic planner. Direct service generation only.",
                flags=PlannerFlags(
                    use_reference_retrieval=False,
                    use_exact_match=False,
                    use_semantic_match=False,
                    use_cacheblend_selector=False,
                    use_kvshare_selector=False,
                    use_hybrid_selector=False,
                    use_delta_prompt=False,
                    use_decode_recompute=False,
                ),
            ),
            ExperimentPreset(
                name="semshare_only",
                description="Reference retrieval + exact/semantic alignment only.",
                flags=PlannerFlags(
                    use_reference_retrieval=True,
                    use_exact_match=True,
                    use_semantic_match=True,
                    use_cacheblend_selector=False,
                    use_kvshare_selector=False,
                    use_hybrid_selector=False,
                    use_delta_prompt=False,
                    use_decode_recompute=False,
                ),
            ),
            ExperimentPreset(
                name="cacheblend_only",
                description="Exact match + CacheBlend-style selector.",
                flags=PlannerFlags(
                    use_reference_retrieval=True,
                    use_exact_match=True,
                    use_semantic_match=False,
                    use_cacheblend_selector=True,
                    use_kvshare_selector=False,
                    use_hybrid_selector=False,
                    use_delta_prompt=False,
                    use_decode_recompute=False,
                ),
            ),
            ExperimentPreset(
                name="kvshare_only",
                description="Exact match + KVShare DHD-style selector.",
                flags=PlannerFlags(
                    use_reference_retrieval=True,
                    use_exact_match=True,
                    use_semantic_match=False,
                    use_cacheblend_selector=False,
                    use_kvshare_selector=True,
                    use_hybrid_selector=False,
                    use_delta_prompt=False,
                    use_decode_recompute=False,
                ),
            ),
            ExperimentPreset(
                name="sem_cacheblend",
                description="SemShare-style alignment + CacheBlend selector.",
                flags=PlannerFlags(
                    use_reference_retrieval=True,
                    use_exact_match=True,
                    use_semantic_match=True,
                    use_cacheblend_selector=True,
                    use_kvshare_selector=False,
                    use_hybrid_selector=False,
                    use_delta_prompt=False,
                    use_decode_recompute=False,
                ),
            ),
            ExperimentPreset(
                name="sem_kvshare",
                description="SemShare-style alignment + KVShare selector.",
                flags=PlannerFlags(
                    use_reference_retrieval=True,
                    use_exact_match=True,
                    use_semantic_match=True,
                    use_cacheblend_selector=False,
                    use_kvshare_selector=True,
                    use_hybrid_selector=False,
                    use_delta_prompt=False,
                    use_decode_recompute=False,
                ),
            ),
            ExperimentPreset(
                name="full_hybrid",
                description="SemShare + CacheBlend + KVShare hybrid selector + optional delta prompt hook.",
                flags=PlannerFlags(
                    use_reference_retrieval=True,
                    use_exact_match=True,
                    use_semantic_match=True,
                    use_cacheblend_selector=False,
                    use_kvshare_selector=False,
                    use_hybrid_selector=True,
                    use_delta_prompt=True,
                    use_decode_recompute=False,
                ),
            ),
        ]
