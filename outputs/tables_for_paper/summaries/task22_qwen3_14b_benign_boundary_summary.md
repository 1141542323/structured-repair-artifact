# Task 2.2 Qwen3-14B Benign Boundary Summary

Generated offline from locked Qwen3-14B `benign_full200` per-example outputs.

## Source Methods

| model_label | model_family | workload | method | accuracy | repaired | broken | fallback | avg_posthoc_latency_ms | num_examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | Qwen3 | benign_full200 | Baseline | 1.0000 | 0 | 0 | 0 | 0.0000 | 180 |
| Qwen3-14B | Qwen3 | benign_full200 | Selective | 0.8667 | 0 | 0 | 0 | 0.0000 | 180 |
| Qwen3-14B | Qwen3 | benign_full200 | Selective+Simple | 0.8667 | 0 | 0 | 0 | 109.1936 | 180 |
| Qwen3-14B | Qwen3 | benign_full200 | Selective+Delta | 0.8667 | 0 | 0 | 0 | 300.8435 | 180 |
| Qwen3-14B | Qwen3 | benign_full200 | Selective+SelfRepair | 0.1333 | 24 | 156 | 0 | 1478.1761 | 180 |

## Parser Success

| model_label | model_family | workload | selective_accuracy | labelled_parseable_rate | schema_compliance_rate | avg_labelled_field_coverage | normalizer_parseable_rate | avg_normalizer_field_coverage | normalizer_correct_rate | num_examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | Qwen3 | benign_full200 | 0.8667 | 0.8722 | 0.8722 | 0.8722 | 0.8722 | 0.8722 | 0.8667 | 180 |

## Failure Modes

| model_label | model_family | workload | failure_mode | count | pct | num_examples |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | Qwen3 | benign_full200 | no_structured_values | 23 | 0.1278 | 180 |
| Qwen3-14B | Qwen3 | benign_full200 | schema_compliant | 157 | 0.8722 | 180 |

## Schema Normalizer

| model_label | model_family | workload | method | accuracy | repaired | broken | fallback | avg_posthoc_latency_ms | num_examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | Qwen3 | benign_full200 | Selective+SchemaNormalizer | 0.8667 | 0 | 0 | 23 | 0.0171 | 180 |

## Adaptive Router

| model_label | model_family | workload | method | accuracy | repaired | broken | fallback_to_selfrepair | local_or_normalizer_branch | avg_posthoc_latency_ms | num_examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | Qwen3 | benign_full200 | AdaptiveDeltaOrSelfRepair | 0.9944 | 23 | 0 | 23 | 157 | 332.6239 | 180 |
| Qwen3-14B | Qwen3 | benign_full200 | AdaptiveSchemaNormalizerOrSelfRepair | 0.9944 | 23 | 0 | 23 | 157 | 111.5450 | 180 |

## Latency-Controlled Schema Repair

| model_label | model_family | workload | method | accuracy | avg_posthoc_latency_ms | median_posthoc_latency_ms | p95_posthoc_latency_ms | num_examples | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | Qwen3 | benign_full200 | Selective+SchemaNormalizer | 0.8667 | 0.0171 | 0.0143 | 0.0345 | 180 | schema-only finite-state normalizer |
| Qwen3-14B | Qwen3 | benign_full200 | Selective+SelfRepairFullSecondPass | 0.1333 | 1478.1761 | 1511.3382 | 1902.3303 | 180 | full same-service second pass |

Notes:
- Selective benign failures are mostly unparseable field-source descriptions rather than wrong structured values.
- Full SelfRepair repairs those unparseable rows but breaks many already-correct rows.
- Parser-gated adaptive routing applies SelfRepair only to parser failures and keeps local/normalized outputs for parseable rows.
