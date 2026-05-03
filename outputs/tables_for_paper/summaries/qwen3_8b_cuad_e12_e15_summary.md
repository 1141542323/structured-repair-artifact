# Qwen3-8B CUAD E12-E15 Summary

Generated offline from Task 1.3 CUAD per-example outputs.

## E12 Parser Success Rate

| model_label | model_family | workload | selective_accuracy | labelled_parseable_rate | schema_compliance_rate | avg_labelled_field_coverage | normalizer_parseable_rate | avg_normalizer_field_coverage | normalizer_correct_rate | num_examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | Qwen3 | CUAD bounded diagnostic | 0.0111 | 0.1611 | 0.1611 | 0.1611 | 0.1611 | 0.1611 | 0.0111 | 180 |

## E12 Failure Modes

| model_label | model_family | workload | failure_mode | count | pct | num_examples |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | Qwen3 | CUAD bounded diagnostic | empty_output | 8 | 0.0444 | 180 |
| Qwen3-8B | Qwen3 | CUAD bounded diagnostic | no_structured_values | 63 | 0.3500 | 180 |
| Qwen3-8B | Qwen3 | CUAD bounded diagnostic | schema_compliant | 29 | 0.1611 | 180 |
| Qwen3-8B | Qwen3 | CUAD bounded diagnostic | unlabelled_numbers_present | 80 | 0.4444 | 180 |

## E14 Schema Normalizer

| model_label | model_family | workload | method | accuracy | repaired | broken | fallback | avg_posthoc_latency_ms | num_examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | Qwen3 | CUAD bounded diagnostic | Selective+SchemaNormalizer | 0.0111 | 0 | 0 | 151 | 0.0156 | 180 |

## E13 Adaptive Routing

| model_label | model_family | workload | method | accuracy | repaired | broken | fallback_to_selfrepair | local_or_normalizer_branch | avg_posthoc_latency_ms | num_examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | Qwen3 | CUAD bounded diagnostic | AdaptiveDeltaOrSelfRepair | 0.0944 | 15 | 0 | 151 | 29 | 439.2089 | 180 |
| Qwen3-8B | Qwen3 | CUAD bounded diagnostic | AdaptiveSchemaNormalizerOrSelfRepair | 0.0500 | 7 | 0 | 151 | 29 | 391.7553 | 180 |

## E15 Latency-Controlled Schema Repair

| model_label | model_family | workload | method | accuracy | avg_posthoc_latency_ms | median_posthoc_latency_ms | p95_posthoc_latency_ms | num_examples | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | Qwen3 | CUAD bounded diagnostic | Selective+SchemaNormalizer | 0.0111 | 0.0156 | 0.0148 | 0.0249 | 180 | schema-only finite-state normalizer |
| Qwen3-8B | Qwen3 | CUAD bounded diagnostic | Selective+SelfRepairFullSecondPass | 0.0444 | 470.0001 | 473.8571 | 528.9560 | 180 | full same-service second pass |

Notes:
- `Selective+SchemaNormalizer` is deterministic regex/finite-state normalization over the CUAD numeric schema.
- `AdaptiveDeltaOrSelfRepair` routes labelled parseable outputs to the existing Delta replay and parser failures to SelfRepair.
- `AdaptiveSchemaNormalizerOrSelfRepair` routes normalizer-parseable outputs to schema-only normalization and parser failures to SelfRepair.
