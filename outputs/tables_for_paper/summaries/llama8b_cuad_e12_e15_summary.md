# Llama CUAD E12-E15 Summary

Generated offline from Task 1.2 CUAD per-example outputs.

## E12 Parser Success Rate

| model_label | model_family | workload | selective_accuracy | labelled_parseable_rate | schema_compliance_rate | avg_labelled_field_coverage | normalizer_parseable_rate | avg_normalizer_field_coverage | normalizer_correct_rate | num_examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD bounded diagnostic | 0.0000 | 0.5944 | 0.5389 | 0.6417 | 0.5944 | 0.5944 | 0.0000 | 180 |

## E12 Failure Modes

| model_label | model_family | workload | failure_mode | count | pct | num_examples |
| --- | --- | --- | --- | --- | --- | --- |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD bounded diagnostic | labelled_decimal_value | 10 | 0.0556 | 180 |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD bounded diagnostic | no_structured_values | 12 | 0.0667 | 180 |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD bounded diagnostic | partial_labelled_fields | 13 | 0.0722 | 180 |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD bounded diagnostic | schema_compliant | 97 | 0.5389 | 180 |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD bounded diagnostic | unlabelled_numbers_present | 48 | 0.2667 | 180 |

## E14 Schema Normalizer

| model_label | model_family | workload | method | accuracy | repaired | broken | fallback | avg_posthoc_latency_ms | num_examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD bounded diagnostic | Selective+SchemaNormalizer | 0.0000 | 0 | 0 | 73 | 0.0165 | 180 |

## E13 Adaptive Routing

| model_label | model_family | workload | method | accuracy | repaired | broken | fallback_to_selfrepair | local_or_normalizer_branch | avg_posthoc_latency_ms | num_examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD bounded diagnostic | AdaptiveDeltaOrSelfRepair | 0.1056 | 19 | 0 | 73 | 107 | 381.4692 | 180 |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD bounded diagnostic | AdaptiveSchemaNormalizerOrSelfRepair | 0.0000 | 0 | 0 | 73 | 107 | 211.9122 | 180 |

## E15 Latency-Controlled Schema Repair

| model_label | model_family | workload | method | accuracy | avg_posthoc_latency_ms | median_posthoc_latency_ms | p95_posthoc_latency_ms | num_examples | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD bounded diagnostic | Selective+SchemaNormalizer | 0.0000 | 0.0165 | 0.0165 | 0.0213 | 180 | schema-only finite-state normalizer |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD bounded diagnostic | Selective+SelfRepairFullSecondPass | 0.0000 | 493.2307 | 465.8483 | 665.8675 | 180 | full same-service second pass |

Notes:
- `Selective+SchemaNormalizer` is deterministic regex/finite-state normalization over the CUAD numeric schema.
- `AdaptiveDeltaOrSelfRepair` routes labelled parseable outputs to the existing Delta replay and parser failures to SelfRepair.
- `AdaptiveSchemaNormalizerOrSelfRepair` routes normalizer-parseable outputs to schema-only normalization and parser failures to SelfRepair.
