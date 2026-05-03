# CUAD Summary

## Run sanity
- records_total_rows: 380
- num_reference_rows: 20
- num_baseline_rows: 180
- num_selective_rows: 180
- num_compared_pairs: 180

## Main table

| method | accuracy | repaired | broken | fallback | ttft_ms | total_latency_ms | posthoc_latency_ms | num_examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.1500 | 0 | 0 | 0 | 519.4 | 897.5 | 0.0000 | 180 |
| Baseline+Delta | 0.4500 | 54 | 0 | 0 | 519.4 | 1199.1 | 301.6 | 180 |
| Selective | 0.0111 | 0 | 0 | 0 | 60.7032 | 500.0 | 0.0000 | 180 |
| Selective+Simple | 0.8667 | 154 | 0 | 2 | 60.7032 | 612.4 | 112.3 | 180 |
| Selective+Delta | 0.9111 | 162 | 0 | 0 | 60.7032 | 779.8 | 279.7 | 180 |
| Selective+SelfRepair | 0.1222 | 22 | 2 | 0 | 60.7032 | 1498.5 | 998.5 | 180 |

## Answers
- Selective regression exists: 0.1500 -> 0.0111.
- Selective+Simple recovery: 0.8667.
- Selective+Delta recovery: 0.9111.
- Selective+SelfRepair accuracy/latency: 0.1222, total latency 1498.5 ms.

## Interpretation
- This benchmark provides a public legal-contract structured retrieval task with strong prompt overlap within cluster.
- The key question is not whether CUAD matches the synthetic trap benchmark exactly, but whether public structured packets also show correctness regressions under Selective and whether lightweight learned repair can recover some of that drop.
