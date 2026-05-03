# E1-E6 Artifact Summary

Generated offline from locked step1/step3/step6 outputs.

## E1/E2 Main Comparison

| workload | method | accuracy | repaired | broken | fallback | num_examples |
| --- | --- | --- | --- | --- | --- | --- |
| strong_trap_full200 | Selective | 0.3444 | 0 | 0 | 0 | 180 |
| strong_trap_full200 | Rule | 0.5556 | 38 | 0 | 0 | 180 |
| strong_trap_full200 | BM25 | 0.3333 | 30 | 32 | 0 | 180 |
| strong_trap_full200 | Simple | 0.9944 | 117 | 0 | 0 | 180 |
| strong_trap_full200 | Delta | 0.9944 | 117 | 0 | 0 | 180 |
| strong_trap_full200 | SelfRepair | 0.7222 | 84 | 16 | 0 | 180 |
| benign_full200 | Selective | 0.9889 | 0 | 0 | 0 | 180 |
| benign_full200 | Rule | 1.0000 | 2 | 0 | 0 | 180 |
| benign_full200 | BM25 | 0.5556 | 2 | 80 | 0 | 180 |
| benign_full200 | Simple | 0.9889 | 0 | 0 | 0 | 180 |
| benign_full200 | Delta | 0.9889 | 0 | 0 | 0 | 180 |
| benign_full200 | SelfRepair | 0.9444 | 2 | 10 | 0 | 180 |
| cuad_public_segment_retrieval | Selective | 0.0111 | 0 | 0 | 0 | 180 |
| cuad_public_segment_retrieval | Rule | 1.0000 | 178 | 0 | 0 | 180 |
| cuad_public_segment_retrieval | BM25 | 0.0000 | 0 | 2 | 0 | 180 |
| cuad_public_segment_retrieval | Simple | 0.8833 | 157 | 0 | 5 | 180 |
| cuad_public_segment_retrieval | Delta | 0.8722 | 155 | 0 | 0 | 180 |
| cuad_public_segment_retrieval | SelfRepair | 0.3444 | 60 | 0 | 0 | 180 |

## E3/E4 CUAD Candidate Pool Diagnostics

| task | candidate_pool | candidate_construction | field_candidate_recall | record_candidate_recall | avg_candidate_size_per_field | oracle_upper_bound_accuracy | bm25_top1_accuracy | num_examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CUAD public segment retrieval | no_oracle_lexical | prompt-only lexical segment BM25 top-k | 0.6028 | 0.1056 | 6.0000 | 0.1056 | 0.0000 | 180 |
| CUAD public segment retrieval | oracle | gold+neighbors metadata | 1.0000 | 1.0000 | 5.0264 | 1.0000 | 0.0000 | 180 |

## E5 Selective-Induced Repair

| workload | repair_method | selective_induced_errors | fixed | repair_rate |
| --- | --- | --- | --- | --- |
| benign_full200 | Simple | 2 | 0 | 0.0000 |
| benign_full200 | Delta | 2 | 0 | 0.0000 |
| benign_full200 | SelfRepair | 2 | 2 | 1.0000 |
| cuad_public_segment_retrieval | Simple | 47 | 45 | 0.9574 |
| cuad_public_segment_retrieval | Delta | 47 | 47 | 1.0000 |
| cuad_public_segment_retrieval | SelfRepair | 47 | 36 | 0.7660 |
| strong_trap_full200 | Simple | 76 | 75 | 0.9868 |
| strong_trap_full200 | Delta | 76 | 75 | 0.9868 |
| strong_trap_full200 | SelfRepair | 76 | 74 | 0.9737 |

## E6 Runtime Accounting

| workload | num_selective_requests | avg_target_tokens | avg_reused_tokens | avg_recomputed_tokens | avg_reuse_ratio | avg_windows_count | avg_window_length_tokens | avg_ttft_ms | median_ttft_ms | avg_prefill_ms | avg_decode_tail_ms | avg_total_latency_ms | token_accounting_note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| benign_full200 | 180 | 1320.2000 | 188.8000 | 1131.4000 | 0.1430 | 4.2222 | 270.2789 | 159.3281 | 159.0576 | 143.2943 | 1070.5981 | 1229.9262 | recomputed_tokens estimated as target_tokens-covered_prefix_tokens when server log token counts are absent |
| cuad_public_segment_retrieval | 180 | 2791.0222 | 124.2167 | 2666.8056 | 0.0446 | 1.6667 | 1876.4537 | 87.4714 | 87.3495 | 63.1754 | 828.4573 | 915.9287 | recomputed_tokens estimated as target_tokens-covered_prefix_tokens when server log token counts are absent |
| strong_trap_full200 | 180 | 1422.4444 | 188.8000 | 1233.6444 | 0.1328 | 45.3444 | 27.8293 | 142.4298 | 122.0954 | 125.3089 | 1067.2077 | 1209.6374 | recomputed_tokens estimated as target_tokens-covered_prefix_tokens when server log token counts are absent |

Notes:
- CUAD `oracle` pool is the existing gold+neighbor candidate metadata used by the locked repair replay.
- CUAD `no_oracle_lexical` pool is rebuilt only from prompt segments using BM25 top-k retrieval, without gold segment IDs.
- E6 recomputed tokens are exact when server log token counts exist; otherwise they are an estimate: target_tokens - covered_prefix_tokens.
