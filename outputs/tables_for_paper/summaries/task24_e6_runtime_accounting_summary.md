# E6 Runtime Reuse Accounting

Built from locked service `records.jsonl` files; no model calls were made.

Definitions:
- `reused_tokens` is `covered_prefix_tokens` from the selective planner record.
- `recomputed_tokens_inferred = target_tokens - covered_prefix_tokens`; the raw logs do not expose a separate recomputed-token total.
- `reusable_spans_count` and `recompute_spans_count` are planner span/window counts.
- `prefill_to_first_token_ms` is `post_headers_to_first_token_ms`; `decode_after_first_token_ms = total_ms - ttft_ms`.

## Runtime Accounting Summary

| model_label | workload | num_pairs | avg_target_tokens | avg_reused_tokens | avg_recomputed_tokens_inferred | avg_reuse_ratio | avg_reusable_spans | avg_recompute_spans | avg_baseline_ttft_ms | avg_selective_ttft_ms | ttft_speedup_baseline_over_selective | avg_selective_planner_ms | avg_baseline_total_ms | avg_selective_total_ms | total_speedup_baseline_over_selective |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Meta-Llama-3.1-8B-Instruct | strong_trap_full200 | 180 | 1391.6000 | 184.8000 | 1206.8000 | 0.1329 | 44.3389 | 43.9389 | 117.9908 | 66.7237 | 1.7683 | 2654.8843 | 864.9101 | 708.0069 | 1.2216 |
| Meta-Llama-3.1-8B-Instruct | benign_full200 | 180 | 1298.2000 | 184.8000 | 1113.4000 | 0.1424 | 5.2222 | 4.2222 | 132.3171 | 81.5837 | 1.6219 | 2476.2442 | 476.8567 | 239.6878 | 1.9895 |
| Meta-Llama-3.1-8B-Instruct | CUAD public segment retrieval | 180 | 2720.0722 | 115.5167 | 2604.5556 | 0.0425 | 2.6667 | 1.6667 | 252.9047 | 49.2982 | 5.1301 | 19412.5295 | 495.4100 | 286.6508 | 1.7283 |
| Qwen3-14B | strong_trap_full200 | 180 | 1422.4444 | 188.8000 | 1233.6444 | 0.1328 | 45.7333 | 45.3444 | 262.5544 | 84.0333 | 3.1244 | 4407.4200 | 871.1387 | 753.1306 | 1.1567 |
| Qwen3-14B | benign_full200 | 180 | 1320.2000 | 188.8000 | 1131.4000 | 0.1430 | 5.2222 | 4.2222 | 290.8026 | 91.5288 | 3.1772 | 5000.7711 | 837.0537 | 652.1597 | 1.2835 |
| Qwen3-14B | CUAD public segment retrieval | 180 | 2791.0222 | 124.2167 | 2666.8056 | 0.0446 | 2.6667 | 1.6667 | 519.3643 | 60.7032 | 8.5558 | 19758.1727 | 897.5172 | 500.0386 | 1.7949 |
| Qwen3-32B | strong_trap_full200 | 180 | 1422.4444 | 188.8000 | 1233.6444 | 0.1328 | 45.7333 | 45.3444 | 427.4751 | 142.4298 | 3.0013 | 2668.3286 | 1684.2771 | 1209.6374 | 1.3924 |
| Qwen3-32B | benign_full200 | 180 | 1320.2000 | 188.8000 | 1131.4000 | 0.1430 | 5.2222 | 4.2222 | 499.7319 | 159.3281 | 3.1365 | 2612.5407 | 1572.3457 | 1229.9262 | 1.2784 |
| Qwen3-32B | CUAD public segment retrieval | 180 | 2791.0222 | 124.2167 | 2666.8056 | 0.0446 | 2.6667 | 1.6667 | 921.6940 | 87.4714 | 10.5371 | 10481.0912 | 1659.9452 | 915.9287 | 1.8123 |
| Qwen3-8B | strong_trap_full200 | 180 | 1422.4444 | 188.8000 | 1233.6444 | 0.1328 | 45.7333 | 45.3444 | 119.7022 | 66.5600 | 1.7984 | 2753.2849 | 411.3171 | 147.5043 | 2.7885 |
| Qwen3-8B | benign_full200 | 180 | 1320.2000 | 188.8000 | 1131.4000 | 0.1430 | 5.2222 | 4.2222 | 133.8464 | 53.6709 | 2.4938 | 2718.5731 | 405.1261 | 408.1563 | 0.9926 |
| Qwen3-8B | CUAD public segment retrieval | 180 | 2791.0222 | 124.2167 | 2666.8056 | 0.0446 | 2.6667 | 1.6667 | 260.5211 | 48.4596 | 5.3760 | 19393.3337 | 459.5055 | 287.3352 | 1.5992 |

Files:
- `runtime_accounting_summary.csv` contains the full aggregate table.
- `runtime_accounting_per_example.jsonl` contains paired baseline/selective runtime rows.
- `runtime_ttft_vs_reuse_scatter.csv` and `.png` contain the TTFT speedup vs reuse-ratio scatter data/figure.
