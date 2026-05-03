# Step7 Core Table: Qwen3-14B

- model_family: Qwen3
- model_name: Qwen3-14B
- tokenizer: /path/to/model/Qwen3-14B
- base_url: http://127.0.0.1:8004

## strong_trap_full200

| Method | Acc. | Repaired | Broken | TTFT |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.5944 | 0 | 0 | 262.6 |
| Selective | 0.3000 | 0 | 0 | 84.0 |
| Selective+Simple | 0.9500 | 117 | 0 | 84.0 |
| Selective+Delta | 1.0000 | 126 | 0 | 84.0 |
| Selective+SelfRepair | 0.5778 | 81 | 31 | 84.0 |

- Sanity: records_total_rows=380, num_compared_pairs=180.

## benign_full200

| Method | Acc. | Repaired | Broken | TTFT |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 1.0000 | 0 | 0 | 290.8 |
| Selective | 0.8667 | 0 | 0 | 91.5 |
| Selective+Simple | 0.8667 | 0 | 0 | 91.5 |
| Selective+Delta | 0.8667 | 0 | 0 | 91.5 |
| Selective+SelfRepair | 0.1333 | 24 | 156 | 91.5 |

- Sanity: records_total_rows=380, num_compared_pairs=180.

