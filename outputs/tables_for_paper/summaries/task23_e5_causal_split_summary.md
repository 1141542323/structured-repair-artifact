# E5 Selective-Induced Regression Causal Split

This artifact stratifies each example by raw Baseline/Selective correctness, then evaluates repair methods inside each stratum.

## Dataset Quadrants

| model_label | model_family | workload | num_examples | baseline_accuracy | selective_accuracy | baseline_correct_selective_wrong | baseline_wrong_selective_wrong | baseline_wrong_selective_correct | both_correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Meta-Llama-3.1-8B-Instruct | Llama | strong_trap_full200 | 180 | 0.5667 | 0.2333 | 60 | 78 | 0 | 42 |
| Meta-Llama-3.1-8B-Instruct | Llama | benign_full200 | 180 | 1.0000 | 0.1111 | 160 | 0 | 0 | 20 |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD public segment retrieval | 180 | 0.0056 | 0.0000 | 1 | 179 | 0 | 0 |
| Qwen3-14B | Qwen3 | strong_trap_full200 | 180 | 0.5944 | 0.3000 | 63 | 63 | 10 | 44 |
| Qwen3-14B | Qwen3 | benign_full200 | 180 | 1.0000 | 0.8667 | 24 | 0 | 0 | 156 |
| Qwen3-14B | Qwen3 | CUAD public segment retrieval | 180 | 0.1500 | 0.0111 | 25 | 153 | 0 | 2 |
| Qwen3-32B | Qwen3 | strong_trap_full200 | 180 | 0.7667 | 0.3444 | 76 | 42 | 0 | 62 |
| Qwen3-32B | Qwen3 | benign_full200 | 180 | 1.0000 | 0.9889 | 2 | 0 | 0 | 178 |
| Qwen3-32B | Qwen3 | CUAD public segment retrieval | 180 | 0.2722 | 0.0111 | 47 | 131 | 0 | 2 |
| Qwen3-8B | Qwen3 | strong_trap_full200 | 180 | 0.0444 | 0.0444 | 0 | 172 | 0 | 8 |
| Qwen3-8B | Qwen3 | benign_full200 | 180 | 1.0000 | 0.0222 | 176 | 0 | 0 | 4 |
| Qwen3-8B | Qwen3 | CUAD public segment retrieval | 180 | 0.1889 | 0.0111 | 33 | 145 | 1 | 1 |

## Repair Summary

| model_label | model_family | workload | method | num_examples | baseline_accuracy | selective_accuracy | repair_accuracy | baseline_correct_selective_wrong_n | baseline_correct_selective_wrong_repaired | baseline_correct_selective_wrong_repair_rate | baseline_wrong_selective_wrong_n | baseline_wrong_selective_wrong_repaired | baseline_wrong_selective_wrong_repair_rate | baseline_wrong_selective_correct_n | baseline_wrong_selective_correct_preserved | baseline_wrong_selective_correct_preserve_rate | both_correct_n | both_correct_preserved | both_correct_preserve_rate | selective_wrong_n | selective_wrong_repaired | selective_wrong_repair_rate | selective_correct_n | selective_correct_broken | selective_correct_break_rate | net_gain_vs_selective | avg_posthoc_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Meta-Llama-3.1-8B-Instruct | Llama | strong_trap_full200 | Selective+Simple | 180 | 0.5667 | 0.2333 | 0.7111 | 60 | 43 | 0.7167 | 78 | 43 | 0.5513 | 0 | 0 | 0.0000 | 42 | 42 | 1.0000 | 138 | 86 | 0.6232 | 42 | 0 | 0.0000 | 86 | 10.4714 |
| Meta-Llama-3.1-8B-Instruct | Llama | strong_trap_full200 | Selective+Delta | 180 | 0.5667 | 0.2333 | 1.0000 | 60 | 60 | 1.0000 | 78 | 78 | 1.0000 | 0 | 0 | 0.0000 | 42 | 42 | 1.0000 | 138 | 138 | 1.0000 | 42 | 0 | 0.0000 | 138 | 63.2519 |
| Meta-Llama-3.1-8B-Instruct | Llama | strong_trap_full200 | Selective+SelfRepair | 180 | 0.5667 | 0.2333 | 0.4889 | 60 | 37 | 0.6167 | 78 | 11 | 0.1410 | 0 | 0 | 0.0000 | 42 | 40 | 0.9524 | 138 | 48 | 0.3478 | 42 | 2 | 0.0476 | 46 | 584.7844 |
| Meta-Llama-3.1-8B-Instruct | Llama | benign_full200 | Selective+Simple | 180 | 1.0000 | 0.1111 | 0.1111 | 160 | 0 | 0.0000 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 20 | 20 | 1.0000 | 160 | 0 | 0.0000 | 20 | 0 | 0.0000 | 0 | 11.2459 |
| Meta-Llama-3.1-8B-Instruct | Llama | benign_full200 | Selective+Delta | 180 | 1.0000 | 0.1111 | 0.1111 | 160 | 0 | 0.0000 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 20 | 20 | 1.0000 | 160 | 0 | 0.0000 | 20 | 0 | 0.0000 | 0 | 81.4123 |
| Meta-Llama-3.1-8B-Instruct | Llama | benign_full200 | Selective+SelfRepair | 180 | 1.0000 | 0.1111 | 1.0000 | 160 | 160 | 1.0000 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 20 | 20 | 1.0000 | 160 | 160 | 1.0000 | 20 | 0 | 0.0000 | 160 | 806.1479 |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD public segment retrieval | Selective+Simple | 180 | 0.0056 | 0.0000 | 0.6722 | 1 | 1 | 1.0000 | 179 | 120 | 0.6704 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 180 | 121 | 0.6722 | 0 | 0 | 0.0000 | 121 | 107.6657 |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD public segment retrieval | Selective+Delta | 180 | 0.0056 | 0.0000 | 0.4722 | 1 | 0 | 0.0000 | 179 | 85 | 0.4749 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 180 | 85 | 0.4722 | 0 | 0 | 0.0000 | 85 | 282.8478 |
| Meta-Llama-3.1-8B-Instruct | Llama | CUAD public segment retrieval | Selective+SelfRepair | 180 | 0.0056 | 0.0000 | 0.0000 | 1 | 0 | 0.0000 | 179 | 0 | 0.0000 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 180 | 0 | 0.0000 | 0 | 0 | 0.0000 | 0 | 493.2307 |
| Qwen3-14B | Qwen3 | strong_trap_full200 | Selective+Simple | 180 | 0.5944 | 0.3000 | 0.9500 | 63 | 57 | 0.9048 | 63 | 60 | 0.9524 | 10 | 10 | 1.0000 | 44 | 44 | 1.0000 | 126 | 117 | 0.9286 | 54 | 0 | 0.0000 | 117 | 113.0327 |
| Qwen3-14B | Qwen3 | strong_trap_full200 | Selective+Delta | 180 | 0.5944 | 0.3000 | 1.0000 | 63 | 63 | 1.0000 | 63 | 63 | 1.0000 | 10 | 10 | 1.0000 | 44 | 44 | 1.0000 | 126 | 126 | 1.0000 | 54 | 0 | 0.0000 | 126 | 335.6302 |
| Qwen3-14B | Qwen3 | strong_trap_full200 | Selective+SelfRepair | 180 | 0.5944 | 0.3000 | 0.5778 | 63 | 42 | 0.6667 | 63 | 39 | 0.6190 | 10 | 8 | 0.8000 | 44 | 15 | 0.3409 | 126 | 81 | 0.6429 | 54 | 31 | 0.5741 | 50 | 912.0815 |
| Qwen3-14B | Qwen3 | benign_full200 | Selective+Simple | 180 | 1.0000 | 0.8667 | 0.8667 | 24 | 0 | 0.0000 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 156 | 156 | 1.0000 | 24 | 0 | 0.0000 | 156 | 0 | 0.0000 | 0 | 109.1936 |
| Qwen3-14B | Qwen3 | benign_full200 | Selective+Delta | 180 | 1.0000 | 0.8667 | 0.8667 | 24 | 0 | 0.0000 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 156 | 156 | 1.0000 | 24 | 0 | 0.0000 | 156 | 0 | 0.0000 | 0 | 300.8435 |
| Qwen3-14B | Qwen3 | benign_full200 | Selective+SelfRepair | 180 | 1.0000 | 0.8667 | 0.1333 | 24 | 24 | 1.0000 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 156 | 0 | 0.0000 | 24 | 24 | 1.0000 | 156 | 156 | 1.0000 | -132 | 1478.1761 |
| Qwen3-14B | Qwen3 | benign_full200 | AdaptiveDeltaOrSelfRepair | 180 | 1.0000 | 0.8667 | 0.9944 | 24 | 23 | 0.9583 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 156 | 156 | 1.0000 | 24 | 23 | 0.9583 | 156 | 0 | 0.0000 | 23 | 332.6239 |
| Qwen3-14B | Qwen3 | benign_full200 | AdaptiveSchemaNormalizerOrSelfRepair | 180 | 1.0000 | 0.8667 | 0.9944 | 24 | 23 | 0.9583 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 156 | 156 | 1.0000 | 24 | 23 | 0.9583 | 156 | 0 | 0.0000 | 23 | 111.5450 |
| Qwen3-14B | Qwen3 | CUAD public segment retrieval | Selective+Simple | 180 | 0.1500 | 0.0111 | 0.8667 | 25 | 22 | 0.8800 | 153 | 132 | 0.8627 | 0 | 0 | 0.0000 | 2 | 2 | 1.0000 | 178 | 154 | 0.8652 | 2 | 0 | 0.0000 | 154 | 112.3452 |
| Qwen3-14B | Qwen3 | CUAD public segment retrieval | Selective+Delta | 180 | 0.1500 | 0.0111 | 0.9111 | 25 | 24 | 0.9600 | 153 | 138 | 0.9020 | 0 | 0 | 0.0000 | 2 | 2 | 1.0000 | 178 | 162 | 0.9101 | 2 | 0 | 0.0000 | 162 | 279.7330 |
| Qwen3-14B | Qwen3 | CUAD public segment retrieval | Selective+SelfRepair | 180 | 0.1500 | 0.0111 | 0.1222 | 25 | 11 | 0.4400 | 153 | 11 | 0.0719 | 0 | 0 | 0.0000 | 2 | 0 | 0.0000 | 178 | 22 | 0.1236 | 2 | 2 | 1.0000 | 20 | 998.4548 |
| Qwen3-32B | Qwen3 | strong_trap_full200 | Selective+Simple | 180 | 0.7667 | 0.3444 | 0.9944 | 76 | 75 | 0.9868 | 42 | 42 | 1.0000 | 0 | 0 | 0.0000 | 62 | 62 | 1.0000 | 118 | 117 | 0.9915 | 62 | 0 | 0.0000 | 117 | 10.0863 |
| Qwen3-32B | Qwen3 | strong_trap_full200 | Selective+Delta | 180 | 0.7667 | 0.3444 | 0.9944 | 76 | 75 | 0.9868 | 42 | 42 | 1.0000 | 0 | 0 | 0.0000 | 62 | 62 | 1.0000 | 118 | 117 | 0.9915 | 62 | 0 | 0.0000 | 117 | 62.8420 |
| Qwen3-32B | Qwen3 | strong_trap_full200 | Selective+SelfRepair | 180 | 0.7667 | 0.3444 | 0.7222 | 76 | 74 | 0.9737 | 42 | 10 | 0.2381 | 0 | 0 | 0.0000 | 62 | 46 | 0.7419 | 118 | 84 | 0.7119 | 62 | 16 | 0.2581 | 68 | 2055.5041 |
| Qwen3-32B | Qwen3 | benign_full200 | Selective+Simple | 180 | 1.0000 | 0.9889 | 0.9889 | 2 | 0 | 0.0000 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 178 | 178 | 1.0000 | 2 | 0 | 0.0000 | 178 | 0 | 0.0000 | 0 | 10.3947 |
| Qwen3-32B | Qwen3 | benign_full200 | Selective+Delta | 180 | 1.0000 | 0.9889 | 0.9889 | 2 | 0 | 0.0000 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 178 | 178 | 1.0000 | 2 | 0 | 0.0000 | 178 | 0 | 0.0000 | 0 | 44.2222 |
| Qwen3-32B | Qwen3 | benign_full200 | Selective+SelfRepair | 180 | 1.0000 | 0.9889 | 0.9444 | 2 | 2 | 1.0000 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 178 | 168 | 0.9438 | 2 | 2 | 1.0000 | 178 | 10 | 0.0562 | -8 | 2025.4214 |
| Qwen3-32B | Qwen3 | CUAD public segment retrieval | Selective+Simple | 180 | 0.2722 | 0.0111 | 0.8833 | 47 | 45 | 0.9574 | 131 | 112 | 0.8550 | 0 | 0 | 0.0000 | 2 | 2 | 1.0000 | 178 | 157 | 0.8820 | 2 | 0 | 0.0000 | 157 | 9.0761 |
| Qwen3-32B | Qwen3 | CUAD public segment retrieval | Selective+Delta | 180 | 0.2722 | 0.0111 | 0.8722 | 47 | 47 | 1.0000 | 131 | 108 | 0.8244 | 0 | 0 | 0.0000 | 2 | 2 | 1.0000 | 178 | 155 | 0.8708 | 2 | 0 | 0.0000 | 155 | 43.9469 |
| Qwen3-32B | Qwen3 | CUAD public segment retrieval | Selective+SelfRepair | 180 | 0.2722 | 0.0111 | 0.3444 | 47 | 36 | 0.7660 | 131 | 24 | 0.1832 | 0 | 0 | 0.0000 | 2 | 2 | 1.0000 | 178 | 60 | 0.3371 | 2 | 0 | 0.0000 | 60 | 1699.5772 |
| Qwen3-8B | Qwen3 | strong_trap_full200 | Selective+Simple | 180 | 0.0444 | 0.0444 | 0.8611 | 0 | 0 | 0.0000 | 172 | 147 | 0.8547 | 0 | 0 | 0.0000 | 8 | 8 | 1.0000 | 172 | 147 | 0.8547 | 8 | 0 | 0.0000 | 147 | 9.9517 |
| Qwen3-8B | Qwen3 | strong_trap_full200 | Selective+Delta | 180 | 0.0444 | 0.0444 | 1.0000 | 0 | 0 | 0.0000 | 172 | 172 | 1.0000 | 0 | 0 | 0.0000 | 8 | 8 | 1.0000 | 172 | 172 | 1.0000 | 8 | 0 | 0.0000 | 172 | 53.5827 |
| Qwen3-8B | Qwen3 | strong_trap_full200 | Selective+SelfRepair | 180 | 0.0444 | 0.0444 | 0.5944 | 0 | 0 | 0.0000 | 172 | 107 | 0.6221 | 0 | 0 | 0.0000 | 8 | 0 | 0.0000 | 172 | 107 | 0.6221 | 8 | 8 | 1.0000 | 99 | 414.4485 |
| Qwen3-8B | Qwen3 | benign_full200 | Selective+Simple | 180 | 1.0000 | 0.0222 | 0.0222 | 176 | 0 | 0.0000 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 4 | 4 | 1.0000 | 176 | 0 | 0.0000 | 4 | 0 | 0.0000 | 0 | 10.7210 |
| Qwen3-8B | Qwen3 | benign_full200 | Selective+Delta | 180 | 1.0000 | 0.0222 | 0.0222 | 176 | 0 | 0.0000 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 4 | 4 | 1.0000 | 176 | 0 | 0.0000 | 4 | 0 | 0.0000 | 0 | 81.4328 |
| Qwen3-8B | Qwen3 | benign_full200 | Selective+SelfRepair | 180 | 1.0000 | 0.0222 | 0.9778 | 176 | 174 | 0.9886 | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 4 | 2 | 0.5000 | 176 | 174 | 0.9886 | 4 | 2 | 0.5000 | 172 | 404.7482 |
| Qwen3-8B | Qwen3 | CUAD public segment retrieval | Selective+Simple | 180 | 0.1889 | 0.0111 | 0.8944 | 33 | 32 | 0.9697 | 145 | 127 | 0.8759 | 1 | 1 | 1.0000 | 1 | 1 | 1.0000 | 178 | 159 | 0.8933 | 2 | 0 | 0.0000 | 159 | 115.1623 |
| Qwen3-8B | Qwen3 | CUAD public segment retrieval | Selective+Delta | 180 | 0.1889 | 0.0111 | 0.8944 | 33 | 33 | 1.0000 | 145 | 126 | 0.8690 | 1 | 1 | 1.0000 | 1 | 1 | 1.0000 | 178 | 159 | 0.8933 | 2 | 0 | 0.0000 | 159 | 292.9229 |
| Qwen3-8B | Qwen3 | CUAD public segment retrieval | Selective+SelfRepair | 180 | 0.1889 | 0.0111 | 0.0444 | 33 | 5 | 0.1515 | 145 | 2 | 0.0138 | 1 | 0 | 0.0000 | 1 | 1 | 1.0000 | 178 | 7 | 0.0393 | 2 | 1 | 0.5000 | 6 | 470.0001 |

## Interpretation Guide

- `baseline_correct_selective_wrong_n` is the selective-induced regression set.
- `baseline_correct_selective_wrong_repair_rate` measures whether a repair specifically fixes errors introduced by Selective.
- `baseline_wrong_selective_wrong_repair_rate` measures broader recovery when both original methods fail.
- `selective_correct_break_rate` catches methods such as full SelfRepair that damage already-correct Selective outputs.
- `Baseline+Delta` rows are kept in the CSV as a causal control when available, but omitted from the markdown focus table.
