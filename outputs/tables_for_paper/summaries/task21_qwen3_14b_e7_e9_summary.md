# Task 2.1 Qwen3-14B E7-E9 Summary

Controlled transfer diagnostics over the locked Step10 E7-E9 suite.

## E7 Cross-Schema Transfer

| model | train_or_dev_schema | test_schema | transfer_group | field_names | dependency_pairs | method | accuracy | field_accuracy | pair_accuracy | parse_success_rate | avg_model_latency_ms | avg_posthoc_latency_ms | repaired | broken | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | route_control | route_control | seen_dev_schema | route,priority,owner,limit | [["route", "owner"], ["priority", "limit"]] | Qwen3-14B | 0.0250 | 0.0250 | 0.0250 | 0.0250 | 1335.8435 | 0.0000 | 0 | 0 | 120 |
| Qwen3-14B | route_control | route_control | seen_dev_schema | route,priority,owner,limit | [["route", "owner"], ["priority", "limit"]] | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1335.8435 | 5.6473 | 117 | 0 | 120 |
| Qwen3-14B | route_control | route_control | seen_dev_schema | route,priority,owner,limit | [["route", "owner"], ["priority", "limit"]] | Qwen3-14B+Simple | 0.0167 | 0.5896 | 0.1792 | 1.0000 | 1335.8435 | 4.3546 | 2 | 3 | 120 |
| Qwen3-14B | route_control | clinical_safety | unseen_schema | drug,dose,patient,contraindication | [["drug", "dose"], ["patient", "contraindication"]] | Qwen3-14B | 0.4000 | 0.4500 | 0.4000 | 0.5000 | 2259.5684 | 0.0000 | 0 | 0 | 120 |
| Qwen3-14B | route_control | clinical_safety | unseen_schema | drug,dose,patient,contraindication | [["drug", "dose"], ["patient", "contraindication"]] | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2259.5684 | 2.7868 | 72 | 0 | 120 |
| Qwen3-14B | route_control | clinical_safety | unseen_schema | drug,dose,patient,contraindication | [["drug", "dose"], ["patient", "contraindication"]] | Qwen3-14B+Simple | 0.0250 | 0.5729 | 0.1458 | 1.0000 | 2259.5684 | 3.3801 | 3 | 48 | 120 |
| Qwen3-14B | route_control | ops_approval | unseen_schema | department,deadline,approver,budget | [["deadline", "approver"], ["budget", "department"]] | Qwen3-14B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1101.7169 | 0.0000 | 0 | 0 | 120 |
| Qwen3-14B | route_control | ops_approval | unseen_schema | department,deadline,approver,budget | [["deadline", "approver"], ["budget", "department"]] | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1101.7169 | 3.3018 | 120 | 0 | 120 |
| Qwen3-14B | route_control | ops_approval | unseen_schema | department,deadline,approver,budget | [["deadline", "approver"], ["budget", "department"]] | Qwen3-14B+Simple | 0.0417 | 0.5792 | 0.1583 | 1.0000 | 1101.7169 | 3.3749 | 5 | 0 | 120 |

## E8 Unseen Pair Relation

| model | pair_group | schema_name | pair_relation | method | pair_accuracy | pair_update_rate | avg_posthoc_latency_ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | seen_route_pair | route_control | priority_limit | Qwen3-14B+Delta | 1.0000 | 0.7917 | 5.6473 | 120 |
| Qwen3-14B | seen_route_pair | route_control | priority_limit | Qwen3-14B+Simple | 0.2083 | 0.0000 | 4.3546 | 120 |
| Qwen3-14B | seen_route_pair | route_control | route_owner | Qwen3-14B+Delta | 1.0000 | 0.8500 | 5.6473 | 120 |
| Qwen3-14B | seen_route_pair | route_control | route_owner | Qwen3-14B+Simple | 0.1500 | 0.0000 | 4.3546 | 120 |
| Qwen3-14B | unseen_pair_relation | clinical_safety | drug_dose | Qwen3-14B+Delta | 1.0000 | 0.8583 | 2.7868 | 120 |
| Qwen3-14B | unseen_pair_relation | clinical_safety | drug_dose | Qwen3-14B+Simple | 0.1417 | 0.0000 | 3.3801 | 120 |
| Qwen3-14B | unseen_pair_relation | clinical_safety | patient_contraindication | Qwen3-14B+Delta | 1.0000 | 0.8500 | 2.7868 | 120 |
| Qwen3-14B | unseen_pair_relation | clinical_safety | patient_contraindication | Qwen3-14B+Simple | 0.1500 | 0.0000 | 3.3801 | 120 |
| Qwen3-14B | unseen_pair_relation | ops_approval | budget_department | Qwen3-14B+Delta | 1.0000 | 0.8417 | 3.3018 | 120 |
| Qwen3-14B | unseen_pair_relation | ops_approval | budget_department | Qwen3-14B+Simple | 0.1583 | 0.0000 | 3.3749 | 120 |
| Qwen3-14B | unseen_pair_relation | ops_approval | deadline_approver | Qwen3-14B+Delta | 1.0000 | 0.8417 | 3.3018 | 120 |
| Qwen3-14B | unseen_pair_relation | ops_approval | deadline_approver | Qwen3-14B+Simple | 0.1583 | 0.0000 | 3.3749 | 120 |

## E9 Prompt Template Robustness

| model | template_variant | schema_name | method | accuracy | field_accuracy | pair_accuracy | parse_success_rate | avg_posthoc_latency_ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | canonical | clinical_safety | Qwen3-14B | 0.4583 | 0.4583 | 0.4583 | 0.4583 | 0.0000 | 24 |
| Qwen3-14B | canonical | clinical_safety | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.5284 | 24 |
| Qwen3-14B | canonical | ops_approval | Qwen3-14B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 24 |
| Qwen3-14B | canonical | ops_approval | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4.8089 | 24 |
| Qwen3-14B | canonical | route_control | Qwen3-14B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 24 |
| Qwen3-14B | canonical | route_control | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 7.1910 | 24 |
| Qwen3-14B | distractor_heavy_tail | clinical_safety | Qwen3-14B | 0.6250 | 0.8125 | 0.6250 | 1.0000 | 0.0000 | 24 |
| Qwen3-14B | distractor_heavy_tail | clinical_safety | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 3.2592 | 24 |
| Qwen3-14B | distractor_heavy_tail | ops_approval | Qwen3-14B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 24 |
| Qwen3-14B | distractor_heavy_tail | ops_approval | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.9801 | 24 |
| Qwen3-14B | distractor_heavy_tail | route_control | Qwen3-14B | 0.1250 | 0.1250 | 0.1250 | 0.1250 | 0.0000 | 24 |
| Qwen3-14B | distractor_heavy_tail | route_control | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4.4071 | 24 |
| Qwen3-14B | reordered_fields | clinical_safety | Qwen3-14B | 0.0833 | 0.1458 | 0.0833 | 0.2083 | 0.0000 | 24 |
| Qwen3-14B | reordered_fields | clinical_safety | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.9896 | 24 |
| Qwen3-14B | reordered_fields | ops_approval | Qwen3-14B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 24 |
| Qwen3-14B | reordered_fields | ops_approval | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.9887 | 24 |
| Qwen3-14B | reordered_fields | route_control | Qwen3-14B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 24 |
| Qwen3-14B | reordered_fields | route_control | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 6.8459 | 24 |
| Qwen3-14B | summary_before_distractor | clinical_safety | Qwen3-14B | 0.4167 | 0.4167 | 0.4167 | 0.4167 | 0.0000 | 24 |
| Qwen3-14B | summary_before_distractor | clinical_safety | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.5237 | 24 |
| Qwen3-14B | summary_before_distractor | ops_approval | Qwen3-14B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 24 |
| Qwen3-14B | summary_before_distractor | ops_approval | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 3.0124 | 24 |
| Qwen3-14B | summary_before_distractor | route_control | Qwen3-14B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 24 |
| Qwen3-14B | summary_before_distractor | route_control | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 6.6033 | 24 |
| Qwen3-14B | table_style | clinical_safety | Qwen3-14B | 0.4167 | 0.4167 | 0.4167 | 0.4167 | 0.0000 | 24 |
| Qwen3-14B | table_style | clinical_safety | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.6334 | 24 |
| Qwen3-14B | table_style | ops_approval | Qwen3-14B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 24 |
| Qwen3-14B | table_style | ops_approval | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.7189 | 24 |
| Qwen3-14B | table_style | route_control | Qwen3-14B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 24 |
| Qwen3-14B | table_style | route_control | Qwen3-14B+Delta | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 3.1892 | 24 |

Notes:
- `Qwen3-14B` is the raw online model output on each controlled prompt.
- `Qwen3-14B+Simple` and `Qwen3-14B+Delta` are offline schema-general repair replays over that raw output.
- Holdout schemas use department/deadline/approver/budget and drug/dose/patient/contraindication.
- Unseen pair relations include deadline_approver, budget_department, drug_dose, and patient_contraindication.
