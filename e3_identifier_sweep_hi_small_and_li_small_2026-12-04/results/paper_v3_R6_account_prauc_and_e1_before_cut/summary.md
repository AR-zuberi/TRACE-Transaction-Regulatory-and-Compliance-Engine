# R6: account-level PR-AUC and E1 before the test cut (HI-Small, MEGA-PNA)

Seeds: 3 score exports (best-validation checkpoints). Test split only; nothing fitted. Mean ± sd over seeds, in %.

## Account-level test PR-AUC (proposal target O3: ≥ 0.70)

| Computation | PR-AUC | O3 |
| --- | --- | --- |
| sklearn average_precision_score | 71.18 ± 0.49 | pass |
| auc(recall, precision) (MEGA's rule) | 71.18 ± 0.49 | pass |

Accounts active in the test window: 354,590 (scored 353,765), of which laundering 1,940 (seed 0; identical across seeds unless the sampler differs).

## E1 on test transfers before 2022-09-11 (minority-class F1 at M > 0.5, PR-AUC)

| Test transfers | F1 | PR-AUC | Transfers kept (scored) | Laundering kept |
| --- | --- | --- | --- | --- |
| All test days (check vs export self-check) | 75.89 ± 1.35 | 75.91 ± 0.46 | 863,059 | 1,611 |
| Before 2022-09-11 | 63.50 ± 1.88 | 60.98 ± 0.52 | 861,951 | 956 |

## Per seed

| Export | account PR-AUC (AP / trapezoid) | E1 all test F1 / PR-AUC | E1 before cut F1 / PR-AUC |
| --- | --- | --- | --- |
| mega_pna_hi_small_seed0_epoch39_edge_scores_val_test.csv.gz | 0.7082 / 0.7082 | 0.7713 / 0.7632 | 0.6520 / 0.6144 |
| mega_pna_hi_small_seed1_epoch27_edge_scores_val_test.csv.gz | 0.7174 / 0.7173 | 0.7608 / 0.7541 | 0.6382 / 0.6042 |
| mega_pna_hi_small_seed2_epoch35_edge_scores_val_test.csv.gz | 0.7098 / 0.7098 | 0.7445 / 0.7599 | 0.6149 / 0.6108 |
