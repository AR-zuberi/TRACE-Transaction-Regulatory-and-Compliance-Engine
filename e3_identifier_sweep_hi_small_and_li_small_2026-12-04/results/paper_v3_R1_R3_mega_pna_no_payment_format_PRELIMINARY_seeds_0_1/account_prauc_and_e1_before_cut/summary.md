# R6: account-level PR-AUC and E1 before the test cut (HI-Small, MEGA-PNA)

Seeds: 2 score exports (best-validation checkpoints). Test split only; nothing fitted. Mean ± sd over seeds, in %.

## Account-level test PR-AUC (proposal target O3: ≥ 0.70)

| Computation | PR-AUC | O3 |
| --- | --- | --- |
| sklearn average_precision_score | 63.29 ± 1.10 | fail |
| auc(recall, precision) (MEGA's rule) | 63.28 ± 1.10 | fail |

Accounts active in the test window: 354,590 (scored 353,765), of which laundering 1,940 (seed 0; identical across seeds unless the sampler differs).

## E1 on test transfers before 2022-09-11 (minority-class F1 at M > 0.5, PR-AUC)

| Test transfers | F1 | PR-AUC | Transfers kept (scored) | Laundering kept |
| --- | --- | --- | --- | --- |
| All test days (check vs export self-check) | 55.93 ± 1.18 | 67.06 ± 0.33 | 863,059 | 1,611 |
| Before 2022-09-11 | 39.04 ± 1.61 | 50.46 ± 0.91 | 861,951 | 956 |

## Per seed

| Export | account PR-AUC (AP / trapezoid) | E1 all test F1 / PR-AUC | E1 before cut F1 / PR-AUC |
| --- | --- | --- | --- |
| mega_pna_no_payment_format_hi_small_seed0_epoch63_edge_scores_val_test.csv.gz | 0.6251 / 0.6251 | 0.5509 / 0.6730 | 0.3791 / 0.4982 |
| mega_pna_no_payment_format_hi_small_seed1_epoch63_edge_scores_val_test.csv.gz | 0.6407 / 0.6406 | 0.5676 / 0.6683 | 0.4018 / 0.5110 |
