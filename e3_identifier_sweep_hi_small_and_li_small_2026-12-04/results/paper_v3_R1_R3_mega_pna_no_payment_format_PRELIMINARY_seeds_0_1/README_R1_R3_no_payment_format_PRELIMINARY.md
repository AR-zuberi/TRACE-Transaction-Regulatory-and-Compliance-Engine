> **SUPERSEDED (13 Dec 2026):** final 3-seed results are in `../paper_v3_R1_R3_mega_pna_no_payment_format_3_seeds/`. Kept for the record only.

# R1-R3: MEGA-PNA on HI-Small without Payment Format (PRELIMINARY: seeds 0 and 1 of 3)

Question (OB, paper v3): how much of MEGA's result comes from the Payment Format column (ACH, Cheque, Bitcoin, …),
a feature real Pakistani bank/EMI data may not carry in the same form?

**Status:** seeds 0 and 1 done (12 Dec). Seed 2 started on Kaggle 12 Dec ~11:30 PKT (needs ~11 h). This folder is
replaced by `paper_v3_R1_R3_mega_pna_no_payment_format_3_seeds/` once seed 2 is in. Do not quote 2-seed numbers as final.

## How it was run

- Data: `code/paper_v3_r1_make_hi_small_copy_without_payment_format.py` copies HI-Small_Trans.csv and sets every
  Payment Format to the constant "ACH" (only field 9 changes; 5,078,345 rows). Kaggle CPU notebook
  `trace-cpu-paper-v3-cache-hi-small-no-payment-forma` built MEGA's processed cache from it and checked that the
  formatted Payment Format column has a single code (MEGA's z-norm then turns it into 0 for every edge).
- Training: Kaggle GPU notebooks `trace-gpu-paper-v3-mega-no-payment-format-seed{0,1,2}`: official MEGA commit 770a891,
  config `AML-Small-HI-MEGA-PNA.yaml`, batch 4096 × accumulation 8, 512 iterations/epoch, 100-epoch budget, the lab
  early-stop rule — the same settings as the team's lab HI-Small runs. Only the data changed.
- Score export from the best-val-F1 checkpoint with the usual self-check, then the unchanged E3 sweep
  (MEGA seed i with overlay seed i, 2000 ring-bootstrap draws).

## Deviations (report)

- Kaggle Tesla T4 (FP32) instead of the lab RTX 4000 Ada (TF32); 3 data-loader workers.
- Both seeds were stopped by the **10.75 h wall-clock cap** (Kaggle's 12 h session limit) after 81 epochs, not by the
  early-stop rule: val PR-AUC was still creeping up, so the rule had not fired. The lab runs with Payment Format
  stopped early at epochs 27-67. The best-val checkpoints are at epoch 63 for both seeds, well before the cap.

## Edge-level results (best-val-F1 checkpoint)

| Seed | Best epoch | Val F1 | Test F1 | Test PR-AUC | With Payment Format (lab): val F1 / test F1 / test PR-AUC |
| --- | --- | --- | --- | --- | --- |
| 0 | 63 | 0.651 | 0.549 | 0.673 | 0.669 / 0.771 / 0.763 |
| 1 | 63 | 0.648 | 0.569 | 0.669 | 0.669 / 0.760 / 0.754 |
| Mean (2 seeds) | | 0.649 | 0.559 | 0.671 | 0.669 / 0.766 / 0.759 (seeds 0-1) |

Export self-checks: within 0.002 of the training run on val and test; all 1,611 test laundering transfers scored.

## R6 metrics on the same scores (`account_prauc_and_e1_before_cut/`)

| Seeds 0-1 | With Payment Format (lab) | Without Payment Format |
| --- | --- | --- |
| Account-level test PR-AUC (O3 target ≥ 0.70) | 0.713 (0.708, 0.717) | 0.633 (0.625, 0.641) — **fails O3** |
| Edge F1 @0.5, full test | 0.766 | 0.559 |
| Edge F1 @0.5, test before 11 Sep | 0.645 | 0.390 |
| Edge PR-AUC, test before 11 Sep | 0.609 | 0.505 |

The drop is not an artefact of the laundering-heavy last test days: before the cut it is even larger.

## Ring-level results (E3 sweep, seeds 0-1, 135 test rings)

| | With Payment Format (3 seeds, 4 Dec) | Without Payment Format (2 seeds) |
| --- | --- | --- |
| GNN alone ring recall | 0.795 ± 0.026 (107/135) | 0.711 ± 0.042 (96/135) |
| GNN alone ring precision | 0.269 ± 0.012 | 0.139 ± 0.035 |
| GNN alone mean ring purity | 0.734 ± 0.039 | 0.391 ± 0.092 |
| GNN alone predicted rings | 303 ± 18 | 574 ± 146 |
| Full TR@CE recall at 100% / 0% sharing | 0.775 / 0.770 | 0.796 / 0.759 |
| Full TR@CE T1 (≥ 0.70) | 0.994 [0.981, 1.005] | 0.955 [0.921, 0.986] |
| Full TR@CE T2 (≥ 0.30) | 0.727 [0.656, 0.796] | 0.729 [0.648, 0.804] |

## Reading (preliminary)

- Validation F1 hardly moves (0.65 vs 0.67), but **test F1 drops ~20 points (0.56 vs 0.77) and test PR-AUC ~9 points
  (0.67 vs 0.76)**. Payment Format seems to help most on the later test period: without it the model generalises
  worse across the time split.
- At ring level, the GNN without Payment Format still finds about 71% of test rings with no identifiers (96 of 135),
  but its case list is roughly twice as noisy (precision 0.14 vs 0.27, purity 0.39 vs 0.73).
- The E3 targets still pass: identifier-free ring detection does not depend on Payment Format.
- The account-level O3 target (PR-AUC ≥ 0.70) does **not** pass without Payment Format (0.63).
- For the paper: report the Payment-Format ablation as a limitation-and-robustness result — topology alone keeps the
  E3 claim, but edge-level F1 relies noticeably on Payment Format on AMLworld.
