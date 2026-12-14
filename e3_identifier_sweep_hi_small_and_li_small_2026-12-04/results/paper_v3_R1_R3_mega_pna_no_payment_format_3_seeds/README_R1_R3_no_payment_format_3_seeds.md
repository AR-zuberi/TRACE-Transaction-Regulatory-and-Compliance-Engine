# R1-R3: MEGA-PNA on HI-Small without Payment Format (final, 3 seeds)

Question (OB, paper v3): how much of MEGA's result comes from the Payment Format column (ACH, Cheque, Bitcoin, ...)?
Real Pakistani bank and EMI data may not carry that field in the same form.

**Status:** all 3 seeds done (13 Dec 2026). This folder replaces
`paper_v3_R1_R3_mega_pna_no_payment_format_PRELIMINARY_seeds_0_1/`.

## How it was run

**Data**
- `code/paper_v3_r1_make_hi_small_copy_without_payment_format.py` copies HI-Small_Trans.csv and sets every Payment
  Format to the constant "ACH". Only field 9 changes; all 5,078,345 rows are kept.
- MEGA's processed cache was built from that copy on Kaggle CPU. A check confirmed the Payment Format column holds a
  single code.

**Training**
- Kaggle GPU notebooks `trace-gpu-paper-v3-mega-no-payment-format-seed{0,1,2}`.
- Official MEGA commit 770a891, config `AML-Small-HI-MEGA-PNA.yaml`.
- Batch 4096 × accumulation 8, 512 iterations per epoch, 100-epoch budget, the lab early-stop rule.
- These are the same settings as the lab HI-Small runs; only the data changed.

**Scoring**
- Scores were exported from the best-val-F1 checkpoint and self-checked against the training run: within 0.002 on val
  and test for every seed, and all 1,611 test laundering transfers were scored.
- The E3 sweep ran unchanged: MEGA seed i is paired with overlay seed i, with 2000 ring-bootstrap draws.
- Commands are in `logs/paper_v3_R1_R3_mega_pna_no_payment_format_3_seeds.log` and
  `logs/paper_v3_R1_R3_no_payment_format_3_seeds_account_prauc_and_e1_before_cut.log`.

## Deviations (report these)

- Kaggle Tesla T4 (FP32) instead of the lab RTX 4000 Ada (TF32); 3 data-loader workers.
- **The 10.75 h wall-clock cap (Kaggle's 12 h session limit) stopped every seed, not the early-stop rule:**
  - seeds 0 and 1 after 81 epochs;
  - seed 2 after 80 epochs.
- Val PR-AUC was still creeping up, so the rule had not fired. The lab runs with Payment Format stopped at epochs 27-67.
- The best checkpoints (epochs 63, 63 and 47) fall well before the cap.
- Seed 2 waited about 4 h in Kaggle's queue: it started 12 Dec 15:21 PKT and finished about 02:10 PKT on 13 Dec.

## Edge-level results (best-val-F1 checkpoint, training-run numbers)

| Seed | Best epoch | Val F1 | Test F1 | Test PR-AUC | Lab with Payment Format: val F1 / test F1 / test PR-AUC |
| --- | --- | --- | --- | --- | --- |
| 0 | 63 | 0.651 | 0.549 | 0.673 | 0.669 / 0.771 / 0.763 |
| 1 | 63 | 0.648 | 0.569 | 0.669 | 0.669 / 0.760 / 0.754 |
| 2 | 47 | 0.652 | 0.681 | 0.707 | 0.662 / 0.744 / 0.759 |
| **Mean ± sd** | | **0.650 ± 0.002** | **0.600 ± 0.071** | **0.683 ± 0.021** | 0.667 / 0.758 ± 0.014 / 0.759 ± 0.005 |

## R6 metrics on the same scores (`account_prauc_and_e1_before_cut/`)

| 3 seeds | With Payment Format (lab) | Without Payment Format |
| --- | --- | --- |
| Account-level test PR-AUC (O3 target ≥ 0.70) | 0.712 ± 0.005 | 0.652 ± 0.034 (0.625 / 0.641 / 0.690): **fails O3** |
| Edge F1 at 0.5, full test (export) | 0.759 ± 0.014 | 0.601 ± 0.072 |
| Edge F1 at 0.5, test before 11 Sep | 0.635 ± 0.019 | 0.439 ± 0.084 |
| Edge PR-AUC, test before 11 Sep | 0.610 ± 0.005 | 0.524 ± 0.034 |

The drop is not an artefact of the laundering-heavy last test days: before the cut it is larger.

## Ring-level results (E3 sweep, 3 seeds, 135 test rings, Leiden)

| | With Payment Format (3 seeds, 4 Dec) | Without Payment Format (3 seeds) |
| --- | --- | --- |
| GNN-alone ring recall | 0.795 ± 0.026 (107/135) | 0.659 ± 0.095 (89/135) |
| GNN-alone ring precision | 0.269 ± 0.012 | 0.151 ± 0.033 |
| GNN-alone mean ring purity | 0.734 ± 0.039 | 0.431 ± 0.095 |
| GNN-alone predicted rings | 303 ± 18 | 499 ± 165 |
| GNN-alone ring recall, Louvain | 0.778 ± 0.026 (105/135) | 0.691 ± 0.038 (93/135) |
| B2 linkage recall at 100% / 0% sharing (B2 does not use MEGA) | 0.795 / 0.005 | 0.795 / 0.005 |
| Full TR@CE recall at 100% / 0% sharing | 0.775 / 0.770 | 0.714 / 0.691 |
| Full TR@CE T1 (pass ≥ 0.70) | 0.994 [0.981, 1.005] | 0.974 [0.947, 1.000] |
| Full TR@CE T2 (pass ≥ 0.30) | 0.727 [0.656, 0.796] | 0.657 [0.584, 0.731] |

Per seed, GNN alone with Leiden finds:
- seed 0: 100 rings (precision 0.114);
- seed 1: 92 rings (precision 0.163);
- seed 2: 75 rings (precision 0.177).

On validation, seed 2 picked Leiden resolution 0.001, the lowest value in the grid; seeds 0 and 1 picked 0.05. That
low resolution makes fewer, larger communities: 350 predicted rings, and fewer of them pass the two-sided 50% match.
With Louvain, seed 2 finds 92 rings, in line with the other seeds. The choice was made on validation as designed; it
is the main reason for the wide sd on GNN-alone recall.

## Reading

**Edge level**
- Validation F1 hardly moves (0.650 vs 0.667).
- Test F1 drops about 16 points (0.600 vs 0.758) and test PR-AUC about 8 points (0.683 vs 0.759).
- Seed 2 is the strongest of the three (test F1 0.681), so the drop varies a lot by seed (sd 0.071).
- Payment Format helps most on the later test period: without it, the model generalises worse across the time split.

**Account level**
- O3 (PR-AUC ≥ 0.70) fails without Payment Format: 0.652 on average, and only seed 2 (0.690) comes close.

**Ring level**
- With no identifiers, the GNN without Payment Format still finds about two thirds of test rings (89 of 135; 93 with
  Louvain).
- Its case list is noisier: precision 0.15 vs 0.27, purity 0.43 vs 0.73.

**E3 targets**
- Both still pass with clear margins (T1 0.974, T2 0.657).
- The identifier-free ring result does not depend on Payment Format.

**For the paper**
- Report this ablation as a limitation-and-robustness result: topology alone keeps the E3 claim, but edge-level and
  account-level scores on AMLworld rely noticeably on Payment Format.
- State that every seed hit the Kaggle cap, not the early-stop rule.
