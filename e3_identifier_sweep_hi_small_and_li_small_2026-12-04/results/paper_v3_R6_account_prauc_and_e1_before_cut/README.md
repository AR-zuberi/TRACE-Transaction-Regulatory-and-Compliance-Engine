# R6: account-level PR-AUC and E1 without the last test days (HI-Small, 3 seeds)

Run 11 Dec 2026 on a MacBook (CPU), branch `paper-v3-runs` from `origin/main` 566f294; the code is
`code/paper_v3_r6_account_level_prauc_and_e1_before_test_cut.py` in the same commit as this folder.

Inputs: the three MEGA-PNA score exports from Kaggle notebook
`abdulrehmanzuberi/trace-gpu-mega-pna-hi-small-score-export-3-seeds` (re-downloaded 11 Dec; SHA-256 equal to
`results/mega_pna_edge_score_export_hi_small_3_seeds_kaggle_t4/*manifest.json`).

```
python code/paper_v3_r6_account_level_prauc_and_e1_before_test_cut.py \
  --scores <exports>/mega_pna_hi_small_seed0_epoch39_edge_scores_val_test.csv.gz \
           <exports>/mega_pna_hi_small_seed1_epoch27_edge_scores_val_test.csv.gz \
           <exports>/mega_pna_hi_small_seed2_epoch35_edge_scores_val_test.csv.gz \
  --out-dir results/paper_v3_R6_account_prauc_and_e1_before_cut
```

Test split only; nothing is fitted. Read `summary.md`; everything is in `results.json`.
Check: the "all test days" row reproduces each export's own self-check (seed 0: F1 0.7713, PR-AUC 0.7632).

Reading: account-level PR-AUC 0.712 ± 0.005 passes O3 (≥ 0.70) narrowly. On test days before 11 September
transfer-level F1 falls from 75.9 to 63.5 and PR-AUC from 75.9 to 61.0: the last test days hold about 1,100
scored transfers of which 655 are laundering, so they lift the full-test numbers (the published MEGA numbers
use the same full test split).
