# R4a: B1 (GFP graph features + XGBoost) through the same Leiden ring step (HI-Small, 3 seeds)

Question (OB, paper v3): is the ring-level result due to MEGA-PNA, or would any good transfer scorer do as well once
its scores go through the same thresholding + Leiden ring assembly?

## How it was run

1. **B1 scores** (12 Dec, Kaggle CPU, notebook `trace-cpu-paper-v3-b1-gfp-xgboost-saved-scores`, version 3):
   the team's B1 script `scripts/train_baseline_xgboost_graph_features.py`, unchanged except the new `--save-scores`
   flag, in the lab env's package versions (Python 3.10, snapml 1.17.2, xgboost 3.2.0, numpy 2.2.6, pandas 2.3.3,
   scikit-learn 1.7.2), 4 CPU threads. Test F1 per seed reproduces the lab run **exactly**:
   0.5966 / 0.6035 / 0.6171 (mean 60.57 ± 1.04), test PR-AUC 0.590 / 0.588 / 0.598.
   Score files: `b1_gfp_xgboost_hi_small_seed{0,1,2}_edge_scores_val_test.csv.gz` (every val/test transfer scored).
2. **Sweep** (Mac, CPU): the unchanged E3 sweep with the B1 files in place of the MEGA files; B1 seed i is paired
   with overlay seed i, exactly as MEGA seed i was. In `identifier_sweep_summary.md` the column "GNN alone" therefore
   means **B1 alone**, and "Full TR@CE" means fusion with B1 as the M score.

```
python code/run_identifier_sweep.py --scores <b1 seed0> <b1 seed1> <b1 seed2> \
  --overlay-dir <overlay v1.1>/AMLWorld/overlay --patterns <overlay v1.1>/AMLWorld/HI-Small_Patterns.txt \
  --bootstrap 2000 --out-dir results/paper_v3_R4a_b1_gfp_xgboost_with_same_leiden
```

## Result (test, mean ± sd over 3 seeds, 135 test rings)

| Scorer alone + Leiden (no identifiers) | MEGA-PNA | B1 GFP + XGBoost |
| --- | --- | --- |
| Ring recall (any sharing level) | 0.795 ± 0.026 (107/135) | 0.800 ± 0.038 (108/135) |
| Ring precision | 0.269 ± 0.012 | 0.162 ± 0.023 |
| Mean ring purity | 0.734 ± 0.039 | 0.441 ± 0.087 |
| Predicted rings | 303 ± 18 | 462 ± 93 |
| Val account F1 at the chosen threshold | 0.648 / 0.651 / 0.652 | 0.417 / 0.416 / 0.424 |

| Full TR@CE (fusion with B2 linkage) | MEGA-PNA | B1 |
| --- | --- | --- |
| Ring recall at 100% sharing | 0.775 (105/135) | 0.832 (112/135) |
| Ring recall at 0% sharing | 0.770 (104/135) | 0.758 (102/135) |
| T1 = recall 0% ÷ 100% (≥ 0.70) | 0.994 [0.981, 1.005] | 0.910 [0.861, 0.953] |
| T2 = share of B2-missed rings found (≥ 0.30) | 0.727 [0.656, 0.796] | 0.765 [0.692, 0.828] |
| Ring precision at 0% | 0.288 | 0.242 |

(Intervals: ring bootstrap, 2000 draws, as in the main E3 summary.)

## Reading

- **Ring recall is not what sets MEGA apart.** With the same Leiden step and no identifiers, B1 finds as many rings
  as MEGA (108 vs 107 of 135). The E3 claim "transaction structure finds rings when identifiers vanish" holds for both
  transfer-only scorers; neither uses phone/device/CNIC.
- **MEGA's gain is a cleaner case list.** B1 flags many more non-laundering accounts (val account F1 0.42 vs 0.65), so
  Leiden builds more and less pure rings: 462 vs 303 predicted rings, precision 0.16 vs 0.27, purity 0.44 vs 0.73.
  For an analyst that is about 1.5× more cases per true ring with B1.
- **Fusion:** with B1 the fitted fusion leans more on identifiers (recall falls from 112 to 102 rings as sharing goes
  from 100% to 0%; T1 0.91), while with MEGA it is almost flat (T1 0.99). Both pass both targets.
- Suggested sentence for the paper: "Passing B1's edge scores through the identical ring-assembly step recovers a similar
  number of rings (108 vs 107 of 135), but with lower ring precision (0.16 vs 0.27) and purity (0.44 vs 0.73); MEGA-PNA's
  advantage is in the quality of the case list rather than in ring recall."

Caveats: 3 seeds; the overlay identifiers are simulated (v1.1). Val account F1 values are from the sweep logs
(theta_M lines): MEGA from the 4 Dec HI-Small sweep, B1 from `logs/paper_v3_R4a_b1_gfp_xgboost_with_same_leiden_hi_small_3_seeds.log`.
