# Conference paper v3 runs: summary (status 13 Dec 2026)

Branch `paper-v3-runs`, based on `origin/main` 566f294. Inputs: the three HI-Small MEGA-PNA score exports (Kaggle T4,
re-downloaded 11 Dec, SHA-256 equal to the committed manifests), overlay v1.1, `HI-Small_Patterns.txt`.
Regression check: with the new code and no new flags, the main sweep summary is byte-identical to the committed
`identifier_sweep_e3_hi_small_mega_pna_3_seeds_overlay_v1_1/identifier_sweep_summary.md`
(`logs/paper_v3_regression_check_default_sweep_unchanged_after_v3_edits.log`).
Everything is fitted on validation and reported on test. Mean ± sd over seeds 0-2; (rings found / 135) in brackets.

| Run | Status | Folder |
| --- | --- | --- |
| R6 account PR-AUC + E1 before 11 Sep | done (HI, 3 seeds) | `paper_v3_R6_account_prauc_and_e1_before_cut/` |
| R4b GNN scores + connected components | done (HI, 3 seeds) | `paper_v3_R4b_gnn_connected_components/` |
| R5 cluster bootstrap over merged groups | done for HI and LI (LI re-exported on Kaggle T4, 12 Dec; rerun sweep identical to 4 Dec) | `paper_v3_R5_cluster_bootstrap_groups/`, `paper_v3_R5_cluster_bootstrap_groups_li_small/` |
| R4a B1 (GFP + XGBoost) + same Leiden | done (B1 on Kaggle CPU, test F1 identical to lab; sweep on Mac, 12 Dec) | `paper_v3_R4a_b1_gfp_xgboost_with_same_leiden/` |
| R1-R3 MEGA-PNA without Payment Format | done (3 seeds on Kaggle T4; all stopped by the 10.75 h cap; 13 Dec) | `paper_v3_R1_R3_mega_pna_no_payment_format_3_seeds/` (preliminary 2-seed folder superseded) |

## Paper slots

**V-A, E1 before 11 Sep (R6).** Transfer-level test F1 75.89 ± 1.35 and PR-AUC 75.91 ± 0.46 on the full test split
(reproduces the exports' self-check) fall to F1 63.50 ± 1.88 and PR-AUC 60.98 ± 0.52 on test days before 11 Sep.
The last test days hold about 1,100 scored transfers, 655 of them laundering, so they lift the full-test numbers.
The published MEGA numbers use the same full test split, so the comparison with 74.01 stands; the drop should be
stated as a limitation.

**V-B or VI, account-level PR-AUC (R6).** 0.712 ± 0.005 (seeds 0.708 / 0.717 / 0.710) over 354,590 test-window
accounts, 1,940 laundering. Passes O3 (≥ 0.70) narrowly.

**V-B / Table II, ring-level flow baseline: GNN + connected components (R4b).**

| GNN alone | Leiden (main) | Connected components |
| --- | --- | --- |
| Ring recall | 0.795 ± 0.026 (107) | 0.704 ± 0.027 (95) |
| Ring precision | 0.269 ± 0.012 | 0.255 ± 0.016 |
| Mean purity | 0.734 ± 0.039 | 0.722 ± 0.044 |
| Predicted rings | 303 ± 18 | 271 ± 15 |

Leiden finds about 12 more rings from the same flagged transfers, because components merge neighbouring rings into
blobs that fail the two-sided 50% match. Neither uses identifiers, so the components recall is also flat across
sharing levels (full TR@CE 0.709 at 100%, 0.711 at 0%).

**IV-C, V-B, cluster-bootstrap intervals (R5, HI).** 135 test rings in 85 merged groups; 2000 draws, `default_rng(0)`.

| Full TR@CE | Point | Ring bootstrap (old) | Cluster bootstrap (new) |
| --- | --- | --- | --- |
| T1 (≥ 0.70) | 0.994 | [0.981, 1.005] | [0.982, 1.006] |
| T2 (≥ 0.30) | 0.727 | [0.656, 0.796] | [0.596, 0.871] |
| T1 without N | 0.985 | [0.970, 0.997] | [0.969, 0.997] |
| T2 without N | 0.759 | [0.687, 0.832] | [0.632, 0.888] |

The T2 interval roughly doubles in width but stays far above 0.30. Note for the text: the "76 merged groups" in the
paper counts groups whose median time falls in test; the 135 test rings themselves belong to 85 groups.

**R5 on LI-Small (2 seeds).** 37 test rings in 31 merged groups; same settings.

| Full TR@CE | Point | Ring bootstrap (old) | Cluster bootstrap (new) |
| --- | --- | --- | --- |
| T1 (≥ 0.70) | 0.942 | [0.875, 1.000] | [0.868, 1.000] |
| T2 (≥ 0.30) | 0.593 | [0.436, 0.752] | [0.406, 0.745] |

(Without N: same numbers.) Most LI groups hold one test ring, so the interval barely widens; both targets still pass.

**Table II, B1 + same Leiden (R4a).** B1 re-trained on Kaggle CPU with `--save-scores` (test F1 0.5966 / 0.6035 / 0.6171,
identical to the lab), then the unchanged sweep with B1 as the edge scorer. Test, 3 seeds, 135 rings:

| Scorer alone + Leiden | MEGA-PNA | B1 GFP + XGBoost |
| --- | --- | --- |
| Ring recall | 0.795 ± 0.026 (107/135) | 0.800 ± 0.038 (108/135) |
| Ring precision | 0.269 ± 0.012 | 0.162 ± 0.023 |
| Mean ring purity | 0.734 ± 0.039 | 0.441 ± 0.087 |
| Predicted rings | 303 ± 18 | 462 ± 93 |
| Full TR@CE T1 / T2 | 0.994 / 0.727 | 0.910 / 0.765 |

Same ring recall; MEGA's advantage is a cleaner case list (precision 0.27 vs 0.16, purity 0.73 vs 0.44). Both pass
both targets. The paper should not claim MEGA finds more rings than B1 under the same ring step.

**Table I and V-B, no Payment Format (R1-R3), 3 seeds.** Same MEGA settings, Payment Format set to one constant;
Kaggle T4. All seeds were stopped by the 10.75 h cap (epochs 81 / 81 / 80; best epochs 63 / 63 / 47), not by the
early-stop rule.

| | With Payment Format (lab, 3 seeds) | Without Payment Format (3 seeds) |
| --- | --- | --- |
| Val F1 | 0.667 | 0.650 ± 0.002 |
| Test F1 | 0.758 ± 0.014 | 0.600 ± 0.071 (0.549 / 0.569 / 0.681) |
| Test PR-AUC | 0.759 ± 0.005 | 0.683 ± 0.021 |
| Account PR-AUC (O3 ≥ 0.70) | 0.712 ± 0.005 | 0.652 ± 0.034 (fails) |
| Edge F1 before 11 Sep | 0.635 | 0.439 |
| GNN-alone ring recall (Leiden) | 0.795 (107/135) | 0.659 ± 0.095 (89/135) |
| GNN-alone ring recall (Louvain) | 0.778 (105/135) | 0.691 ± 0.038 (93/135) |
| GNN-alone ring precision | 0.269 | 0.151 |
| Full TR@CE T1 / T2 | 0.994 / 0.727 | 0.974 / 0.657 |

On validation, seed 2 picked Leiden resolution 0.001 (the lowest grid value), giving fewer, larger communities
(75 rings found vs 92 with Louvain); that is most of the spread in GNN-alone recall. Edge- and account-level scores
depend noticeably on Payment Format (O3 fails without it); the identifier-free ring result (E3) still passes.