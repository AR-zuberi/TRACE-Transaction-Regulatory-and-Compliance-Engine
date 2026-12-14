# TRACE: Transaction Regulatory and Compliance Engine

Code, configurations and results for the paper *Finding Laundering Rings Without Shared
Identifiers: Graph Neural Networks and a Ledger-Anchored Audit Trail* (TRACE project team,
FAST-NUCES Karachi).

TRACE looks for money-laundering rings from the shape of money flow rather than from shared
phones, devices or e-mail addresses. A multigraph neural network (MEGA-PNA) scores transfers
without ever seeing identifiers, and the Leiden algorithm groups flagged accounts into ring cases.
Experiment E3 removes shared identifiers step by step and counts how many true rings identifier
linkage and the graph model still find.

This repository holds the detection side (E1 and E3). The audit-trail code (E5, E6) will be added
with the final version of the paper.

All data is synthetic: no customer data is used or included.

## Where things are

| Folder | Contents |
|---|---|
| `e3_identifier_sweep_hi_small_and_li_small_2026-12-04/` | **Start here.** E3: code, results, logs and notes. Its own `README.md` explains the experiment. |
| `results/` | E1: MEGA-PNA, Multi-PNA and XGBoost training runs on HI-Small (configs, logs, best-validation checkpoints, test scores). |
| `kaggle/` | Kaggle notebooks and the LI-Small MEGA-PNA runs (Kaggle T4 GPU). |
| `scripts/` | Training runner, early-stop monitor and the XGBoost baseline. |
| `setup/` | Conda environments, pip package lists and the MEGA-GNN commit used. |
| `logs/` | Training and sweep logs. |

## Paper results and where they come from

Paths below are relative to `e3_identifier_sweep_hi_small_and_li_small_2026-12-04/` unless they
start with `/`.

| Paper | Source |
|---|---|
| Table I, MEGA-PNA (75.84 ± 1.40 F1) | `/results/mega_pna_hi_small_3_seeds_final_test_scores.md`, runs in `/results/mega_pna_seed{0,1,2}_100_epochs/` |
| Table I, XGBoost baselines | `/results/baseline_xgboost_basic_features_only/`, `/results/baseline_xgboost_with_graph_features/` |
| Table I, no payment format | `results/paper_v3_R1_R3_mega_pna_no_payment_format_3_seeds/` |
| E1 on LI-Small (46.5, 45.2) | `/kaggle/results/mega_pna_li_small_seed{0,1}_100_epochs_kaggle_t4/` |
| E1 account-level PR-AUC, test before 11 September | `results/paper_v3_R6_account_prauc_and_e1_before_cut/` |
| Fig. 2, Table II (HI-Small) | `results/identifier_sweep_e3_hi_small_mega_pna_3_seeds_overlay_v1_1/` |
| Fig. 2, Table II (LI-Small) | `results/identifier_sweep_e3_li_small_mega_pna_2_seeds_overlay_v1_1/` |
| Cluster-bootstrap intervals for T1 and T2 | `results/paper_v3_R5_cluster_bootstrap_groups/`, `results/paper_v3_R5_cluster_bootstrap_groups_li_small/` |
| Overlap and union of linkage and GNN rings (122 of 135) | `results/identifier_sweep_e3_union_check_b2_linkage_vs_gnn_rings_{hi_small_3_seeds,li_small_2_seeds}/` |
| Sensitivity variants (background 0% / 5%, pools of 1 / 3) | `/results/identifier_sweep_e3_*_sensitivity_*/` |
| Identifiers as extra edges in ring assembly (precision 0.46) | `results/identifier_sweep_e3_option1_identifier_edges_in_ring_assembly_*/` |
| Table III, connected components | `results/paper_v3_R4b_gnn_connected_components/` |
| Table III, B1 (GFP + XGBoost) scores with Leiden | `results/paper_v3_R4a_b1_gfp_xgboost_with_same_leiden/` |
| Table III, no payment format | `results/paper_v3_R1_R3_mega_pna_no_payment_format_3_seeds/` |

Each results folder has a `summary.md` or `identifier_sweep_summary.md` to read first, and a
`.json` file with the exact numbers. `results/paper_v3_runs_summary.md` collects the paper-v3 runs
in one place.

## Reproducing

**Data.** Download AMLworld HI-Small and LI-Small (`*_Trans.csv`, `*_Patterns.txt`) from
https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml.
The data is not included here.

**Identifier overlay.** AMLworld has no phones or devices, so E3 adds a synthetic overlay
(paper, Section IV-B, describes how it is built). The overlay files are not included here.

**E1 (MEGA-PNA training).** Uses the official MEGA-GNN code, unmodified
(https://github.com/hcagri/MEGA-GNN-TMLR, commit in `setup/mega_gnn_official_repo_commit_used.txt`),
with the conda environment in `setup/conda_env_for_mega_gnn.yml`. Run
`scripts/run_mega_pna_and_multi_pna_training.sh mega_pna <seed> 100`. Our settings differ from
the published ones (batch 4,096 with 8-step accumulation, at most 100 epochs with early stopping);
the paper's Section IV-C lists every difference.

**E3 (identifier sweep).** Runs on any CPU in a few minutes:

```
pip install -r e3_identifier_sweep_hi_small_and_li_small_2026-12-04/code/requirements_identifier_sweep.txt
python e3_identifier_sweep_hi_small_and_li_small_2026-12-04/code/run_identifier_sweep.py \
  --scores <MEGA-PNA edge-score export, one file per seed> \
  --overlay-dir <overlay folder> --patterns <AMLworld>/HI-Small_Patterns.txt \
  --out-dir <output folder>
```

The edge-score exports come from the best-validation checkpoints via
`code/export_mega_pna_edge_scores_from_checkpoint.py` (or the Kaggle notebooks in
`kaggle_notebooks/`). `code/README_HOW_THE_IDENTIFIER_SWEEP_WORKS.md` gives every step and option.
All weights, thresholds and Leiden settings are fitted on validation; the test split is only
reported.
