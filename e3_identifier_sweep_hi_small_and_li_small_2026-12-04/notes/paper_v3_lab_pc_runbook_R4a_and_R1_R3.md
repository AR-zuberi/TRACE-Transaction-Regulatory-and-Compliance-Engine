# Paper v3: lab PC runbook for R4a (B1 scores) and R1-R3 (MEGA-PNA without Payment Format)

Written 12 Dec 2026. These are the two v3 runs that cannot run on the MacBook: R4a needs snapml (Linux x86 wheels only),
and R1-R3 need the GPU. Pull branch `paper-v3-runs` into `~/trace-fyp` first. Run each long step in tmux.
Never run B1 and a GNN run at the same time; do R4a first (about 1-3 h), then R1-R3.
`E3=~/trace-fyp/e3_identifier_sweep_hi_small_and_li_small_2026-12-04`

## R4a: B1 (GFP + XGBoost) scores, then the same ring assembly

```
conda activate b1
cd ~/trace-fyp
python -u scripts/train_baseline_xgboost_graph_features.py --csv ~/data/AML/Small-HI/raw/HI-Small_Trans.csv \
  --out results/baseline_xgboost_with_graph_features/test_scores_3_seeds_rerun_with_saved_scores.json \
  --save-scores ~/data/AML/Small-HI/b1_gfp_xgboost_edge_scores_for_identifier_sweep \
  2>&1 | tee logs/paper_v3_R4a_b1_gfp_xgboost_hi_small_3_seeds_with_saved_scores.log
```

Acceptance: test F1 per seed equal to `results/baseline_xgboost_with_graph_features/test_scores_3_seeds.json`
(0.5966 / 0.6035 / 0.6171, mean 60.57 ± 1.04). Only `--save-scores` was added; training is unchanged.
Then copy the three `b1_gfp_xgboost_hi_small_seed{0,1,2}_edge_scores_val_test.csv.gz` (about 60 MB each, never commit
them) to the machine that runs the sweep, and run:

```
python code/run_identifier_sweep.py --scores <b1 seed0> <b1 seed1> <b1 seed2> \
  --overlay-dir <overlay v1.1>/AMLWorld/overlay --patterns <overlay v1.1>/AMLWorld/HI-Small_Patterns.txt \
  --out-dir results/paper_v3_R4a_b1_gfp_xgboost_with_same_leiden
```

In that summary the column "GNN alone" means "B1 alone" (the sweep reads any score export as M). Tested on 11 Dec with
a 20-tree basic-feature model: the saved file matches the MEGA seed 0 export row for row (tx_id, accounts, time, label,
split) and the sweep runs on it.

## R1-R3: MEGA-PNA without Payment Format (3 seeds, same budget and early-stop rule)

1. Make the data copy (about 1 min; never commit it):
   ```
   python $E3/code/paper_v3_r1_make_hi_small_copy_without_payment_format.py \
     --csv ~/data/AML/Small-HI/raw/HI-Small_Trans.csv --out-root ~/data_no_payment_format
   ```
   Check on the Mac, 11 Dec: 5,078,345 rows, no byte changed outside Payment Format (7 values became "ACH").
   MEGA builds a new processed cache in `~/data_no_payment_format/AML/Small-HI/processed/` on the first run.
2. Train, per seed S in 0, 1, 2, exactly like the main runs (tmux "mega_nopf_seedS" + the autosave session):
   ```
   ~/trace-fyp/scripts/run_mega_pna_and_multi_pna_training.sh mega_pna_no_payment_format S 100
   ~/trace-fyp/scripts/autosave_and_early_stop_mega_run.sh mega_pna_no_payment_format_seedS_100_epochs \
     ~/MEGA-GNN-TMLR/results_mega_pna_no_payment_format_seedS_100_epochs AML-Small-HI-MEGA-PNA S mega_nopf_seedS
   ```
   Results land in `results/mega_pna_no_payment_format_seedS_100_epochs/` (best checkpoint kept). The log's first line
   must show `data /home/trace0609/data_no_payment_format`, and MEGA's own line `Edge features being used` still lists
   Payment Format (constant, so z-normalised to 0).
3. Export the scores (GPU, a few minutes per seed). Use the copy as the data dir and the ORIGINAL csv for row matching:
   ```
   conda activate megagnn; cd ~/MEGA-GNN-TMLR
   python $E3/code/export_mega_pna_edge_scores_from_checkpoint.py \
     --run-dir ~/trace-fyp/results/mega_pna_no_payment_format_seedS_100_epochs \
     --data-dir ~/data_no_payment_format --transactions-csv ~/data/AML/Small-HI/raw/HI-Small_Trans.csv \
     --out-dir ~/data/AML/Small-HI/mega_pna_no_payment_format_edge_scores_for_identifier_sweep
   ```
   Self-check must be within 0.01 of the run's own stats.json.
4. Sweep (any CPU), MEGA seed i with overlay seed i:
   ```
   python code/run_identifier_sweep.py --scores <nopf seed0> <nopf seed1> <nopf seed2> \
     --overlay-dir ... --patterns .../HI-Small_Patterns.txt \
     --out-dir results/paper_v3_R1_R3_mega_pna_no_payment_format
   ```
   Paper slots: Table I row (test F1 / PR-AUC at the best-val epoch, from each run's stats.json) and V-B (ring recall
   at 0% sharing, GNN alone and full TR@CE).
