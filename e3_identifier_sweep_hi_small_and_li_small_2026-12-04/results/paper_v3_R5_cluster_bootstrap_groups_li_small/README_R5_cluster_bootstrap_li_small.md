# R5 on LI-Small: cluster bootstrap over merged groups (2 seeds)

Run 12 Dec 2026 (about 00:50 PKT) on the MacBook (CPU), branch `paper-v3-runs`, same code as the HI-Small R5 folder.

Inputs: MEGA-PNA LI-Small score exports, re-exported on Kaggle T4 on 11-12 Dec
(notebook `trace-gpu-mega-pna-li-small-score-export`, version 2) from the same best checkpoints as on 4 Dec:
seed 0 epoch 67, seed 1 epoch 43. Overlay v1.1 `overlay_LI-Small`, `LI-Small_Patterns.txt`.

```
python code/run_identifier_sweep.py --scores <li seed0_epoch67> <li seed1_epoch43> \
  --overlay-dir <overlay v1.1>/AMLWorld/overlay_LI-Small --patterns <overlay v1.1>/AMLWorld/LI-Small_Patterns.txt \
  --bootstrap 2000 --bootstrap-unit groups --out-dir results/paper_v3_R5_cluster_bootstrap_groups_li_small
```

## Re-export check

The new score files are not byte-identical to the 4 Dec files (SHA-256 786e2fcf… and fb891f0b… vs 6e241f76… and 9e7fe379…),
because MEGA's neighbour sampling on the GPU is not bit-for-bit reproducible. Each export's self-check against its training
run is within 0.004 (seed 0: test F1 −0.0015, PR-AUC +0.0002; seed 1: test F1 +0.0018, PR-AUC +0.0034).
To make sure this changes nothing, the default sweep (ring bootstrap) was re-run on the new files
(`paper_v3_li_small_default_sweep_on_rerun_export_2026-12-12/`): its summary is **identical** to the 4 Dec summary
(`identifier_sweep_e3_li_small_mega_pna_2_seeds_overlay_v1_1/`), line for line.

## Result

The 37 LI-Small test rings fall in 31 merged groups (`test_ring_merged_group_ids.json`); the "22 merged groups" in the
summary header counts groups whose median time lies in test, a different selection. Point estimates are unchanged.

| Full TR@CE | Point | Old 95% interval (37 rings) | Cluster 95% interval (31 groups) |
| --- | --- | --- | --- |
| T1 (≥ 0.70) | 0.942 | [0.875, 1.000] | [0.868, 1.000] |
| T2 (≥ 0.30) | 0.593 | [0.436, 0.752] | [0.406, 0.745] |
| T1 without N | 0.942 | [0.875, 1.000] | [0.868, 1.000] |
| T2 without N | 0.593 | [0.436, 0.752] | [0.406, 0.745] |

Reading: on LI most merged groups hold one test ring (37 rings, 31 groups), so the cluster interval is only slightly
wider than the ring interval. Both lower ends stay above the targets (T1 0.87 > 0.70; T2 0.41 > 0.30): both targets
still pass on LI-Small under the cluster bootstrap. Caveat: only 2 seeds and 37 rings, so the intervals are wide.
