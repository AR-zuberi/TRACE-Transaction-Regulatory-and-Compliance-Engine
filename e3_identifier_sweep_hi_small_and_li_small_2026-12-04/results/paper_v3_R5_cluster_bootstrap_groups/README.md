# R5: cluster bootstrap over merged groups (HI-Small, 3 seeds)

Run 11 Dec 2026 on a MacBook (CPU), branch `paper-v3-runs` from `origin/main` 566f294. Code: `code/run_identifier_sweep.py`
with the new flag `--bootstrap-unit groups` (same commit as this folder). Inputs: the same three MEGA-PNA score exports as R6.

```
python code/run_identifier_sweep.py --scores <seed0_epoch39> <seed1_epoch27> <seed2_epoch35> \
  --overlay-dir <overlay v1.1>/AMLWorld/overlay --patterns <overlay v1.1>/AMLWorld/HI-Small_Patterns.txt \
  --bootstrap 2000 --bootstrap-unit groups --out-dir results/paper_v3_R5_cluster_bootstrap_groups
```

What changed: the old interval resampled the 135 test rings one by one. Rings in the same merged group share accounts,
so they are not independent. Here each draw resamples the merged groups (with replacement) and keeps all test rings of
each drawn group; same 2000 draws, same `default_rng(0)`, same T1/T2 formulas. The 135 test rings fall in 85 merged
groups (`test_ring_merged_group_ids.json`); the "76 merged groups" in the main summary counts groups whose median time
lies in test, a different selection. Point estimates are unchanged.

| Full TR@CE | Point | Old 95% interval (rings) | Cluster 95% interval (85 groups) |
| --- | --- | --- | --- |
| T1 (≥ 0.70) | 0.994 | [0.981, 1.005] | [0.982, 1.006] |
| T2 (≥ 0.30) | 0.727 | [0.656, 0.796] | [0.596, 0.871] |
| T1 without N | 0.985 | [0.970, 0.997] | [0.969, 0.997] |
| T2 without N | 0.759 | [0.687, 0.832] | [0.632, 0.888] |

Reading: T1 barely moves. The T2 interval roughly doubles in width, but its lower end (0.60) stays far above 0.30,
so both targets still pass under the cluster bootstrap.
