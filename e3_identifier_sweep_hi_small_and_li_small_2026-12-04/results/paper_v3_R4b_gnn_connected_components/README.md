# R4b: connected components instead of Leiden (HI-Small, 3 seeds)

Run 11 Dec 2026 on a MacBook (CPU), branch `paper-v3-runs` from `origin/main` 566f294. Code: `code/run_identifier_sweep.py`
with the new flag `--extra-algorithms components` and `FlaggedTransferGraph.rings(algorithm="components")` in
`code/identifier_sweep_library.py` (same commit as this folder). Inputs: the same three MEGA-PNA score exports as R6.

```
python code/run_identifier_sweep.py --scores <seed0_epoch39> <seed1_epoch27> <seed2_epoch35> \
  --overlay-dir <overlay v1.1>/AMLWorld/overlay --patterns <overlay v1.1>/AMLWorld/HI-Small_Patterns.txt \
  --extra-algorithms components --out-dir results/paper_v3_R4b_gnn_connected_components
```

What changed: after the flagged subgraph is built (same θ_M / θ_s fitted on validation as the main sweep), rings are its
connected components; there is no resolution to tune. Everything else (Leiden, Louvain, fusion, targets) is the main
sweep, recomputed; its Leiden tables are identical to `identifier_sweep_e3_hi_small_mega_pna_3_seeds_overlay_v1_1/`.
Regression check: with no new flag the summary is byte-identical to the committed one.

Result (test, 135 rings, mean over seeds):

| | Leiden (main) | Connected components |
| --- | --- | --- |
| GNN alone, ring recall | 0.795 ± 0.026 (107/135) | 0.704 ± 0.027 (95/135) |
| GNN alone, ring precision | 0.269 ± 0.012 | 0.255 ± 0.016 |
| GNN alone, mean purity | 0.734 ± 0.039 | 0.722 ± 0.044 |
| GNN alone, predicted rings | 303 ± 18 | 271 ± 15 |
| Full TR@CE at 100% / 0% sharing, recall | 0.775 / 0.770 (105 / 104) | 0.709 / 0.711 (96/135) |

Reading: Leiden finds about 12 more rings (and slightly higher precision) than plain components from the same flagged transfers, because components
glue neighbouring rings into one blob that then fails the two-sided 50% match. On validation, Leiden with γ ≈ 0.05
scored only slightly above components (ring F1 0.283 vs 0.282 for seed 0), so the gain on test is modest but consistent.
