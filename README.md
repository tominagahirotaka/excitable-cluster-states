# Code for Secs. III and IV of "Cluster states of globally coupled excitable elements with repulsive interactions"

Author: Hirotaka Tominaga. Code: MIT License (`LICENSE`). Version 1.0.0.

This repository contains the scripts for the periodic cluster states and the period-doubled saddle of the consolidated
manuscript "Cluster states of globally coupled excitable elements with repulsive interactions: Multistability, chaotic
cluster motion, and noise-sustained switching" (Secs. III and IV, supplementary Secs. S1-S3). The stored outputs are in
the data archive `excitable-cluster-states-data-v1.0.0` ([Zenodo](https://doi.org/10.5281/zenodo.25138667)). Extract it so that its `analysis/` and
`manuscript/` directories sit next to `scripts/`. The inputs of Secs. V and VI are in the archives of the chaotic-cluster
and switching analyses (version 1.0.0: DOIs 10.5281/zenodo.24296955 and 10.5281/zenodo.24297764); the scripts and outputs
of the consolidated manuscript for those sections are added in version 1.1.0 of the two code repositories and data records
(chaotic-cluster data: https://doi.org/10.5281/zenodo.25138585;
switching data: https://doi.org/10.5281/zenodo.25138526). Supplementary Sec. S2 C belongs to the chaotic-cluster records and Sec. S2 D to the switching
records; the other parts of supplementary Secs. S1-S3 belong to this repository.

The coupling is given in the manuscript as eps K; these scripts use K at eps = 0.3 (eps K = 0.3 K).

## Regeneration from stored outputs

| Item | Command | Inputs (data archive) |
|---|---|---|
| Fig. 1 | `python scripts/build_four_cluster_figure.py` | `manuscript/figures/orbit_seed100{1,4}.npz`, `analysis/equal_two_cluster/`, `analysis/three_cluster_stability/`, `analysis/baseline_K_continuation/` |
| Fig. 2 | `python scripts/paper123_fig_saddle_pd.py` | `analysis/three_doubled_branch/`, `analysis/three_flip_scaling/points.json` |
| Fig. 3 | `python scripts/paper123_fig_section_approach.py` | `analysis/three_basin_bisection/tol2e-12/` |
| Fig. S1 | `python scripts/excitable_region_figure.py` | `analysis/excitable_region/` |
| Fig. S2 | `python scripts/paper123_fig_firing_patterns.py` | `analysis/firing_gaps/`, `analysis/splay_indices.json` |
| Fig. S3 | `python scripts/fig5_fine_resample.py`, then `python scripts/report_three_full100.py` | `analysis/three_basin_full100/` |

## Where the numbers come from

| Manuscript | Records (under `analysis/`) | Produced by |
|---|---|---|
| Table II (coexisting orbits) | `equal_two_cluster/`, `three_cluster_stability/`, `baseline_floquet/` | `equal_two_periodic_audit.py`, `three_cluster_stability.py` |
| Table III, Table S6 (stability intervals, brackets) | `shoot_boundaries/`, `five_upper_arc*/`, `equal_two_cluster/`, `three_cluster_stability/`, `seven_full_audit/` | `shoot_cluster_boundaries.py`, `arc_five_upper.py`, `refine_equal_two_stability.py`, `three_cluster_stability.py` |
| Sec. IV A, Fig. 2, Table S7 (doubled orbit, scaling, two representations) | `three_doubled_branch/`, `three_flip_scaling/`, `three_doubled_fixed_k_identity/` | `shoot_three_doubled_branch.py`, `validate_three_doubled.py`, `three_flip_scaling.py`, `compare_doubled_signs_fixed_k.py` |
| Sec. IV B, Fig. 3, Table S8, Fig. S3 (bisection, full-system checks) | `three_basin_bisection/`, `three_basin_other_k/`, `three_basin_full100/` | `three_basin_bisection.py`, `three_basin_other_k.py`, `three_basin_full100.py` |
| Sec. S1 A (uncoupled element) | `excitable_region/`, `supp_s10/` | `excitable_region_figure.py`, `gray_region_waveforms.py`, `supp_s10_checks.py` |
| Sec. S1 B, Table S1 (first ensemble) | `low_cluster_check/`, `many_cluster_check/`, `supp_s10/`, `n_effect_eps03/` | `low_cluster_check.py`, `many_cluster_check.py`, `supp_s10_checks.py` |
| Sec. S1 C, Table S2, Fig. S2 (firing volleys) | `firing_gaps/`, `splay_indices.json` | `firing_gaps_census.py`, `firing_gaps_summary.py`, `split_volley_check.py`, `split_volley_floquet.py`, `splay_indices.py` |
| Sec. S3 E, Tables S9-S11 (waveform harmonics) | `waveform_harmonics/` | `waveform_harmonics.py`, `xyy_harmonics.py`, `multi_harmonics.py`, `adhoc_predictors.py` (timing variables of Table S11) |

The full records of the first ensemble (about 0.9 GB) are not included. `analysis/eps_cluster_ensemble/runs_*.json` of the
data archive are extracts: the 2000 runs of each N on the grid of supplementary Sec. S1 B (eps = 0.2-0.4, eps K = -0.4 to
-1.2, seeds 5001-5050) with the six fields read by `supp_s10_checks.counts()`. Table S1 is recounted with

```
python -c "import sys, json; sys.path.insert(0, 'scripts'); import supp_s10_checks as s; print(json.dumps(s.counts(), indent=1))"
```

and agrees with `analysis/supp_s10/checks.json` (`python scripts/supp_s10_checks.py` also repeats the 480 integrations of
the uncoupled element, Sec. S1 A). The ensemble itself is fixed by its seeds and can be rerun with
`scripts/eps_cluster_ensemble.py`, which compiles `src/fhn_replay.c` (gcc) and runs `scripts/sim_worker.py` on each host;
for example, for N = 50 on this computer with four workers (the defaults of `--hosts` and `--seeds` are those of the
author's computers and of an earlier test, not of E1):

```
python scripts/eps_cluster_ensemble.py --N 50 --grid-eps 0.2,0.25,0.3,0.35,0.4 \
    --grid-q=-0.4,-0.5,-0.6,-0.7,-0.8,-0.9,-1.0,-1.2 --seeds 5001:5051 --hosts local:4 --save-final --tag N50_rerun
```

(`--grid-q=` keeps the list starting with a minus sign as one argument; the output, `runs_N50_rerun.json`, does not
overwrite the extract `runs_N50.json`.) The extracts suffice to recount Table S1. For checks of individual runs,
`firing_gaps_census.py` uses the centroids recorded by the ensemble simulation, and `low_cluster_check.py` uses the
`final_state` array saved with `--save-final`.

Each run integrates to t = 40000 (8e6 steps); the 2000 runs of one N take many CPU hours. Host names of the author's
computers also appear in the `host` field of some stored records. The reference figures are in `reference_outputs/` of the data
archive. Integration settings are listed in supplementary Table S3 and in the docstrings of the scripts. On 2026-12-13
this code and the data archive were placed in a new empty directory and the six commands above were run: the PNG files of
Figs. 1-3 and S1-S3 were reproduced pixel for pixel (Python 3.12.15, NumPy 2.5.4, SciPy 1.17.1, Matplotlib 3.11.2; the
original computations used the versions in `requirements.txt`). With other versions of Matplotlib the PNG files differ in
size and pixels; compare them with the PNG files in `reference_outputs/`. In particular,
`analysis/firing_gaps/firing_patterns.png` is the figure of the earlier manuscript; Fig. S2 is
`analysis/paper123_figs/firing_patterns.png`. The computations that produced the records were not
repeated.
