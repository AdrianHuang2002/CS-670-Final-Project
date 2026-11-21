# B0 ground-truth evaluation report

## Scope and verification

This report evaluates the saved EMDB GT SMPL → GMR → Unitree G1 B0 reference. B0 is not measured Unitree G1 ground truth. No SMPL reconstruction, GMR retargeting, GVHMR, or WHAM was rerun. The original NPZ and CSV artifacts remain intact.

The existing Slurm allocation `2031577` on `ials-gpu014` supplied all numerical tests, MuJoCo FK, evaluation, and plotting. All 18 pairs and 5,302 frames passed source-index, FPS, contact-mask, input-hash, finite-data, and figure checks. GMR success is 5,302/5,302; 0 joint-limit violations. Twelve tests pass. Logs are under `logs/`. There are 18 canonical contact NPZs, 18 rows in each principal per-clip CSV, 522 per-joint rows, 72 sequence diagnostic plots, and three report figures.

## Original versus revised measurements

Unless marked pooled, values below are unweighted means of the 18 per-clip values. Original values were recomputed directly from `results/metrics/gt_human_per_clip.csv` and `gt_robot_per_clip.csv`.

| Metric | Original B0 | Revised B0 | Interpretation |
| --- | ---: | ---: | --- |
| Human foot sliding | 0.129658 m/s | 0.097102 m/s | Revised uses horizontal displacement over consecutive GT contact frames; original used centered 3D foot speed at contact frames. |
| G1 foot sliding | 0.118000 m/s | 0.089615 m/s | Same contact-mask and transition rule. 3,711 valid transitions across all clips. |
| G1 joint jerk RMS | 1246.248 rad/s³ | 231.422 rad/s³ | Original RMS used the 29-joint vector norm; revised is scalar RMS across frame-joint samples. Pooled scalar RMS is 253.919 rad/s³. No filtering. |
| Heuristic flight fraction | 0.345809 | 0.345809 | Canonical GT masks were frozen, with diagnostic flags. |
| Mean G1/human root path ratio | 0.901067 | 0.901067 | This is an observed outcome; the actual configured pelvis scale is 0.900000 for every clip. |
| Joint-limit violations | 0 | 0 | All valid limited joint-frame samples checked; maximum excess 0 rad. |

New metrics: mean raw origin-aligned root RMSE is **0.259658 m**; mean GMR-scale-corrected root RMSE is **0.012594 m**. Their pooled RMS values across 5,302 frames are **0.335450 m** and **0.015201 m**. Mean raw endpoint error is **0.435774 m**. Mean raw root velocity RMSE is **0.115192 m/s**; scale-corrected root velocity RMSE is **0.056729 m/s**. Mean G1 joint acceleration RMS is **13.935149 rad/s²**, with pooled RMS **15.113811 rad/s²**. The per-clip mean COM vertical range is **0.254508 m**.

The large raw root error mostly reflects the intentional 0.9 GMR scale. The remaining scale-corrected error represents IK/root tracking deviation; it is not removed by fitting an extra scale. The old jerk and new jerk use different aggregation norms; the new values are still substantial, especially for fast motions (`P8_67`: 519.226 rad/s³). The test suite confirms 30 FPS derivative scaling, angular unwrap, known nonzero jerk, and invalid-gap isolation. We found no evidence that the high jerk is caused by a unit or FPS bug, though an unfiltered high-order derivative remains sensitive to frame-level IK variation.

## Contact diagnostic findings

The SMPL Y-up to GMR Z-up conversion was checked in the existing baseline; pelvis-to-foot height is physically plausible. Every selected frame is marked valid, and the six high-flight clips have a finite estimated ground height throughout. Thus these six high-flight fractions are not caused by invalid-frame gaps or an undefined ground envelope. The detector uses the SMPL foot joint without a foot-orientation or sole offset, so it is a proxy for real ground contact.

| Clip | Flight fraction | Flight frames | Near-ground foot rejected as too fast | Both feet above height threshold |
| --- | ---: | ---: | ---: | ---: |
| P4_37 | 0.870 | 261 | 204 | 57 |
| P8_67 | 0.700 | 210 | 119 | 91 |
| P6_47 | 0.670 | 201 | 200 | 1 |
| P3_28 | 0.570 | 171 | 167 | 4 |
| P9_75 | 0.560 | 168 | 168 | 0 |
| P6_46 | 0.527 | 158 | 122 | 36 |

The 0.30 m/s **3D** speed cutoff is the main source of low contact coverage for four clips, particularly `P6_47` and `P9_75`. Fast jogging/sprinting plausibly contributes true airborne phases in `P4_37` and `P8_67`, but a ground-near ankle/foot joint moving quickly cannot by itself establish whether the sole is in contact. A threshold sensitivity audit (`0.3`, `0.5`, `0.7`, `1.0` m/s) showed large changes in flight fraction; for example `P4_37` fell from 0.870 to 0.333 at 1.0 m/s. Because no official EMDB contact labels are present, these masks are frozen as **versioned heuristic annotations with coverage limitations**, not asserted as physical ground-truth contacts. Future B1/B2 comparisons should use these identical masks and report coverage beside sliding.

All six clips remain in every aggregate. Sliding on `P4_37` has only 16 valid stance transitions, so its value is especially fragile. Any clip with zero stance transitions would be marked unavailable, with its ID reported in aggregate exclusions.

## Robot geometry and ground

MuJoCo FK uses all 38 non-world body inertial masses and the model's 34.377142 kg total mass for COM. Penetration uses the four active spherical collision geoms under each ankle-roll link against the model's Z=0 plane. `P8_67` has persistent foot penetration: **100%** of foot-frame samples exceed 0.1 mm, and maximum depth is **0.352977 m**. `P8_65` has a small 0.000863 m maximum penetration affecting 0.33% of foot-frame samples. Other clips have zero measured penetration. These findings show that the saved GMR motion is kinematic and does not enforce floor contact. The original per-clip GMR ground offset is fixed over the clip, which can leave feet above or below the model plane as the source motion changes. No original GMR outputs were altered.

## Exclusions and limitations

No sequence was excluded from numerical aggregates. All 18 have finite root, contact-transition, joint-dynamics, COM, joint-limit, and collision-sphere penetration values. The contact masks are heuristic and poor coverage affects six clips. The model's collision spheres are a coarse foot support proxy. There is no measured robot force, physical stability, or true robot ground truth. Camera/vision inference methods have not been run. The results reside in temporary scratch storage and should be copied to persistent research storage before workspace expiry.

## Reproduction in the existing allocation

From `CS-670_FinalProject`:

```bash
srun --jobid=2031577 --nodes=1 --ntasks=1 hostname
srun --jobid=2031577 --nodes=1 --ntasks=1 nvidia-smi
srun --jobid=2031577 --nodes=1 --ntasks=1 ../miniconda3/envs/cs670_eval/bin/python -m pytest -q tests
srun --jobid=2031577 --nodes=1 --ntasks=1 ../miniconda3/envs/gmr/bin/python scripts/evaluate_b0_v2.py --output results/evaluation/b0_v2_3
srun --jobid=2031577 --nodes=1 --ntasks=1 ../miniconda3/envs/cs670_eval/bin/python scripts/plot_b0_v2.py --output results/evaluation/b0_v2_3
srun --jobid=2031577 --nodes=1 --ntasks=1 ../miniconda3/envs/cs670_eval/bin/python scripts/validate_b0_v2.py --output results/evaluation/b0_v2_3
```

The evaluation script skips a completed output with the same implementation hash, and per-clip checkpoints allow recovery after interruption. If inputs or code change, use a new `--output results/evaluation/<new_version>` to preserve validated results. The plotting script can regenerate figures without changing metrics.

## Integrating B1 and B2

For each GVHMR or WHAM output, transform into the same Z-up world frame, map SMPL joint names into B0 order, and retain original EMDB source-frame indices, FPS, and prediction validity. Run the same GMR configuration into G1 `qpos` with recorded success flags. Align by source frame index, use `contacts/{id}.npz` from this directory for both human and robot sliding, and call the shared metrics in `src/gt_baseline/evaluation.py`. Compare predicted G1 joints and roots against **retargeted B0 G1**, reporting that distinction explicitly. Recompute COM and floor penetration from each method's G1 `qpos` through the same MuJoCo model. Report per-clip coverage and invalid predictions; do not fit trajectory scales to predictions or smooth only one method.
