# Final B0 pipeline validation on unseen EMDB sequences

## Decision

The B0 protocol is frozen in `configs/b0_protocol_frozen.yaml` after validation on the original 18 clips and five previously unused clips. The configuration pins the metric interface and implementation files, manifests, SMPL models, GMR config, and robot XML by SHA-256; the final hash check passed. This is a reproducible **evaluation reference**, not a claim that every retargeted G1 motion is physically feasible. The original 18 motion NPZs, CSVs, contact annotations, and evaluation outputs were preserved; their input hashes match `b0_v2_3/provenance.json`.

The identified ground-reference inconsistency is **explicitly documented and retained** for B0 comparability. The pipeline estimates one clip-wide foot-floor offset before GMR scales the root by 0.9, then GMR subtracts that unscaled offset. Its origin-dependent vertical bias is `(1−0.9) × source_ground_offset`. Synthetic translation-invariance tests verify that a scale-consistent offset would be invariant to global height shifts and that the frozen convention has the predicted bias. `P8_67` in the original set remains a known floor-penetration quality failure; the separate `b0_v2_4` analysis attributes most of it to this offset order, with residual pose/floor effects. No original motion was corrected or rerun.

## Holdout selection and execution

The five clips were selected from EMDB IDs absent from `configs/gt_sequences.yaml` and the original output directories. All use the first 300 frames of a contiguous valid run at 30 FPS, the same 10-second policy and thresholds as the original B0. The `P3_31` source video was inspected before selection: its window contains climbing into a seated pose rather than a squat, so it is labeled accordingly.

| ID | Motion in selected window | Frames | GMR success | Corrected root RMSE | Human/G1 stance sliding | Heuristic flight | Joint jerk RMS | Floor penetration |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P2_24 | Long walking | 300 | 300 | 0.022 m | 0.082 / 0.087 m/s | 0.060 | 141.3 rad/s³ | 0 m |
| P5_41 | Indoor jogging/workout | 300 | 300 | 0.008 m | 0.098 / 0.090 m/s | 0.087 | 109.0 rad/s³ | 0 m |
| P5_40 | Circular walking | 300 | 300 | 0.009 m | 0.098 / 0.090 m/s | 0.177 | 185.2 rad/s³ | 0 m |
| P3_31 | Climbing/seated transition | 300 | 300 | 0.033 m | 0.133 / 0.119 m/s | 0.370 | 170.6 rad/s³ | 0 m |
| P9_72 | Outdoor jumping | 300 | 300 | 0.006 m | 0.105 / 0.094 m/s | 0.420 | 204.9 rad/s³ | 0 m |

The corrected root RMSE uses the fixed verified GMR scale of 0.9, with one origin alignment; it does not fit an extra scale. Zero measured penetration means the model's four spherical support geoms did not cross its Z=0 plane. It does **not** prove stance contact, dynamic stability, or physical validity. Heuristic flight includes real airborne motion in jumping and may miss contacts in other activities.

## Numerical validation

- Five official SMPL GT reconstructions and five Unitree G1 GMR retargetings completed in the isolated `outputs/` directory. Human and robot stages wrote isolated legacy metric CSVs and figures under `metrics/legacy/` and `figures/legacy/`.
- The same B0 v2 evaluator generated `analysis/metrics/`, canonical GT-derived contacts, COM/foot FK diagnostics, root comparisons, joint dynamics, aggregate statistics, and four diagnostic plots per clip. No per-clip tuning or smoothing was used.
- All 1,500 selected frames are valid and aligned at 30 FPS; all 1,500 GMR frames succeeded. Joint-limit violations are zero. Quaternions are normalized and all required motion/metric values are finite.
- The independent validator recomputed root RMSE and velocity error, horizontal stance sliding and its sample counts, joint acceleration and jerk with 30 FPS scaling, joint limits, physical mass-weighted COM FK, and foot collision-sphere support heights against the saved model. All checks matched. All SMPL joint positions and sampled global quaternions matched the fixed Y-up to Z-up rotation. The GMR root targets matched `0.9 × human_root − source_ground_offset`.
- All 18 original human and robot NPZ hashes still match their validated provenance. Restarting the five-clip pipeline skipped all ten validated motion NPZs. The final regression suite passed **14/14 tests**, including constant-motion derivatives, invalid-frame gaps, angular wrapping, contact edge cases, physical COM/penetration, and ground-reference translation invariance.

The holdout therefore demonstrates that the frozen implementation executes across walking, jogging, turning, seated/climbing, and jumping motions without a new implementation failure. It does not eliminate the previously documented `P8_67` floor-reference problem or establish physical feasibility of GMR output. There were no excluded holdout sequences.

## Files and reproduction

The manifest is `configs/gt_holdout_sequences.yaml`; the frozen protocol is `configs/b0_protocol_frozen.yaml`. The detailed B0 metric formulas are in `results/evaluation/b0_v2_4/METRIC_DEFINITIONS.md`. Output hashes, source revisions, model paths, and evaluation parameters are recorded in `analysis/provenance.json` and `analysis/evaluation_config.yaml`. Stage, test, restart, and validation logs are in `logs/`.

From `CS-670_FinalProject`, while allocation `2031577` remains active:

```bash
srun --jobid=2031577 --nodes=1 --ntasks=1 ../miniconda3/envs/cs670_eval/bin/python -m pytest -q tests
srun --jobid=2031577 --nodes=1 --ntasks=1 ../miniconda3/envs/cs670_eval/bin/python scripts/run_gt_baseline.py --stage all --manifest configs/gt_holdout_sequences.yaml --smpl-model-dir assets/body_models/smpl --output-dir results/evaluation/b0_holdout_v1/outputs --metrics-dir results/evaluation/b0_holdout_v1/metrics/legacy --figures-dir results/evaluation/b0_holdout_v1/figures/legacy
srun --jobid=2031577 --nodes=1 --ntasks=1 ../miniconda3/envs/gmr/bin/python scripts/evaluate_b0_v2.py --manifest configs/gt_holdout_sequences.yaml --input-dir results/evaluation/b0_holdout_v1/outputs --output results/evaluation/b0_holdout_v1/analysis
srun --jobid=2031577 --nodes=1 --ntasks=1 ../miniconda3/envs/cs670_eval/bin/python scripts/plot_b0_v2.py --output results/evaluation/b0_holdout_v1/analysis
srun --jobid=2031577 --nodes=1 --ntasks=1 ../miniconda3/envs/gmr/bin/python scripts/validate_b0_holdout.py
```

For any future change to the ground-offset convention, contact detector, model, or metric formula, create a new protocol version and rerun both B0 and future-method comparisons under that version. B1/GVHMR and B2/WHAM were not run.
