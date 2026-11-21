# EMDB ground-truth baseline

The environment setup for frozen B0 protocol v1, including the versions
observed in `cs670_eval` and `gmr`, is documented in
[`cs670_setup/README_SETUP.md`](cs670_setup/README_SETUP.md). Run its
read-only checker before reproducing results; the setup script installs
packages and is only for creating or repairing `cs670_eval`.

The finalized B0 evaluation and visualization is in
`results/evaluation/b0_v2_4/`. It inherits the validated numerical metrics and
canonical contacts from `b0_v2_3` unchanged. Read its `EVALUATION_REPORT.md`
for results and reproduction commands and `METRIC_DEFINITIONS.md` for formulas,
units, contact policy, aggregation, and the B1/B2 comparison interface. The
original baseline outputs and CSVs described below are preserved for comparison.

Final B0 pipeline validation on five unseen EMDB clips is documented in
`results/evaluation/b0_holdout_v1/VALIDATION_REPORT.md`. The protocol is frozen
in `configs/b0_protocol_frozen.yaml`. The known GMR ground-offset scaling
inconsistency is retained and documented for B0 comparability; any future
correction requires a new protocol version.

The pipeline reads trusted EMDB SMPL annotations, reconstructs official SMPL
joints, computes human motion statistics, and passes named global joint targets
to GMR's existing `smplx_to_g1.json` solver configuration. It does not run
GVHMR or WHAM. The GMR source and EMDB dataset are read only.

## Current validation

The licensed SMPL v1.1 male, female, and neutral models are present under
`assets/body_models/smpl/SMPL_python_v.1.1.0/smpl/models`. The files use the
official legacy `basicmodel_*_lbs_10_207_0_v1.1.0.pkl` names and store one array
with a `chumpy.Ch` wrapper. The loader converts that wrapper to NumPy without
installing or executing chumpy. SMPL-X files are not used as SMPL substitutes.

The complete manifest was run on Slurm node `ials-gpu010` in allocation
1810230. Validation results:

- 18 human SMPL GT NPZ files and 18 G1 retargeted GT NPZ files.
- 5,302 selected source frames at a verified 30 FPS; `P1_12` contributes its
  202-frame walking-only segment and every other clip contributes 300 frames.
- 5,302 successful GMR frames, with finite values and normalized quaternions.
- Zero G1 joint-limit violations and no root-target residual above 0.10 m.
- 18 rows in each metric CSV and 36 generated figures.
- Seven unit tests pass. Full validation output is in
  `results/logs/validate_final_1810230.out`.

## Commands

From `CS-670_FinalProject`:

```bash
../miniconda3/envs/cs670_eval/bin/python scripts/inspect_emdb.py --sequence P0_09
../miniconda3/envs/cs670_eval/bin/python scripts/run_gt_baseline.py --stage inventory --sequence P0_09
../miniconda3/envs/cs670_eval/bin/python scripts/run_gt_baseline.py --stage human --sequence P0_09 --max-seconds 10 --smpl-model-dir /path/to/licensed/smpl
../miniconda3/envs/gmr/bin/python scripts/run_gmr_gt.py --sequence P0_09 --max-seconds 10
../miniconda3/envs/cs670_eval/bin/python scripts/plot_gt_results.py --sequence P0_09
../miniconda3/envs/cs670_eval/bin/python scripts/run_gt_baseline.py --stage all --sequence P0_09 --smpl-model-dir /path/to/licensed/smpl
../miniconda3/envs/cs670_eval/bin/python scripts/validate_gt_outputs.py
../miniconda3/envs/cs670_eval/bin/python -m pytest -q tests
```

For the full single-clip run, request a CPU compute node:

```bash
srun --partition=cpu --cpus-per-task=2 --mem=8G --time=00:30:00 \
  ../miniconda3/envs/cs670_eval/bin/python scripts/run_gt_baseline.py \
  --stage all --sequence P0_09 --smpl-model-dir /path/to/licensed/smpl
```

Batch selection: replace `--sequence P0_09` with
`--manifest configs/gt_sequences.yaml`. Its `P1_12` entry specifies source
frames `[13, 215)` for the walking-only segment, which is 6.73 seconds and
therefore shorter than the normal 8–12 second window target. Other entries
select the first 10 seconds of the longest contiguous valid run. Use Slurm for
batch reconstruction and retargeting; the login node is suitable only for the
inventory and short diagnostic checks. The batch script uses the available
Unity `cpu` partition with an 18-element job array:

```bash
export CS670_SMPL_MODEL_DIR=/path/to/licensed/smpl
sbatch scripts/gt_baseline_batch.sbatch
```

The generated output and this project are on temporary scratch storage. Copy
important outputs to persistent `/work` storage before the scratch allocation
expires. No package installation or model download is performed.

The human stage runs in `cs670_eval`; the GMR stage runs in `gmr`. The latter
environment lacks PyYAML, so its manifest reader supports the simple list and
`id`/`start`/`stop` form used by the provided YAML. `--overwrite` forces regeneration. Existing
NPZ artifacts with matching source path, FPS, and frame indices are skipped.
The human stage automatically writes a plot when matplotlib is installed;
`plot_gt_results.py` adds the G1 plot after retargeting.

## Outputs and conventions

- `outputs/emdb_inventory.csv`: source IDs, paths, frame counts, valid counts,
  FPS provenance, gender, and EMDB split flags.
- `outputs/gt_human/{id}.npz`: original source frame indices and timestamps,
  SMPL root translation and joints in meters, global quaternions in `wxyz`, source coordinates,
  source root pose/translation, heuristic stance, and camera calibration.
- `results/metrics/gt_human_per_clip.csv`: root path/speed/acceleration, joint
  acceleration, stance sliding and durations, flight fraction, and valid fraction.
- `outputs/gt_g1/{id}.npz`: G1 `qpos`, root translation and `wxyz` orientation,
  named joint angles, foot FK positions, source frame indices, GMR config hash,
  success mask, model joint limits, IK errors, and root-target residuals.
- `results/metrics/gt_robot_per_clip.csv`: robot root, joint jerk, stance foot
  sliding, joint limit, and retargeting success metrics.
- `results/figures/{id}_human_gt.png` and `{id}_g1_gt.png`: trajectory and
  contact plots after their respective stages.

EMDB SMPL motion is treated as right-handed, meters, Y-up. The adapter applies
a fixed +90 degree X rotation to obtain a right-handed, Z-up GMR frame. Use
`--source-up z` only if an independently verified sequence has Z-up input.
Human root metrics use the transformed original SMPL `trans` array; joint
metrics use the official reconstructed SMPL joint positions.
The GMR run uses a single 5th-percentile foot-height offset per clip to place
the source foot floor at Z=0; its configured limb scaling and orientation
offsets are left unchanged. The adapter translates all reconstructed joints
by one per-frame pelvis offset so the pelvis target exactly matches the
original SMPL root translation, preserving relative joint geometry. The
original SMPL poses and translations are kept
in the human artifact. All 14 joints requested by GMR's G1 config are mapped
by name from the 24 SMPL joints; the remaining joints are listed in the G1
artifact. The floating G1 root is initialized at the first transformed pelvis
target because EMDB world origins may be far from MuJoCo's default origin.
Frames with more than 0.10 m root-target residual are marked as retargeting
failures. SMPL body shape is never relabeled as SMPL-X.

Stance is a **heuristic**, not an official EMDB contact annotation. Within each
contiguous valid run, slow foot samples form a local terrain-height envelope;
a foot is in stance when it is within 0.08 m of that envelope and its 3D speed
is at most 0.30 m/s. The local envelope follows slopes without following both
feet upward during a jump. Both thresholds are configurable. A frame with
neither foot in stance is flight. Derivatives and path lengths are
computed only within contiguous valid frame runs. Robot sliding reuses the
human GT stance mask. Failed GMR frames are excluded from robot derivatives
and reported as failures; they are never assigned zero metric values.

Future comparison functions in `src/gt_baseline/metrics.py` return
pelvis-relative MPJPE and root trajectory error after **one translation
alignment at the first frame**. No per-frame alignment or scale fitting is
performed, preserving root drift. G1 joint differences wrap revolute angles;
quaternion geodesic error is available separately. No GT-versus-GT values are
recorded as experimental results.
