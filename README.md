# CS 670: EMDB ground-truth retargeting baseline

This project evaluates EMDB ground-truth SMPL motion and its GMR retargeting
to Unitree G1. The B0 protocol is frozen in
[`configs/b0_protocol_frozen.yaml`](configs/b0_protocol_frozen.yaml).

- [Pipeline setup and reproduction](README_GT_BASELINE.md)
- [B0 environment setup and tested versions](cs670_setup/README_SETUP.md)
- [Original 18-sequence B0 evaluation](results/evaluation/b0_v2_4/EVALUATION_REPORT.md)
- [Five-sequence holdout validation](results/evaluation/b0_holdout_v1/VALIDATION_REPORT.md)
- [Consolidated figure guide](results/evaluation/b0_final_figures/README.md)
- [Synchronized video guide](results/evaluation/b0_final_figures/videos/README.md)
- [Cleanup audit](results/evaluation/B0_CLEANUP_AUDIT.md) and [historical archive index](archive/b0_development/ARCHIVE_MANIFEST.md)

## Reproduction map

| Location | Purpose |
| --- | --- |
| `configs/b0_protocol_frozen.yaml` | Authoritative B0 definitions, thresholds, model references, and hashes. |
| `configs/gt_sequences.yaml` | Original 18 EMDB windows. |
| `configs/gt_holdout_sequences.yaml` | Five previously unseen validation windows. |
| `src/gt_baseline/` and `scripts/` | SMPL reconstruction, GMR evaluation, diagnostics, and validators. |
| `outputs/gt_human/`, `outputs/gt_g1/` | Local original motion NPZs, excluded from Git. |
| `results/evaluation/b0_v2_3/` | Frozen contact masks, diagnostics, and original provenance. |
| `results/evaluation/b0_v2_4/` | Canonical original 18-sequence metrics and analysis. |
| `results/evaluation/b0_holdout_v1/` | Isolated holdout outputs, metrics, and provenance. |
| `results/evaluation/b0_final_figures/` | Consolidated figures and synchronized video metadata; media stays local. |

Use the existing `cs670_eval` environment for SMPL reconstruction, numerical
tests, and static figures. Use `gmr` for GMR retargeting and MuJoCo video
rendering. The setup procedure and observed package versions are in
[`cs670_setup/README_SETUP.md`](cs670_setup/README_SETUP.md). The official
licensed SMPL v1.1 models belong under
`assets/body_models/smpl/SMPL_python_v.1.1.0/smpl/models/`; GMR's IK config
and G1 XML are referenced from the adjacent `../GMR` repository by the frozen
protocol. EMDB is read from adjacent `../EMDB`. Neither external repository
should be edited for B0 reproduction.

From the project root, validate the existing outputs before any regeneration:

```bash
../miniconda3/envs/cs670_eval/bin/python cs670_setup/check_b0_environment.py --env eval
../miniconda3/envs/gmr/bin/python cs670_setup/check_b0_environment.py --env gmr
../miniconda3/envs/cs670_eval/bin/python -m pytest -q tests
```

For full provenance, geometry, figures, and videos, use a current Slurm
allocation. Replace `<jobid>` with its actual ID; do not reuse IDs printed in
old execution reports:

```bash
srun --jobid=<jobid> --nodes=1 --ntasks=1 ../miniconda3/envs/cs670_eval/bin/python scripts/validate_b0_v2.py
srun --jobid=<jobid> --nodes=1 --ntasks=1 ../miniconda3/envs/gmr/bin/python scripts/validate_b0_v2_4.py
srun --jobid=<jobid> --nodes=1 --ntasks=1 ../miniconda3/envs/gmr/bin/python scripts/validate_b0_holdout.py
srun --jobid=<jobid> --nodes=1 --ntasks=1 ../miniconda3/envs/cs670_eval/bin/python scripts/validate_b0_final_figures.py
srun --jobid=<jobid> --nodes=1 --ntasks=1 env MUJOCO_GL=egl ../miniconda3/envs/gmr/bin/python scripts/validate_b0_sync_videos.py
```

To regenerate B0 numerical results from licensed assets, follow the exact
stage and output commands in the [original evaluation report](results/evaluation/b0_v2_4/EVALUATION_REPORT.md)
and [holdout validation report](results/evaluation/b0_holdout_v1/VALIDATION_REPORT.md),
using a **new output directory** to preserve frozen results. The human stage
runs `scripts/run_gt_baseline.py` under `cs670_eval`; GMR metrics run
`scripts/evaluate_b0_v2.py` under `gmr`. Figure and video regeneration commands
are in their guides linked above. Expensive reconstruction, retargeting,
rendering, and bulk validation must run through Slurm rather than on the login
node.

The frozen convention subtracts a clip-wide ground offset after GMR scales
the root by 0.9. This causes an origin-dependent vertical bias; `P8_67` has a
documented 0.353 m maximum floor penetration. This is a retained B0 result,
not a corrected motion. Contact masks are heuristic, and kinematic G1 playback
does not establish physical stability. See
[`METRIC_DEFINITIONS.md`](results/evaluation/b0_v2_4/METRIC_DEFINITIONS.md)
for formulas, units, and aggregation.

Historical `b0_v2`, `b0_v2_1`, and `b0_v2_2` records are archived **in place**
because reports and provenance refer to their paths. The archive index lists
them and records all cleanup decisions. The annotated `b0-frozen-v1` tag
identifies the validated code and small numerical records; large local
artifacts must be backed up separately to persistent research storage.

The repository keeps source code, configuration, tests, reports, and small
numerical/provenance tables. Licensed SMPL models, selected EMDB annotation
copies, motion NPZs, rendered media, and Slurm logs remain in the local
workspace and are excluded from Git. They are not deleted by this policy.
Obtain EMDB and SMPL through their respective licenses before reproducing
the pipeline. Keep the adjacent `EMDB` and `GMR` repositories read-only.

Run substantial processing through Slurm. This project currently resides in
temporary scratch storage; copy important local artifacts to persistent
research storage before that workspace expires.
