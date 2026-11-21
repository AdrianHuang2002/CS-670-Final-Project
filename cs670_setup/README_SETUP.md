# B0 setup: frozen protocol v1

This is the setup used for `b0_gt_gmr_g1_frozen_v1` in
[`configs/b0_protocol_frozen.yaml`](../configs/b0_protocol_frozen.yaml). B0
uses two separate Conda environments: `cs670_eval` for EMDB inspection,
SMPL reconstruction, human metrics, plotting, and FFmpeg; and the existing
`gmr` environment for Unitree G1 retargeting and MuJoCo playback. GVHMR and
WHAM are outside this setup.

## Observed environment versions

These versions were read from the working environments on 2026-11-21. They
describe the validated installation; `requirements-core.txt` provides
compatible bounds for a fresh `cs670_eval` setup, not a byte-for-byte lock.

| Component | `cs670_eval` | `gmr` |
| --- | --- | --- |
| Python | 3.10.22 | 3.10.21 |
| PyTorch | 2.3.1+cpu | 2.13.0 |
| NumPy | 1.26.4 | 2.2.6 |
| SciPy | 1.14.1 | 1.15.3 |
| SMPL-X Python package | 0.1.28 | 0.1.28 |
| OpenCV | headless 4.10.0.84 | 5.0.0.93 |
| MuJoCo | not installed | 3.12.0 |
| Pillow | 12.3.0 | 12.3.0 |
| FFmpeg | 9.0.2 | use the `cs670_eval` binary |

The adjacent GMR checkout was at revision
`fc171c87e6cdf4a9dd2ecb98279d3c400d881eee`. EMDB is supplied as a
local dataset and was not a Git checkout. Neither repository is modified by
the B0 setup.

## Verify the existing installation

From the project root, run the checker with each environment's Python. The
checker reads versions and local paths; it does not install packages or
rewrite artifacts.

```bash
../miniconda3/envs/cs670_eval/bin/python cs670_setup/check_b0_environment.py --env eval
../miniconda3/envs/gmr/bin/python cs670_setup/check_b0_environment.py --env gmr
```

The project expects `../EMDB` and `../GMR`, licensed SMPL v1.1 model files
under `assets/body_models/smpl/SMPL_python_v.1.1.0/smpl/models`, and the
GMR G1 XML/config paths named by the frozen protocol. Licensed model files,
EMDB annotations, and generated motion/video artifacts are intentionally
excluded from Git; restore them through their respective authorized sources.

## Create `cs670_eval` only if needed

`setup_cs670_env.sh` **installs or updates packages**. Run it deliberately
only when creating or repairing `cs670_eval`; do not run it as a verification
step. It leaves `gmr` unchanged.

```bash
bash cs670_setup/setup_cs670_env.sh
```

The script uses `cs670_setup/requirements-core.txt`, creates a Python 3.10
Conda environment with FFmpeg, installs CPU PyTorch 2.3.1, and installs the
evaluation dependencies. It requires outbound package access. Use a Slurm
compute allocation for substantial installation/build work on Unity. The
existing `gmr` environment is a separate prerequisite; this project does
not reinstall or update it.

For a lightweight EMDB inventory check, use the script at its actual path:

```bash
../miniconda3/envs/cs670_eval/bin/python cs670_setup/emdb_inventory.py \
  --root ../EMDB --selected-only
```

For the pipeline and frozen result validation, see
[`README_GT_BASELINE.md`](../README_GT_BASELINE.md) and the B0 evaluation
reports. Run SMPL reconstruction, GMR retargeting, batch plots, and video
rendering on a Slurm compute node. Set `MUJOCO_GL=egl` for headless G1 video
rendering.
