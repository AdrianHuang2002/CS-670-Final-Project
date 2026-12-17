# Beyond Pose Accuracy: does better human reconstruction give better humanoid motion?

This project turns single-camera videos into motion for the Unitree G1 robot and measures how errors in the
human reconstruction reach the robot. It compares two reconstruction methods, GVHMR and WHAM, on the EMDB dataset.

```text
EMDB video ──> GVHMR ──> human motion ──┐
           └─> WHAM ───> human motion ──┼─> GMR ──> Unitree G1 motion ──> metrics
EMDB ground truth ─────> human motion ──┘
```

The robot motion made from the ground truth is called **B0**. It is the reference for the robot metrics: all three
inputs use the same retargeting, so any difference comes from the human reconstruction.

Data, model weights, body models and results are not included.

## Run it

After the setup below:

```bash
./run.sh test          # unit tests; no data or GPU needed
./run.sh all P0_00     # one clip, as a first check
./run.sh all           # all 18 clips
```

Finished outputs are skipped, so you can start an interrupted run again with the same command. You can also run one
stage at a time:

| Stage | What it does | Needs |
|---|---|---|
| `./run.sh prepare` | Extracts ground-truth motion and encodes the RGB clips | CPU |
| `./run.sh infer` | Runs the official GVHMR and WHAM demos | NVIDIA GPU |
| `./run.sh adapt` | Converts both outputs to the same 22 joints, with Z up | CPU |
| `./run.sh retarget` | Retargets B0, GVHMR and WHAM to the G1 with GMR | CPU |
| `./run.sh evaluate` | Computes the metrics and averages | CPU |

Add clip names to select clips, for example `./run.sh retarget P0_00 P1_12`. Use `OVERWRITE=1 ./run.sh STAGE` to
repeat finished work. After repeating a stage, repeat the later ones too.

On a Slurm cluster, run the pipeline inside a job, not on a login node. For example, with your own partition name:

```bash
srun --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=06:00:00 ./run.sh all
```

Our runs used one NVIDIA A16 with these resources and took roughly 10 to 15 minutes per clip.

### Output

Everything is written to `outputs/`:

```text
outputs/summary.csv                     averages over clips, and how often each method is better
outputs/per_sequence.csv                all metrics for each clip and method
outputs/{b0,gvhmr,wham}/human/*.npz     human joints, rotations and root path
outputs/{b0,gvhmr,wham}/robot/*.npz     G1 joint angles, root path and foot positions
outputs/{gvhmr,wham}/native/            unchanged output of the official demos
```

### Expected results

Our run gave the numbers below: the mean ± SD over 17 clips. P7_55 is left out because WHAM tracked the person in only
175 of its 300 frames. "Lower" counts the clips where each method had the lower value. A new run should come close
to these values, but it may not match them exactly (see Limits).

| Metric | GVHMR | WHAM | B0 | Lower: GVHMR–WHAM |
|---|---|---|---|---|
| Human MPJPE (mm) | 64.1 ± 15.7 | 87.0 ± 26.8 | – | 15–2 |
| Human root error (m) | 0.418 ± 0.315 | 0.670 ± 0.663 | – | 15–2 |
| Human root velocity error (m/s) | 0.320 ± 0.112 | 0.523 ± 0.368 | – | 16–1 |
| Human joint acceleration error (m/s²) | 5.44 ± 2.28 | 7.66 ± 3.33 | – | 17–0 |
| Human foot sliding (m/s) | 0.035 ± 0.021 | 0.109 ± 0.038 | 0.099 ± 0.024 | 17–0 |
| Robot root error vs. B0 (m) | 0.377 ± 0.282 | 0.605 ± 0.594 | – | 15–2 |
| Robot joint error vs. B0 (rad) | 0.141 ± 0.036 | 0.138 ± 0.038 | – | 7–10 |
| Robot joint acceleration (rad/s²) | 15.77 ± 7.94 | 15.23 ± 7.08 | 14.17 ± 5.77 | 7–10 |
| Robot joint jerk (rad/s³) | 301 ± 179 | 295 ± 150 | 237 ± 103 | 10–7 |
| Robot foot sliding (m/s) | 0.042 ± 0.018 | 0.100 ± 0.036 | 0.092 ± 0.022 | 17–0 |

No method produced joint-limit violations. GVHMR reconstructs the human more accurately on almost every clip, but on
the robot the two methods are close in joint error and smoothness.

## Setup

You need Linux, Conda, Git, about 6 GB for the model weights, more for the environments and EMDB, and an NVIDIA GPU.
The tested GPUs are the V100 and A16.

**1. Get the code and environments.** GVHMR, WHAM and GMR are fetched at fixed commits. GMR goes next to this
repository.

```bash
environment/setup.sh repos
environment/setup.sh eval
environment/setup.sh gmr
environment/setup.sh gvhmr
environment/setup.sh wham     # compiles CUDA code for DPVO; run it on a GPU machine
```

WHAM needs DPVO for camera motion. If your GPU is not a V100, A16, A40 or RTX 30 card, set `TORCH_CUDA_ARCH_LIST`
before the last command. The script loads the compiler, CUDA and FFmpeg modules of the Unity cluster if a `module`
command exists. Elsewhere, install GCC 9.4, FFmpeg, and CUDA 12.1 (GVHMR) or 11.8 (WHAM) yourself. If your cluster
uses other module names, change them in `environment/setup.sh` and set `GVHMR_MODULES` and `WHAM_MODULES` for
`run.sh`.

**2. Download the licensed files.** Each site requires registration, and the files must not be shared.

| Files | Source | Default location |
|---|---|---|
| EMDB | [eth-ait.github.io/emdb](https://eth-ait.github.io/emdb/) | `../EMDB/P0`, `../EMDB/P1`, ... |
| SMPL for Python, version 1.1.0 | [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de/) | `assets/body_models/smpl/` |
| SMPL-X, version 1.0 (`.npz`) | [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/) | `../GMR/assets/body_models/smplx/` |

**3. Download the weights and check everything.**

```bash
environment/setup.sh weights
environment/setup.sh check
```

Google Drive sometimes refuses WHAM downloads because of its quota. If so, try again later.

To use other locations, set `EMDB_DIR`, `GMR_DIR`, `GVHMR_DIR`, `WHAM_DIR`, `SMPL_DIR` or `OUTPUT_DIR`. Conda is
looked for in `../miniconda3` and then on your `PATH`; `CONDA_ROOT` overrides this.

## How the comparison works

- **Clips.** `configs/sequences.txt` lists 18 clips from 10 people: 5,302 frames at 30 FPS. Edit it to use others.
- **Input.** Both methods see only the RGB clip and use their released weights and default settings.
- **No corrections.** Predictions are not smoothed, rescaled or filled in. Frames without a prediction stay missing.
- **Same frames.** Both methods are scored on the frames where both have a valid human and robot. A clip with less
  than 90% shared frames is reported but left out of the averages.
- **Alignment.** Each method has its own world axes. One rotation about the vertical axis, taken from the human at the
  first shared frame, is applied to both the human and the robot. Root paths start at the same point.
- **Averages.** Every clip has equal weight. The spread is the population standard deviation.

| Metric | Meaning |
|---|---|
| MPJPE | Mean distance between predicted and true joints, with pelvises aligned |
| Root error | RMS distance between the root paths |
| Root velocity error, acceleration error | RMS differences in root velocity and joint acceleration |
| Joint error | Mean absolute difference from the B0 joint angles |
| Joint acceleration, jerk | RMS values; lower means smoother |
| Foot sliding | Mean horizontal foot speed while the true foot is on the ground |
| Joint-limit violations | Share of joint samples outside the G1's limits |

### Limits

- B0 is retargeted motion, not a recording of a real robot. Its own errors are part of the reference.
- Foot contacts come from a rule (slow and near the ground), not from sensors.
- This is motion retargeting only. There is no physics simulation or balance control.
- Video encoding and GPU inference can differ slightly between machines, so new results may not match old ones exactly.

## Code

```text
run.sh                       runs the stages
configs/sequences.txt        clips and frame ranges
environment/setup.sh         setup; package versions and checksums are next to it
src/motion_eval/
  ground_truth.py            EMDB motion, foot contacts and video
  inference.py               GVHMR and WHAM, and conversion of their output
  body_model.py              SMPL and SMPL-X joints
  retarget.py                GMR to the Unitree G1
  evaluate.py, metrics.py    comparison and metrics
tests/                       unit tests on synthetic data
```

## Credits

This project builds on [GVHMR](https://github.com/zju3dv/GVHMR), [WHAM](https://github.com/yohanshin/WHAM),
[GMR](https://github.com/YanjieZe/GMR), [EMDB](https://eth-ait.github.io/emdb/), SMPL and SMPL-X. Each has its own
license, which also covers the files you download.
