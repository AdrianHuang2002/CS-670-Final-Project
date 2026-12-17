# Beyond Pose Accuracy: does better human reconstruction give better humanoid motion?

CS 670 final project. We turn single-camera videos into motion for the Unitree G1 robot and measure how errors in the
human reconstruction reach the robot. Two reconstruction methods, GVHMR and WHAM, are compared on 18 clips of the
EMDB dataset.

```text
EMDB video ──> GVHMR ──> human motion ──┐
           └─> WHAM ───> human motion ──┼─> GMR ──> Unitree G1 motion ──> metrics
EMDB ground truth ─────> human motion ──┘
```

The robot motion made from the ground truth is called **B0**. It is the reference for the robot metrics: all three
inputs use the same retargeting, so any difference comes from the human reconstruction.

## Run the pipeline

The code that runs the full experiment is on the
[`clean-pipeline`](https://github.com/AdrianHuang2002/CS-670-Final-Project/tree/clean-pipeline) branch:

```bash
git clone --branch clean-pipeline https://github.com/AdrianHuang2002/CS-670-Final-Project.git
cd CS-670-Final-Project
./run.sh help
```

Its README explains the setup, the licensed files you need, and how to run every stage.

## Results

Mean ± SD over 17 clips. P7_55 is left out because WHAM tracked the person in only 175 of its 300 frames. "Lower"
counts the clips where each method had the lower value.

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

GVHMR reconstructs the human more accurately on almost every clip, but on the robot the two methods are close in
joint error and smoothness. Lower human pose error does not always give better robot motion.

## Compute

All runs used the Unity HPC cluster (Slurm) with one GPU, 4 CPU cores and 24–48 GB of memory per job.

| Work | Hardware | Time |
|---|---|---|
| GVHMR and WHAM on 17 clips, with retargeting and evaluation | 1 NVIDIA A16 (16 GB), AMD EPYC 9354 | about 4 GPU hours over 3 jobs; 10–15 minutes per clip |
| GVHMR and WHAM on the P1_13 pilot clip | 1 NVIDIA V100 (16 GB) | 5.5 minutes |
| Environment checks; DPVO rebuild for the A16 | 1 V100; 1 A16 | 18 minutes; 5 minutes |
| Ground truth, retargeting and metrics alone | CPU only, 1–4 cores | under a minute per clip |

GPU memory was never the limit: both methods fit on a 16 GB card. Most of the time goes to the two reconstruction
models; retargeting and evaluation need no GPU.

## What is on this branch

This branch holds the earlier ground-truth (B0) baseline study, which built and checked the reference used above:

- [B0 setup and reproduction](README_GT_BASELINE.md) and [environment notes](cs670_setup/README_SETUP.md)
- [B0 evaluation on the 18 clips](results/evaluation/b0_v2_4/EVALUATION_REPORT.md)
- [Validation on 5 held-out clips](results/evaluation/b0_holdout_v1/VALIDATION_REPORT.md)
- [B0 figures](results/evaluation/b0_final_figures/README.md)
- Code in `src/gt_baseline/` and `scripts/`, settings in `configs/`

## Credits

This project builds on [GVHMR](https://github.com/zju3dv/GVHMR), [WHAM](https://github.com/yohanshin/WHAM),
[GMR](https://github.com/YanjieZe/GMR), [EMDB](https://eth-ait.github.io/emdb/), SMPL and SMPL-X. Each has its own
license. Data, model weights and body models are not included.
