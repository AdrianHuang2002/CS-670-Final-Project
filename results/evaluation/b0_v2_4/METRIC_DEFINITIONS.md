# B0 evaluation metric definitions

Version `b0_v2_4` inherits the numerical definitions and per-clip metrics below
byte-for-byte from `b0_v2_3`. It adds contact-threshold sensitivity, vertical
ground-reference analysis, and figures. No canonical contact mask or motion
sample was changed. `provenance.json` records hashes of the inherited files.

For the sensitivity audit, the existing `slow_foot_local_terrain_v1` detector
is rerun independently at 3D foot-speed thresholds 0.3, 0.5, 0.7, and 1.0 m/s,
holding the height threshold at 0.08 m. The local ground envelope is recomputed
at each threshold because its slow-foot anchors depend on that threshold.
Coverage, contact-bout duration, transition counts, and human/G1 sliding use
the same definitions below. These masks are diagnostics only; the 0.3 m/s
canonical NPZs remain unchanged.

Ground-reference analysis compares the saved GMR target
`s × human_root_z − source_ground_offset` with a scale-consistent-offset target
`s × human_root_z − s × source_ground_offset`, where `s=0.9`.
The diagnostic translation is `(1−s) × source_ground_offset`. Penetration after
this translation is explicitly a counterfactual geometry calculation, not a
new retargeted motion or corrected B0 metric.

In Figure C, robot support **height** comes from the lowest active foot
collision sphere, while robot horizontal foot **velocity** and stance sliding
use the saved `foot_positions_m` toe-link FK positions, matching the unchanged
`b0_v2_3` sliding metric. Human heights and velocities use the SMPL foot joints.

This evaluation uses the saved EMDB GT SMPL and GMR Unitree G1 motions. B0 is a **retargeted reference**, not captured robot ground truth. B1 and B2 should use the same source frame indices, 30 FPS, Z-up right-handed coordinates, meter positions, radian angles, and canonical GT contact masks in `contacts/`.

## Frame and validity rules

- All 18 clips use 30 FPS. There are 5,302 paired frames. `P1_12` uses source frames 13–214 (202 frames); all other clips use 300 source frames.
- Human `validity` and GMR `success` are intersected for robot comparisons. Derivatives and stance transitions never cross invalid or missing source-frame gaps.
- Contact masks are copied exactly from the original human GT NPZs and paired by source frame index. They are **heuristic GT-derived contacts**, not official EMDB contact annotations.
- No smoothing, per-frame alignment, or trajectory scale fitting is applied.

## Root trajectory

Let `p_t` be G1 root, `h_t` be SMPL root, and `s=0.9` be the effective GMR pelvis scale. GMR's `smplx_to_g1.json` sets pelvis scale to 0.9. The pipeline did not pass `actual_human_height`, so GMR's height multiplier (`actual_human_height / human_height_assumption`) is 1.0. GMR scales the pelvis position, adds the configured pelvis position offset (zero here), then subtracts one clip-wide vertical ground offset. The ground offset changes the origin in Z and does not change path scale. Each clip's saved `gmr_root_target_m` was checked against this formula to within `1e-5 m`. The observed path-length ratio is an outcome, not the scale estimate.

For each contiguous valid run, align origins once at its first frame: `p'_t=p_t-p_0`, `h'_t=h_t-h_0`. Raw displacement error is `e_t=p'_t-h'_t`; scale-corrected error is `e^s_t=p'_t-s h'_t`. Root RMSE is `sqrt(mean_t ||e_t||²)` in meters; the scale-corrected version uses `e^s`. Endpoint error is `||e_last||`, and horizontal endpoint error uses XY only. Velocity error is `mean_t ||v_p-v_h||`; velocity RMSE is `sqrt(mean_t ||v_p-v_h||²)`; scale-corrected velocity RMSE uses `v_p-s v_h`. Values are in m/s. All means exclude nonfinite samples. This does not use independently fitted scales.

## Contact and foot sliding

The original contact detector uses SMPL left/right `left_foot` and `right_foot` joints after Y-up to Z-up conversion. Within a valid run, slow-foot samples (3D speed ≤ 0.30 m/s) anchor a local low terrain envelope over ±0.5 s. A foot is marked in contact when its joint height is within 0.08 m of that envelope and its 3D speed is ≤ 0.30 m/s. The envelope and thresholds are recorded per clip in the canonical NPZs. This is a proxy at the SMPL foot joint; it has no shoe/sole orientation correction.

Sliding is the **mean horizontal XY foot speed** over frame pairs for which the same foot is in GT contact at both adjacent source frames and both frames are valid. The foot speed for a pair is `FPS × ||foot_xy[t+1] - foot_xy[t]||`. Human and G1 sliding use exactly the same GT contact mask. If no valid contact transition exists, sliding is `NaN`/unavailable, never zero. Contact CSV reports each foot's contact fraction, single/double support, flight, stance frames/transitions, bout count, and mean/median/max bout duration in seconds. Foot contact fractions count feet independently and can sum above 1.

## Joint dynamics

Each of the 29 G1 joint angle traces is unwrapped independently within each contiguous valid run before differentiation. Centered finite differences use `dt=1/FPS` with second-order edge stencils. Repeated derivatives give acceleration in rad/s² and jerk in rad/s³; the first/last two acceleration and three jerk samples of each run are excluded to avoid repeated-stencil edge bias. The reported joint RMS is `sqrt(mean_{valid frame,joint} value²)`. Per-joint RMS and 95th percentile absolute values are in `robot_per_joint.csv`. The original B0 jerk CSV used the RMS of each frame's 29-joint Euclidean jerk norm; this is approximately `sqrt(29)` times the new per-joint scalar RMS and explains the major numerical change. The trajectories were not smoothed.

Joint-limit violations compare each limited joint angle with its MuJoCo range using a `1e-5 rad` tolerance. Count is over joint-frame samples, percentage uses `count / valid limited joint-frame samples`, and maximum magnitude is the largest exceedance in radians. Exactly on a limit is valid.

## Physical COM and ground

The MuJoCo model is loaded from the exact `robot_xml` path stored in the G1 NPZ. At each valid saved `qpos`, forward kinematics supplies every body's world inertial COM (`data.xipos`). The physical COM is `Σ(body_mass × xipos) / Σ(body_mass)` over all bodies; total modeled mass is 34.377142 kg. COM displacement is end-to-start Euclidean distance per clip; velocity/acceleration RMS use the same derivative rule as above. Vertical variation is max minus min COM Z.

Ground is the model's world plane at Z=0. Each foot has four active spherical collision geoms on its ankle-roll link. The lowest support height is the minimum of `geom_center_z - sphere_radius`; penetration depth is `max(0, ground_z - support_z)`. Frequency is the fraction of valid foot-frame samples with depth > `1e-4 m`. These are collision-sphere estimates, not detailed shoe-mesh contact mechanics. A zero penetration value does not prove foot contact; large positive foot clearance can coexist with it because GMR uses one clip-wide vertical offset.

## Shared B1/B2 interface

`src/gt_baseline/evaluation.py` exposes `compare_method_to_b0`, `root_comparison`, `pelvis_relative_mpjpe`, `joint_dynamics`, `foot_sliding`, `mass_weighted_com`, `ground_penetration`, and `joint_limits`. Future method outputs must be mapped by source frame index and joint name before comparison. `compare_method_to_b0` supplies human pelvis-relative MPJPE, human joint acceleration error, human and robot root errors, robot joint position MAE, robot acceleration/jerk, and foot sliding with the canonical B0 GT stance masks. Its `robot_b0` argument is the retargeted B0 reference. Physical COM and penetration require FK on the method's saved G1 `qpos` using the same model and plane; the B0 runner demonstrates this procedure.

## Aggregation and exclusions

`aggregate_metrics.csv` and `.json` report sequence-weighted mean, population standard deviation, median, min/max, and 5th/25th/75th/95th percentiles over finite per-clip values. The frame-weighted mean weights per-clip values by valid frames. For RMS metrics, `pooled_rms` weights squared per-clip RMS values by the corresponding valid scalar sample count and takes a final square root. Thus the mean of per-clip RMS values and pooled RMS are distinct. `valid_metric_samples` records sample counts for sliding transitions, root/velocity frames, robot joint derivatives, and penetration foot-frames. Nonfinite/unavailable clips are named in `excluded_sequence_ids`; no clip was excluded in this run. Unavailable metrics retain `NaN` in per-clip CSVs and blank aggregate cells.
