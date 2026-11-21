# Synchronized B0 retargeting videos

Five MP4s compare original EMDB RGB, display-only GT SMPL mesh geometry, and
the saved Unitree G1 motion. Each video uses the exact 300 selected source
frames from its frozen B0 manifest at 30 FPS. The original and holdout
manifests remain separate. P9_72 resolves to
`../EMDB/P9/72_outdoor_jump/P9_72_outdoor_jump_data.pkl`.

EMDB's source MP4s are side-by-side composites. The RGB panel crops their left
540×720 half, which contains the original camera video. The mesh panel uses
the saved source poses only to render vertices; its joints were checked
against the existing human GT NPZ. The G1 panel reads existing `qpos` and
calls MuJoCo forward kinematics, without a controller or physics stepping.

P1_13 and P8_67 use tracking cameras. P5_39, P7_54, and P9_72 use stable
cameras. P8_67 uses a translucent in-memory floor material and a Z=0 grid so
its documented penetration remains visible; the saved robot motion and
frozen ground convention are unchanged. The maximum saved penetration is
0.353 m at local frame 264.

`b0_sync_contact_sheet.png` and `.pdf` contain frames 0, 149, and 299 from
each completed MP4. Each video has a matching JSON metadata file with its
source indices, paths, FPS, input and protocol hashes, and mesh agreement.
`validation_report.json` records decoded RGB agreement at the three sampled
frames. See `logs/validate.out` for the validation result.

To regenerate on an existing GPU allocation from the project root:

```bash
for id in P1_13 P5_39 P7_54 P8_67 P9_72; do
  srun --jobid=<allocation-id> --nodes=1 --ntasks=1 \
    env MUJOCO_GL=egl ../miniconda3/envs/gmr/bin/python \
    scripts/render_b0_sync_videos.py --ids "$id"
done
srun --jobid=<allocation-id> --nodes=1 --ntasks=1 \
  env MUJOCO_GL=egl ../miniconda3/envs/gmr/bin/python \
  scripts/render_b0_sync_videos.py --contact-sheet-only
srun --jobid=<allocation-id> --nodes=1 --ntasks=1 \
  env MUJOCO_GL=egl ../miniconda3/envs/gmr/bin/python \
  scripts/validate_b0_sync_videos.py
```

The renderer refuses to overwrite a completed video; remove or relocate a
video deliberately before regenerating it.
