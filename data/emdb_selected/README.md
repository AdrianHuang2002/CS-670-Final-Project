# Selected EMDB motion annotations

This directory contains the 18 EMDB annotation pickles selected for the
tracking and GMR-retargeting evaluation. The files are grouped into straight
walking, turning/curved locomotion, and dynamic/contact-rich motion.

Only annotation pickles are copied here. The source videos and extracted JPEG
frames remain in `../../../EMDB` to avoid duplicating roughly 16 GB of image
data inside the project.

`P1/12` is cropped to source frames 13 through 214 inclusive (202 frames), the
continuous circular-walking portion before the punching and kicking actions.
All per-frame annotation arrays, masks, camera extrinsics, 2D keypoints, and
bounding boxes are cropped consistently.

Regenerate the selection from the project root with:

```bash
../miniconda3/envs/env_isaaclab/bin/python scripts/prepare_emdb_selection.py \
  --emdb-root ../EMDB \
  --output data/emdb_selected
```

See `manifest.csv` for source paths, frame ranges, output paths, frame counts,
and file sizes.
