# Frozen B0 consolidated figures

This directory contains visualization-only figures for the 18 original B0
sequences and five unseen holdout sequences. Each sequence has a human GT and
Unitree G1 GT figure in PNG. PDF exports are omitted. Seven aggregate comparisons cover
root trajectory error, path ratio, stance sliding, joint dynamics, contact
coverage, ground penetration, and COM statistics.

`configs/b0_protocol_frozen.yaml` is authoritative. The figures use the
validated NPZ, CSV, and frame-level diagnostics from `b0_v2_4` and
`b0_holdout_v1`; the plotting script checks their numerical agreement before
writing figures. `plot_audit.json` records the protocol, frozen-file, and
plot-input SHA-256 hashes and the values shown in the sequence headers.

The frozen GMR ground-reference offset was measured before pelvis scaling and
subtracted after scaling. This known inconsistency is labeled on every G1
figure. No vertical correction is applied.

`../b0_final_figures_download.zip` contains every file in this directory,
including PNG figures, five synchronized MP4s, metadata, and documentation.
The ZIP is excluded from Git because generated media are kept in the local
workspace.

To reproduce on an allocated compute node from the project root:

```bash
srun --jobid=<existing-allocation-id> --nodes=1 --ntasks=1 \
  ../miniconda3/envs/cs670_eval/bin/python scripts/plot_b0_final_consolidated.py
srun --jobid=<existing-allocation-id> --nodes=1 --ntasks=1 \
  ../miniconda3/envs/cs670_eval/bin/python scripts/validate_b0_final_figures.py
```

The plotting script refuses to overwrite a completed figure set once
`plot_audit.json` exists. The validator checks figure inventories, file
headers, annotated values against the validated CSVs, and all recorded hashes.
