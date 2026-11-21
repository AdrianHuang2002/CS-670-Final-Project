# B0 repository cleanup audit

Audit date: 2026-11-21 UTC. The repository began on unborn `main` with 166
staged new files, no commits, tags, or configured remote. No prior Git
milestone existed to reuse. Project size was about 743 MB; `results/` held
about 215 MB, `assets/` about 488 MB, `data/` about 25 MB, and `outputs/`
about 14 MB. The initial Git commit records only code, configuration,
documentation, reports, and small numerical/provenance tables. The local
licensed models, EMDB data, NPZ arrays, rendered media, and job logs are
excluded by `.gitignore` and were left intact.

## Dependency and classification audit

`archive/b0_development/FILE_INVENTORY.csv` lists 1,337 relevant files
individually, with classification, reason, size, and SHA-256 for small text
files. The inventory counts 828 KEEP and 509 ARCHIVE files, with zero DELETE
CANDIDATE files. ARCHIVE means historical, retained at the original path.

| Item | Classification | Dependency or disposition |
| --- | --- | --- |
| Frozen protocol, 18/5 manifests, GMR config and robot XML | KEEP | Hash-pinned by `configs/b0_protocol_frozen.yaml`; external GMR files stay read-only. |
| `src/gt_baseline/`, `scripts/evaluate_b0_v2.py`, `scripts/run_gt_baseline.py`, `scripts/validate_b0_holdout.py` | KEEP | Frozen implementation hash pins and regression tests. |
| Other `scripts/`, `tests/`, `cs670_setup/`, shell batch script | KEEP | Execution, plotting, validation, environment setup, or historical reproduction commands. |
| `results/evaluation/b0_v2/`, `b0_v2_1/`, `b0_v2_2/` | ARCHIVE | Distinct historical records; reports and reproduction commands refer to original paths. |
| `results/evaluation/b0_v2_3/` | KEEP | Original provenance, contacts, and diagnostics required by `b0_v2_4` and final figures. |
| `results/evaluation/b0_v2_4/` | KEEP | Canonical original metrics and ground-reference analysis. |
| `results/evaluation/b0_holdout_v1/` | KEEP | Holdout metrics, provenance, and 5 motion outputs. |
| `results/evaluation/b0_final_figures/` | KEEP | 46 sequence figures, aggregate figures, 5 synchronized videos and metadata. |
| `results/figures/`, `results/metrics/`, `outputs/` | KEEP | Earlier GT stage outputs and canonical original motion NPZs; local binaries excluded from Git. |
| `results/logs/` and versioned logs | ARCHIVE | Execution evidence, retained locally in place and excluded from Git. |
| Licensed SMPL models and EMDB annotation copies | KEEP | Required locally for full reproduction; excluded from Git. |

## Exact duplicates

SHA-256 comparison of small text files found 12 exact duplicate groups. They
include shared `contact_per_clip.csv`, `human_per_clip.csv`,
`robot_per_joint.csv`, `root_comparison_per_clip.csv`, and `contact_audit.csv`
across historical versions, plus two aggregate generations and matching
metric-definition text in `b0_v2_2`/`b0_v2_3`. The full digest and path for
each file is in `FILE_INVENTORY.csv`. These are retained because versioned
paths provide provenance and are referenced by existing reports. No duplicate
binary was deleted based on name or apparent similarity.

## Baseline integrity before cleanup

- Frozen protocol SHA-256:
  `cdcde8e49925a8a7ed0af2560eff7eb2416e45e49cd78f5dec5911c5971715c3`.
- Eleven lightweight protocol references (seven implementation files, two
  manifests, GMR IK config, and G1 XML) matched their recorded SHA-256.
- `cs670_eval` regression suite: 14 passed.
- The original and holdout manifests enumerate 18 and 5 distinct sequence IDs.
- Licensed SMPL model SHA-256 was not recomputed in this cleanup; prior frozen
  validation records its hashes. Rehashing the large models and the full NPZ
  provenance requires a compute allocation.
- The `P8_67` ground-reference scaling inconsistency remains documented in
  `b0_v2_4/EVALUATION_REPORT.md`; no vertical correction was applied.

## Cleanup decision

No physical archive move or deletion was safe or needed. The archive manifest
indexes the historical directories in place. Results and numerical outputs
remain untouched. The frozen tag identifies the validated code and small
records; local large artifacts require a separate persistent backup because
ordinary Git excludes them.

## Post-cleanup checks

| Check | Result |
| --- | --- |
| Frozen protocol and 11 pinned source/config/manifest hashes | PASS; identical to pre-cleanup values. |
| `cs670_eval` and `gmr` setup checkers | PASS; zero mismatches in each environment. |
| Regression tests | PASS; 14 tests. |
| Manifest separation and metric table counts | PASS; 18 original/5 holdout IDs, 5,302/1,500 selected frames, all at 30 FPS. |
| Figure and video inventory | PASS; 46 sequence PNG/PDF pairs, seven aggregate PNG/PDF pairs, five MP4s and metadata present. |
| Full original and holdout NPZ provenance and numerical FK validators | NOT RUN in this cleanup; no active Slurm allocation was available. Prior validation reports remain intact. |
| Full final-figure input-hash validator and RGB/MP4 synchronization validator | NOT RUN in this cleanup; both perform bulk input/media reads and no active Slurm allocation was available. Prior plot audit and video validation report remain intact. |
| Licensed model digest recheck | NOT RUN in this cleanup; models are large and no active Slurm allocation was available. |

The current `squeue` query returned no jobs for this user. The archived local
validation records document the earlier successful full checks, but their
status is not represented here as a fresh pass. No EMDB, GMR, motion NPZ,
contact mask, metric, or frozen protocol file changed during cleanup.
