# B0 development archive manifest

The historical B0 directories are archived **in place**. Their original paths
appear in reports, reproduction commands, provenance, and comparison records.
Moving them would break those references. No file was moved or deleted during
this cleanup, and no storage was reclaimed.

| Path | Classification | Reason |
| --- | --- | --- |
| `results/evaluation/b0_v2/` | ARCHIVE | First versioned evaluation; retained for provenance. |
| `results/evaluation/b0_v2_1/` | ARCHIVE | Historical contact and metric iteration. |
| `results/evaluation/b0_v2_2/` | ARCHIVE | Historical metric definitions, checkpoints, and report. |
| `results/evaluation/b0_v2_3/` | KEEP | Frozen B0 provenance, contacts, and frame diagnostics used by final figures. |
| `results/evaluation/b0_v2_4/` | KEEP | Canonical original 18 sequence evaluation and ground analysis. |
| `results/evaluation/b0_holdout_v1/` | KEEP | Five sequence holdout validation. |
| `results/evaluation/b0_final_figures/` | KEEP | Consolidated figures, video metadata, and validation records. |

`FILE_INVENTORY.csv` classifies individual files by path, records sizes, and
includes SHA-256 for small text files. Exact duplicate groups are documented
in `results/evaluation/B0_CLEANUP_AUDIT.md`. Identical bytes do not establish
that a historical path is safe to remove: several versioned CSVs are cited
through their original paths. Licensed model and EMDB files remain outside Git.

## Changes made

- Moves: none.
- Deletions: none.
- Storage recovered: 0 bytes.
