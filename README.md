# Anonymous Selective-Repair Artifact

This is an anonymized artifact for double-blind review. It contains the code,
derived benchmark files, locked result summaries, and scripts needed to
reproduce the tables reported in the submission.

Model weights are not redistributed. Users should provide compatible local
model paths as described in `ENVIRONMENT.md`.

The artifact is organized as follows:

- `sem_delta_kv/`: sanitized source code for selective prefill planning,
  local repair, and structured delta utilities.
- `scripts/`: reviewer-facing replay and audit scripts.
- `configs/`: sanitized example configuration files.
- `benchmark_files/`: synthetic benchmark files. Public CUAD full-text prompts
  are not redistributed; derived CUAD tables are included under `outputs/`.
- `outputs/`: locked result tables, per-example replay records, summaries, and
  paper-ready tables.
- `checksums/CHECKSUMS.sha256`: SHA256 checksums for all release files.

For review-time verification, run:

```bash
python scripts/build_all_paper_tables.py
python scripts/audit_anonymity.py
```
