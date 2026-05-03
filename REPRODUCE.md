# Reproduction Instructions

## Offline table replay

The commands below reproduce the paper-facing tables from bundled locked
records and summaries without rerunning large model services:

```bash
conda create -n selective-repair python=3.12 -y
conda activate selective-repair
pip install -r requirements.txt

python scripts/build_rule_bm25_artifacts.py
python scripts/build_e7_e9_artifacts.py
python scripts/build_e12_e15_artifacts.py
python scripts/build_runtime_accounting.py
python scripts/build_all_paper_tables.py
python scripts/audit_anonymity.py
```

The replay scripts write outputs to `outputs/tables_for_paper/` and emit small
JSON reports with row counts.

## Optional online serving

The online serving runs require a local vLLM-compatible model server and an
LMCache selective-reuse patch. Model weights are not included. Set paths with
environment variables such as:

```bash
export PROJECT_ROOT=/path/to/project
export MODEL_ROOT=/path/to/model
export ARTIFACT_ROOT=/path/to/artifact
```

For review-time verification, the bundled locked per-example records reproduce
all reported accuracy, repair, fallback, parser, and post-hoc latency tables
without rerunning the 32B model.
