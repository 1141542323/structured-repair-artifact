# Environment

The offline replay scripts require only Python 3.10+ and the packages in
`requirements.txt`. The core research code was run with Python 3.12, PyTorch,
vLLM-compatible OpenAI API serving, and LMCache selective-reuse support.

Expected path variables for online reproduction:

- `PROJECT_ROOT=/path/to/project`
- `MODEL_ROOT=/path/to/model`
- `ARTIFACT_ROOT=/path/to/artifact`

Model weights are not redistributed in this artifact. Compatible local model
paths should be supplied by the reviewer.
