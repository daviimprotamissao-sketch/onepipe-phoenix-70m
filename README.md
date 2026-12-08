# Onepipe Phoenix 70M

Private research project for training a decoder-only language model from scratch.

- Model ID target: `noblim/onepipe-phoenix-70m`
- Initial corpus: PleIAs Common Corpus (streaming; subset and licensing checks required)
- Architecture target: approximately 70 million parameters
- Framework: PyTorch

## Status

Repository bootstrap. The model has **not** been trained or validated yet. Training must begin only after the implementation, data pipeline, and tests pass.

## Planned milestones

1. Implement and test the model architecture and parameter count.
2. Inspect Common Corpus configurations, fields, and licensing metadata; build a conservative streaming loader.
3. Add tokenizer training, checkpointing, resume support, and validation.
4. Add reproducible GitHub Actions checks and a Colab-friendly training entry point.
5. Run a small smoke test before any long training job.

Training data and model artifacts are not committed to this repository.
