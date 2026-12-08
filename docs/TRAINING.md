# Phoenix 70M training

## Environment

Python 3.11+ is recommended. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## 1. Train the tokenizer

The default loader streams the Hugging Face `PleIAs/common_corpus` train split.
It keeps all languages by default and applies a conservative license allowlist:
public domain, CC0, CC BY (without SA/NC/ND), MIT, and Apache 2.0. Unknown
licenses and share-alike / non-commercial / no-derivatives variants are skipped.
You can pass a language allowlist to
`iter_texts(..., languages=(...))` when building a narrower dataset. Review
the dataset card and per-document metadata before broadening the license policy.

```bash
python -m scripts.train_tokenizer --vocab-size 32000 --max-documents 50000
```

The tokenizer and updated model config are written under `artifacts/` and
`config/`. The tokenizer and checkpoints are ignored by Git.

## 2. Run a short smoke training

```bash
python -m scripts.train --max-steps 20 --batch-size 1 --seq-len 128 --save-every 10 --max-documents 200
```

## 3. Start a longer run

```bash
python -m scripts.train --max-steps 10000 --batch-size 4 --seq-len 512 --save-every 500
```

Resume from a checkpoint with `--resume checkpoints/phoenix-step-500.pt`.
The `--max-steps` value is the total target step, not additional steps.

## Current limits

- This is a randomly initialized base language model, not an instruction-tuned assistant.
- The first dataset integration uses the dataset's default train split; it does not
  claim to ingest all 2.27T tokens described by the corpus project.
- The current trainer is a minimal single-process baseline. It does not yet provide
  distributed training, packed-document attention masks, validation perplexity,
  or automatic upload to Hugging Face.
- Do not commit datasets, tokenizer files, checkpoints, or access tokens.
- A passing unit test suite validates code paths, not model quality or successful
  large-scale training.
