# Phoenix 70M training

## Supported corpora

| CLI source | Hugging Face dataset | Default config |
|---|---|---|
| `common_corpus` | `PleIAs/common_corpus` | `default` |
| `oscar` | `oscar-corpus/oscar` | `unshuffled_deduplicated_pt` |
| `smollm` | `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` |

Common Corpus has per-document `license` and `language` metadata. The loader
uses a conservative allowlist: public domain, CC0, CC BY without SA/NC/ND, MIT,
and Apache 2.0. Unknown licenses are skipped.

OSCAR declares CC0-1.0 at dataset level and has language-specific configs. The
default is deduplicated Portuguese; select English with
`--dataset-config unshuffled_deduplicated_en`.

SmolLM-Corpus declares ODC-BY at dataset level; preserve attribution when
redistributing derived material. Supported text subsets are `cosmopedia-v2`
(synthetic educational prose) and `fineweb-edu-dedup` (educational web text).
FineWeb rows use `metadata.language` and `metadata.language_score`; rows below
0.8 confidence are skipped. `python-edu` is not enabled because its records
contain Software Heritage blob IDs rather than source text and require a
separate SWH S3 content-fetch step.

These sources are not interchangeable: Common Corpus offers document-level
provenance/licensing, OSCAR is broad multilingual web text, and SmolLM's
documented text subsets are English educational/synthetic material. Record
source, config, date, filters, and attribution in each training manifest.

## Weighted multi-corpus training

The default `mixed` source samples documents from all three corpora using
document-level weights: 40% Common Corpus, 30% deduplicated Portuguese OSCAR,
and 30% SmolLM Cosmopedia v2. These are sampling probabilities, not exact
token ratios, because document lengths differ.

OSCAR is gated on Hugging Face. Accept its dataset conditions and set
`HF_TOKEN` in your environment before using the default three-source mix.
If OSCAR access is not ready yet, use a two-source mix:

```bash
python -m scripts.train_tokenizer --source mixed --mix-weights common_corpus=0.7,smollm=0.3 --max-documents 50000
python -m scripts.train --source mixed --mix-weights common_corpus=0.7,smollm=0.3 --max-steps 10000
```

## Build tokenizer

```bash
python -m scripts.train_tokenizer --source mixed --mix-weights common_corpus=0.4,oscar=0.3,smollm=0.3 --vocab-size 32000 --max-documents 50000
python -m scripts.train_tokenizer --source oscar --dataset-config unshuffled_deduplicated_pt --languages pt --max-documents 50000
python -m scripts.train_tokenizer --source smollm --dataset-config cosmopedia-v2 --max-documents 50000
```

## Train

Use the same source/config family and mixture weights used to build the tokenizer:

```bash
python -m scripts.train --source mixed --mix-weights common_corpus=0.4,oscar=0.3,smollm=0.3 --max-steps 10000 --batch-size 4 --seq-len 512 --save-every 500
python -m scripts.train --source oscar --dataset-config unshuffled_deduplicated_pt --languages pt
python -m scripts.train --source smollm --dataset-config cosmopedia-v2
```

Resume with `--resume checkpoints/phoenix-step-500.pt`. `--max-steps` is the
total target step, not additional steps.

## Limits

- The multi-corpus mixer samples documents by configured weights; it does not guarantee exact token percentages.
- Starting a stream does not mean all records/tokens have been consumed.
- A short CPU smoke test validates execution, not model quality.
- Phoenix starts with random weights and is not instruction-tuned.
- Keep corpora, checkpoints, and credentials out of Git.


## Validate corpus access

Before a long run, validate that the configured Hugging Face streams return usable
records from Common Corpus, OSCAR Portuguese, SmolLM Cosmopedia v2, and SmolLM
FineWeb-Edu-Dedup:

```bash
python -m scripts.validate_sources
```

The CI smoke workflow runs this live-data check, then builds the tokenizer and
executes a two-step CPU optimization run. Its uploaded artifact contains only
the tokenizer, source-validation report, and model config; large optimizer
checkpoints remain on the ephemeral runner.
