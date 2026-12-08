# Noblim — Onepipe Phoenix

Research project for a multilingual decoder-only language model trained from public, documented data.

## Model strategy

The old 70M configuration is retained **only for unit tests and cheap CI smoke runs**. It is not the target model.

| Profile | Width | Layers | Heads | Context | Vocabulary | Approx. parameters |
|---|---:|---:|---:|---:|---:|---:|
| CI / development | 640 | 10 | 10 | 512 | 32k | 70M |
| Noblim 1.35B | 2048 | 24 | 16 | 2048 | 65,536 | 1.35B |
| Noblim 2.7B | 2560 | 32 | 20 | 2048 | 65,536 | 2.7B |
| Noblim 6.7B (aspirational) | 4096 | 32 | 32 | 4096 | 65,536 | 6.74B |

The larger profiles are architecture targets, not claims that those models have been trained. The 1.35B profile is the first serious pretraining target; 2.7B is an intermediate scale-up and 6.74B is an aspirational target after the data, hardware, distributed training, and evaluation pipeline are proven. Neither profile is a pretrained model.

## Data

The current mixture uses:
- PleIAs Common Corpus (default config), with conservative per-document license filtering.
- HuggingFaceTB SmolLM-Corpus (all supported text configs: Cosmopedia v2 and FineWeb-Edu-Dedup).

Default document sampling is 70% Common Corpus / 30% SmolLM text configurations. This is a document-selection probability, **not** an exact token ratio. The streams are consumed online; omitting the max-documents option means no artificial document cap. A complete pass ends only when the selected streams are exhausted or the requested training steps are reached.

Important: SmolLM's current supported text configurations are predominantly English. The mixture is not automatically balanced across languages, scientific domains, or disciplines. Language/domain sampling and quality audits remain required. Dataset licensing and attribution obligations must be preserved; do not treat "publicly downloadable" as "unrestricted".

## Build tokenizer

For a full streaming pass over the configured mixture:

```bash
python -m scripts.train_tokenizer --source mixed --mix-weights common_corpus=0.7,smollm=0.3 --vocab-size 65536 --config config/noblim-1.3b.json
```

For a quick test, add --max-documents 2000 and use --vocab-size 16000.

## Pretrain

A 1.35B model is not practical on GitHub-hosted CPU runners. Use a GPU machine with enough accelerator memory, persistent storage, and checkpoint backups. Example command:

```bash
python -m scripts.train --tokenizer artifacts/tokenizer.json --config config/noblim-1.3b.json --source mixed --mix-weights common_corpus=0.7,smollm=0.3 --max-steps 0 --batch-size 1 --seq-len 2048 --gradient-accumulation-steps 16 --save-every 500
```

With max-steps set to 0, training continues until all selected streaming datasets are exhausted. It may take a very long time. This is not a promise of frontier-level results on arbitrary hardware. Training duration, tokens processed, loss curves, and hardware must be recorded.


## Reliable continuation and validation

The trainer now records the number of consumed DataLoader batches, optimizer/scaler state, and RNG states. When resuming, it deterministically reconstructs the stream and skips the already-consumed batches. This avoids restarting at the beginning of the corpus, provided the upstream streaming datasets preserve their ordering and the source, seed, batch size, sequence length, mixture, and document limit remain unchanged. Legacy checkpoints created before this change do not contain an exact cursor; their position is estimated from optimizer steps, so that first migration resume is best-effort rather than guaranteed bit-for-bit.

For a held-out validation set, create a UTF-8 text file with one document per line that is **not included in training**, then pass `--validation-text-file`. The trainer reports validation loss at the configured interval. Do not use training documents as validation data.

Example continuation of the existing 70M experiment (the target step count is total steps, not additional steps):

```bash
python -m scripts.train \
  --tokenizer /content/drive/MyDrive/Noblim/tokenizer.json \
  --config config/phoenix-70m.json \
  --source mixed \
  --mix-weights common_corpus=0.7,smollm=0.3 \
  --max-documents 20000 \
  --max-steps 1500 \
  --batch-size 1 \
  --seq-len 512 \
  --gradient-accumulation-steps 8 \
  --learning-rate 0.0001 \
  --min-learning-rate 0.00001 \
  --warmup-steps 50 \
  --eval-every 100 \
  --eval-batches 20 \
  --save-every 100 \
  --dtype fp16 \
  --resume /content/drive/MyDrive/Noblim/checkpoints/phoenix-final.pt \
  --output-dir /content/drive/MyDrive/Noblim/checkpoints
```

This command is a controlled continuation experiment, **not** a frontier-scale training recipe. It omits validation until a genuinely held-out multilingual validation file is prepared; add `--validation-text-file /path/to/heldout.txt` when one is available. For a fair validation metric, keep the validation corpus fixed across runs.

## Scaling honestly

The existing 1.35B, 2.7B, and 6.7B JSON files describe model shapes only. They are not pretrained weights and cannot be trained on a 15GB Tesla T4 with this single-device trainer. The T4 is appropriate for debugging and small experiments. A serious multi-billion-parameter run needs a multi-GPU/distributed implementation (for example FSDP or ZeRO), activation checkpointing, memory-efficient attention, high-throughput local/sharded data, checkpoint storage, and a much larger compute budget. The current trainer is a correctness step toward that infrastructure, not the infrastructure itself.

A frontier-class system also requires substantially larger and carefully curated multilingual/scientific corpora, deduplication and contamination checks, robust tokenizer coverage, large-scale pretraining, supervised instruction tuning, preference optimization, safety work, and broad independent evaluation. Increasing parameter count alone does not create frontier capability.

## Instruction fine-tuning

Pretraining teaches text continuation; it does not by itself produce a dependable assistant. Prepare a UTF-8 JSONL file with one conversation per line. Each line may use a messages array with system/user/assistant roles, or a prompt and completion pair. The trainer masks user/system tokens and calculates loss on assistant responses only. Use carefully licensed, high-quality, multilingual instruction data, with verified science answers and safety examples.

Example record:

```json
{"messages":[{"role":"user","content":"What is Newton's second law?"},{"role":"assistant","content":"The net force equals mass times acceleration: F = ma."}]}
```

Run after pretraining:

```bash
python -m scripts.finetune --data data/instructions.jsonl --checkpoint checkpoints/phoenix-final.pt --tokenizer artifacts/tokenizer.json --output checkpoints/noblim-instruct.pt
```

## Chat / inference

After a real checkpoint exists:

```bash
python -m scripts.chat --checkpoint checkpoints/noblim-instruct.pt --tokenizer artifacts/tokenizer.json
```

A pretrained base model is not yet a reliable assistant. It must receive supervised instruction fine-tuning, preference/safety training, and multilingual/scientific evaluations before being presented as a conversational model. The chat script is an inference harness; it does not magically add those capabilities.

## Reality check

No source code or training recipe can copy everything ChatGPT, Claude, or Gemini know. This repository does not have access to their private model weights, hidden training data, or internal knowledge. Public corpora also do not guarantee scientific correctness. Frontier-level capability requires far more compute/data and extensive post-training than this project currently has.

The project will report measured results honestly: parameter count, tokens trained, hardware, training loss, benchmark scores, and known limitations. A successful CI smoke test only proves that code runs.
