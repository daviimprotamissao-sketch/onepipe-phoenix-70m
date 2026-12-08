# Phoenix 70M architecture

## Target configuration

| Component | Value |
|---|---:|
| Vocabulary | 32,000 tokens |
| Context length | 512 tokens |
| Transformer width | 640 |
| Transformer blocks | 10 |
| Attention heads | 10 |
| Head dimension | 64 |
| SwiGLU hidden dimension | 1,728 |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Output/input embeddings | Tied |

## Parameter accounting

With the default 32,000-token vocabulary and tied input/output embeddings,
the configuration contains **70,055,040 trainable parameters**:

- Token embedding: 20,480,000
- Each Transformer block: 4,957,440
- Ten Transformer blocks: 49,574,400
- Final RMSNorm: 640
- Total: 70,055,040

The output projection shares the token embedding matrix and is not counted twice.
The GitHub Actions smoke workflow independently instantiates the model and checks
that its measured parameter count remains between 69M and 71M.

## What this number does not mean

- It is the parameter count of the configured architecture, not a measure of
  capability or quality.
- The initial weights are random until training is completed.
- A tokenizer trained on a smaller sample may produce a vocabulary smaller than
  32,000; in that case the actual model instantiated by the trainer will have
  fewer parameters. The tokenizer's measured vocabulary size is written into
  the model configuration before training.
- A two-step CPU smoke test checks that the pipeline can execute; it is not a
  meaningful pretraining run or a quality evaluation.
