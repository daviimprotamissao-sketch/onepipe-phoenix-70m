import argparse
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from phoenix.config import PhoenixConfig
from phoenix.data import DEFAULT_CONFIGS, iter_mixed_texts, iter_texts, parse_mix_weights


def main():
    parser = argparse.ArgumentParser(description="Train the Noblim BPE tokenizer on streaming corpora.")
    parser.add_argument("--source", choices=["mixed", *DEFAULT_CONFIGS], default="mixed")
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--mix-weights", default="common_corpus=0.7,smollm=0.3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--languages", nargs="*", default=None)
    parser.add_argument("--vocab-size", type=int, default=65536)
    parser.add_argument("--max-documents", type=int, default=None,
                        help="Maximum documents; omit to stream the full selected corpus mixture.")
    parser.add_argument("--config", default="config/noblim-1.3b.json",
                        help="Model config whose vocab_size will be updated.")
    parser.add_argument("--output", default="artifacts/tokenizer.json")
    args = parser.parse_args()

    mix_weights = parse_mix_weights(args.mix_weights) if args.source == "mixed" else None
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    texts = (
        iter_mixed_texts(weights=mix_weights, languages=args.languages,
                         max_documents=args.max_documents, seed=args.seed)
        if args.source == "mixed"
        else iter_texts(source=args.source, config=args.dataset_config,
                        languages=args.languages, max_documents=args.max_documents)
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.output)

    config = PhoenixConfig.load(args.config) if Path(args.config).exists() else PhoenixConfig()
    config.vocab_size = tokenizer.get_vocab_size()
    config.save(args.config)
    print(
        f"Tokenizer saved: {args.output}; vocab_size={config.vocab_size}; "
        f"source={args.source}; mix_weights={mix_weights}; config={args.config}"
    )


if __name__ == "__main__":
    main()
