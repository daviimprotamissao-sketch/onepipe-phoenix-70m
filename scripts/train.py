import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset
from tokenizers import Tokenizer

from phoenix.config import PhoenixConfig
from phoenix.data import DEFAULT_CONFIGS, iter_mixed_texts, iter_texts, parse_mix_weights
from phoenix.model import PhoenixModel


class PackedTokens(IterableDataset):
    """Pack a deterministic text stream into fixed-length token sequences."""
    def __init__(self, tokenizer, seq_len, source, dataset_config, languages=None,
                 max_documents=None, mix_weights=None, seed=42, text_file=None):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.source = source
        self.dataset_config = dataset_config
        self.languages = languages
        self.max_documents = max_documents
        self.mix_weights = mix_weights
        self.seed = seed
        self.text_file = text_file

    def __iter__(self):
        buffer = []
        eos = self.tokenizer.token_to_id("[EOS]")
        if self.text_file:
            def file_texts():
                with Path(self.text_file).open("r", encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            yield line.strip()
            texts = file_texts()
        elif self.source == "mixed":
            texts = iter_mixed_texts(
                weights=self.mix_weights, languages=self.languages,
                max_documents=self.max_documents, seed=self.seed,
            )
        else:
            texts = iter_texts(
                source=self.source, config=self.dataset_config,
                languages=self.languages, max_documents=self.max_documents,
            )
        for text in texts:
            ids = self.tokenizer.encode(text).ids
            if eos is not None:
                ids.append(eos)
            buffer.extend(ids)
            while len(buffer) >= self.seq_len:
                chunk, buffer = buffer[:self.seq_len], buffer[self.seq_len:]
                yield torch.tensor(chunk, dtype=torch.long)


def save_checkpoint(path, model, optimizer, scaler, step, config, training=None,
                    data_batches_seen=0):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else {},
        "step": step,
        "config": config.__dict__,
        "training": training or {},
        "data_batches_seen": data_batches_seen,
        "rng_state": {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    temporary = str(path) + ".tmp"
    torch.save(payload, temporary)
    Path(temporary).replace(path)


def evaluate(model, batches, device, use_amp, amp_dtype, max_batches):
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for _ in range(max_batches):
            try:
                batch = next(batches).to(device)
            except StopIteration:
                break
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = model(batch, labels=batch)["loss"]
            total += float(loss.item())
            count += 1
    model.train(was_training)
    return total / count if count else None


def main():
    parser = argparse.ArgumentParser(description="Pretrain Noblim from streaming text corpora.")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--config", default="config/noblim-1.3b.json")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--source", choices=["mixed", *DEFAULT_CONFIGS], default="mixed")
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--mix-weights", default="common_corpus=0.7,smollm=0.3")
    parser.add_argument("--languages", nargs="*", default=None)
    parser.add_argument("--max-steps", type=int, default=1000,
                        help="Total target optimizer step; 0 means until stream exhaustion.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--validation-text-file", default=None,
                        help="Optional held-out UTF-8 text file, never used for optimization.")
    parser.add_argument("--max-documents", type=int, default=None)
    parser.add_argument("--text-file", default=None,
                        help="Optional local UTF-8 text file for offline/smoke training.")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    args = parser.parse_args()

    if args.gradient_accumulation_steps < 1 or args.batch_size < 1:
        parser.error("batch size and gradient accumulation must be >= 1")
    if args.max_steps < 0 or args.warmup_steps < 0 or args.eval_batches < 1:
        parser.error("invalid step or evaluation setting")
    if args.save_every < 1 or args.eval_every < 1:
        parser.error("save/eval intervals must be >= 1")
    if args.min_learning_rate < 0 or args.learning_rate <= 0 or args.min_learning_rate > args.learning_rate:
        parser.error("learning rates must satisfy 0 <= min <= peak and peak > 0")

    mix_weights = parse_mix_weights(args.mix_weights) if args.source == "mixed" else None
    training_metadata = {
        "source": args.source, "dataset_config": args.dataset_config,
        "mix_weights": mix_weights, "languages": args.languages, "seed": args.seed,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "batch_size": args.batch_size, "dtype": args.dtype, "text_file": args.text_file,
        "seq_len": args.seq_len, "learning_rate": args.learning_rate,
        "validation_text_file": args.validation_text_file, "max_documents": args.max_documents,
    }
    print(json.dumps({"training_data": training_metadata}, ensure_ascii=False))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = Tokenizer.from_file(args.tokenizer)
    config = PhoenixConfig.load(args.config)
    config.vocab_size = tokenizer.get_vocab_size()
    if args.seq_len is not None:
        config.max_seq_len = args.seq_len
    config.validate()

    model = PhoenixModel(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.1
    )
    use_amp = device.type == "cuda" and args.dtype != "fp32"
    if args.dtype == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise SystemExit("This GPU does not support bfloat16; choose --dtype fp16.")
    amp_dtype = torch.bfloat16 if args.dtype == "bf16" or (
        args.dtype == "auto" and device.type == "cuda" and torch.cuda.is_bf16_supported()
    ) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_step = 0
    data_batches_seen = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint["config"] != config.__dict__:
            raise SystemExit("Checkpoint/model config mismatch. Use the original model config and tokenizer.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_step = int(checkpoint.get("step", 0))
        data_batches_seen = int(checkpoint.get(
            "data_batches_seen", start_step * args.gradient_accumulation_steps
        ))
        old_meta = checkpoint.get("training") or {}
        for key in ("source", "dataset_config", "mix_weights", "languages", "seed",
                    "gradient_accumulation_steps", "batch_size", "text_file", "max_documents"):
            if key in old_meta and old_meta[key] != training_metadata.get(key):
                raise SystemExit(f"Resume setting mismatch for {key}: checkpoint={old_meta[key]!r}, current={training_metadata.get(key)!r}")
        rng = checkpoint.get("rng_state") or {}
        if rng.get("python") is not None:
            random.setstate(rng["python"])
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"].cpu())
        if torch.cuda.is_available() and rng.get("cuda") is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
        if "data_batches_seen" not in checkpoint:
            print("WARNING: legacy checkpoint: reconstructing stream position from optimizer steps; exact continuation is not guaranteed.")

    dataset = PackedTokens(
        tokenizer, config.max_seq_len, args.source, args.dataset_config,
        args.languages, args.max_documents, mix_weights or args.mix_weights, args.seed,
        args.text_file,
    )
    batches = iter(DataLoader(dataset, batch_size=args.batch_size, num_workers=0))
    for _ in range(data_batches_seen):
        try:
            next(batches)
        except StopIteration:
            raise SystemExit("The dataset stream ended while restoring its saved position.")

    validation_batches = None
    if args.validation_text_file:
        validation_dataset = PackedTokens(
            tokenizer, config.max_seq_len, args.source, args.dataset_config,
            args.languages, None, mix_weights or args.mix_weights, args.seed,
            args.validation_text_file,
        )
        validation_batches = iter(DataLoader(validation_dataset, batch_size=args.batch_size, num_workers=0))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    final_step = start_step
    step = start_step + 1
    while args.max_steps == 0 or step <= args.max_steps:
        total_loss = 0.0
        for _ in range(args.gradient_accumulation_steps):
            try:
                batch = next(batches).to(device)
            except StopIteration:
                print(json.dumps({"dataset_exhausted": True, "completed_steps": final_step}))
                save_checkpoint(f"{args.output_dir}/phoenix-final.pt", model, optimizer, scaler,
                                final_step, config, training_metadata, data_batches_seen)
                return
            data_batches_seen += 1
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = model(batch, labels=batch)["loss"] / args.gradient_accumulation_steps
            scaler.scale(loss).backward()
            total_loss += loss.item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        if args.warmup_steps and step <= args.warmup_steps:
            lr = args.learning_rate * step / args.warmup_steps
        elif args.max_steps > args.warmup_steps and args.max_steps > 0:
            progress = min(1.0, (step - args.warmup_steps) / (args.max_steps - args.warmup_steps))
            lr = args.min_learning_rate + 0.5 * (args.learning_rate - args.min_learning_rate) * (1 + math.cos(math.pi * progress))
        else:
            lr = args.learning_rate
        for group in optimizer.param_groups:
            group["lr"] = lr

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        final_step = step
        if step % 10 == 0:
            print(json.dumps({"step": step, "train_loss": round(total_loss, 5),
                              "learning_rate": lr, "tokens_seen": data_batches_seen * args.batch_size * config.max_seq_len * args.gradient_accumulation_steps}))
        if validation_batches is not None and step % args.eval_every == 0:
            val_loss = evaluate(model, validation_batches, device, use_amp, amp_dtype, args.eval_batches)
            print(json.dumps({"step": step, "validation_loss": val_loss}))
        if step % args.save_every == 0 and (args.max_steps == 0 or step < args.max_steps):
            save_checkpoint(f"{args.output_dir}/phoenix-step-{step}.pt", model,
                            optimizer, scaler, step, config, training_metadata, data_batches_seen)
        step += 1

    save_checkpoint(f"{args.output_dir}/phoenix-final.pt", model, optimizer, scaler,
                    final_step, config, training_metadata, data_batches_seen)
    print(json.dumps({"training_complete": True, "final_step": final_step,
                      "data_batches_seen": data_batches_seen}))


if __name__ == "__main__":
    main()
