import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset
from tokenizers import Tokenizer

from phoenix.config import PhoenixConfig
from phoenix.model import PhoenixModel


def record_messages(record):
    if isinstance(record.get("messages"), list):
        return record["messages"]
    if "prompt" in record and "completion" in record:
        return [
            {"role": "user", "content": record["prompt"]},
            {"role": "assistant", "content": record["completion"]},
        ]
    raise ValueError("Each JSONL record needs messages[] or prompt + completion.")


def encode_record(tokenizer, record, max_length):
    bos = tokenizer.token_to_id("[BOS]")
    eos = tokenizer.token_to_id("[EOS]")
    pad = tokenizer.token_to_id("[PAD]")
    ids = [bos] if bos is not None else []
    labels = [-100] * len(ids)

    for message in record_messages(record):
        role = str(message.get("role", "")).strip().lower()
        content = message.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise ValueError("Messages must use system/user/assistant roles and string content.")
        prefix_ids = tokenizer.encode(f"{role.capitalize()}: ").ids
        content_ids = tokenizer.encode(content + "\n").ids
        ids.extend(prefix_ids)
        labels.extend([-100] * len(prefix_ids))
        ids.extend(content_ids)
        labels.extend(content_ids if role == "assistant" else [-100] * len(content_ids))
        if role == "assistant" and eos is not None:
            ids.append(eos)
            labels.append(eos)
        if len(ids) >= max_length:
            ids = ids[:max_length]
            labels = labels[:max_length]
            break

    ids = ids[:max_length]
    labels = labels[:max_length]
    if pad is not None and len(ids) < max_length:
        padding = max_length - len(ids)
        ids.extend([pad] * padding)
        labels.extend([-100] * padding)
    if not any(value != -100 for value in labels[1:]):
        raise ValueError("Record contains no assistant tokens to train on.")
    return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class JsonlSFTDataset(IterableDataset):
    def __init__(self, path, tokenizer, max_length):
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __iter__(self):
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    ids, labels = encode_record(self.tokenizer, record, self.max_length)
                except Exception as exc:
                    raise ValueError(f"Invalid SFT record at line {line_number}: {exc}") from exc
                yield {"input_ids": ids, "labels": labels}


def main():
    parser = argparse.ArgumentParser(description="Supervised instruction fine-tuning for Noblim.")
    parser.add_argument("--data", required=True, help="UTF-8 JSONL with messages[] or prompt/completion.")
    parser.add_argument("--checkpoint", default="checkpoints/phoenix-final.pt")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--output", default="checkpoints/noblim-instruct.pt")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    args = parser.parse_args()

    if not Path(args.data).is_file():
        raise SystemExit(f"SFT dataset not found: {args.data}")
    if not Path(args.checkpoint).is_file():
        raise SystemExit(f"Base checkpoint not found: {args.checkpoint}")
    if args.gradient_accumulation_steps < 1 or args.max_steps < 1:
        parser.error("max-steps and gradient-accumulation-steps must be positive")

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")
    tokenizer = Tokenizer.from_file(args.tokenizer)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = PhoenixConfig(**checkpoint["config"])
    config.max_seq_len = min(config.max_seq_len, args.max_length)
    config.validate()
    model = PhoenixModel(config).to(device)
    model.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95))

    dataset = JsonlSFTDataset(args.data, tokenizer, config.max_seq_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0)
    batches = iter(loader)

    use_amp = device == "cuda" and args.dtype != "fp32"
    if args.dtype == "bf16" and device == "cuda" and not torch.cuda.is_bf16_supported():
        raise SystemExit("This GPU does not support bfloat16; choose --dtype fp16.")
    amp_dtype = torch.bfloat16 if args.dtype == "bf16" or (
        args.dtype == "auto" and device == "cuda" and torch.cuda.is_bf16_supported()
    ) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    while step < args.max_steps:
        accumulated = 0.0
        for _ in range(args.gradient_accumulation_steps):
            try:
                batch = next(batches)
            except StopIteration:
                batches = iter(loader)
                try:
                    batch = next(batches)
                except StopIteration:
                    raise SystemExit("SFT dataset is empty.")
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                loss = model(input_ids, labels=labels)["loss"] / args.gradient_accumulation_steps
            scaler.scale(loss).backward()
            accumulated += loss.item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0:
            print(json.dumps({"sft_step": step, "loss": round(accumulated, 5)}))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "config": config.__dict__,
        "step": step,
        "training": {"stage": "supervised_finetuning", "dataset": str(args.data)},
    }, args.output)
    print(f"Instruction-tuned checkpoint saved: {args.output}")


if __name__ == "__main__":
    main()
