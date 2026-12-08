import argparse
import itertools
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset
from tokenizers import Tokenizer

from phoenix.config import PhoenixConfig
from phoenix.data import iter_texts
from phoenix.model import PhoenixModel


class PackedTokens(IterableDataset):
    def __init__(self, tokenizer, seq_len, max_documents=None):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.max_documents = max_documents

    def __iter__(self):
        buffer = []
        eos = self.tokenizer.token_to_id("[EOS]")
        for text in iter_texts(max_documents=self.max_documents):
            ids = self.tokenizer.encode(text).ids
            if eos is not None:
                ids.append(eos)
            buffer.extend(ids)
            while len(buffer) >= self.seq_len:
                chunk, buffer = buffer[:self.seq_len], buffer[self.seq_len:]
                yield torch.tensor(chunk, dtype=torch.long)


def save_checkpoint(path, model, optimizer, step, config):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "config": config.__dict__,
    }, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--config", default="config/phoenix-70m.json")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--max-documents", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file(args.tokenizer)
    config = PhoenixConfig.load(args.config)
    config.vocab_size = tokenizer.get_vocab_size()
    config.max_seq_len = args.seq_len
    model = PhoenixModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.1)

    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint.get("step", 0))

    dataset = PackedTokens(tokenizer, args.seq_len, args.max_documents)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0)
    batches = iter(loader)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    model.train()

    for step in range(start_step + 1, args.max_steps + 1):
        try:
            tokens = next(batches).to(device)
        except StopIteration:
            print("Dataset stream ended before max_steps.")
            break

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=(device.type == "cuda")):
            result = model(tokens, labels=tokens)
            loss = result["loss"]
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % 10 == 0:
            print(json.dumps({"step": step, "loss": round(loss.item(), 5)}))
        if step % args.save_every == 0 or step == args.max_steps:
            save_checkpoint(f"{args.output_dir}/phoenix-step-{step}.pt",
                            model, optimizer, step, config)

    save_checkpoint(f"{args.output_dir}/phoenix-final.pt",
                    model, optimizer, step if "step" in locals() else start_step, config)


if __name__ == "__main__":
    main()
