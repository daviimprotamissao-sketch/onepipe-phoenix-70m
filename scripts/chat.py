import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from phoenix.config import PhoenixConfig
from phoenix.model import PhoenixModel


SYSTEM_PROMPT = (
    "You are Noblim, a helpful multilingual assistant. "
    "Answer clearly and accurately. Explain difficult topics in organized steps, "
    "show equations and units when useful, distinguish facts from uncertainty, "
    "and never invent sources or experimental results."
)


def main():
    parser = argparse.ArgumentParser(description="Chat with a trained Noblim checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/phoenix-final.pt")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    if not Path(args.checkpoint).is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}. Pretraining must finish first.")
    if not Path(args.tokenizer).is_file():
        raise SystemExit(f"Tokenizer not found: {args.tokenizer}. Train the tokenizer first.")

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = PhoenixConfig(**checkpoint["config"])
    model = PhoenixModel(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    bos_id = tokenizer.token_to_id("[BOS]")
    print(f"Noblim loaded on {device}. Type /exit to quit.")
    while True:
        try:
            question = input("\nVocê: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"/exit", "/quit"}:
            break
        if not question:
            continue
        prompt = (
            f"[BOS]System: {SYSTEM_PROMPT}\n"
            f"User: {question}\nAssistant:"
        )
        ids = tokenizer.encode(prompt).ids
        if bos_id is not None and (not ids or ids[0] != bos_id):
            ids.insert(0, bos_id)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        output = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )[0].tolist()
        answer = tokenizer.decode(output[len(ids):], skip_special_tokens=True).strip()
        print(f"\nNoblim: {answer or '[sem texto gerado]'}")


if __name__ == "__main__":
    main()
