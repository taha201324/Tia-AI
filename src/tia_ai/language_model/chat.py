"""Minimal interactive terminal chat for a trained Tia AI checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from .generate import generate_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with your locally trained Tia AI model")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/latest.pt"))
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    print("Tia AI | گفت‌وگوی آزمایشی مدل محلی")
    print("برای خروج، exit یا quit بنویسید.\n")
    while True:
        try:
            prompt = input("شما: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nخدانگهدار!")
            break
        if prompt.lower() in {"exit", "quit", "خروج"}:
            print("خدانگهدار!")
            break
        if not prompt:
            continue
        try:
            answer = generate_text(
                args.checkpoint,
                f"کاربر: {prompt}\nدستیار:",
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            print(f"\n{answer}\n")
        except (OSError, ValueError, RuntimeError) as error:
            print(f"خطا: {error}")
            break


if __name__ == "__main__":
    main()
