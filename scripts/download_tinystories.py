#!/usr/bin/env python3
"""Download a TinyStories text split into data/ (gitignored, never committed).

Usage:
    python scripts/download_tinystories.py [--split valid|train]

Then write a token file:
    python scripts/prepare_tokens.py data/tinystories-valid.txt data/tinystories-valid.bin
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
FILES = {
    "valid": "TinyStoriesV2-GPT4-valid.txt",
    "train": "TinyStoriesV2-GPT4-train.txt",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=sorted(FILES), default="valid")
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()

    name = FILES[args.split]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"tinystories-{args.split}.txt"
    url = f"{BASE}/{name}"
    print(f"downloading {url}")
    print(f"to {out_path} (this can take a while for --split train)")
    with urllib.request.urlopen(url) as response, out_path.open("wb") as out_file:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out_file.write(chunk)
    print(f"saved {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
