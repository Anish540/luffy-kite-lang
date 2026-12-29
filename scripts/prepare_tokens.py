#!/usr/bin/env python3
"""Write a Luffy byte-level token file from a text file.

Format: 6-byte magic "LUFFY1", 4-byte little-endian vocab size (256), then
one byte per token (the UTF-8 bytes of the text).

Usage:
    python scripts/prepare_tokens.py input.txt output.bin
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

MAGIC = b"LUFFY1"
VOCAB = 256


def prepare(input_path: Path, output_path: Path) -> None:
    text = input_path.read_bytes()
    if not text:
        raise SystemExit(f"input file '{input_path}' is empty")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", VOCAB))
        f.write(text)
    print(f"wrote {len(text)} tokens to {output_path} (vocab={VOCAB})")


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: python scripts/prepare_tokens.py INPUT.txt OUTPUT.bin", file=sys.stderr)
        return 2
    prepare(Path(argv[1]), Path(argv[2]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
