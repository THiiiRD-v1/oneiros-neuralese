#!/usr/bin/env python3
"""Verify or regenerate SHA256SUMS.txt for the Oneiros Neuralese (Paper 5) repository."""
import hashlib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
EXCLUDE_NAMES = {"SHA256SUMS.txt", ".DS_Store", "Thumbs.db"}
EXCLUDE_DIRS = {".git", ".ipynb_checkpoints", "__pycache__", "figures"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rows = []
    for p in sorted(BASE_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(BASE_DIR)
        if p.name in EXCLUDE_NAMES or any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        rows.append(f"{sha256_file(p)}  {rel.as_posix()}")

    out = BASE_DIR / "SHA256SUMS.txt"
    out.write_text("\n".join(rows) + "\n")
    print(f"Wrote {len(rows)} SHA-256 entries -> {out}")


if __name__ == "__main__":
    main()
