#!/usr/bin/env python3
"""Download the ViT-B/16 ImageNet-21k weights used in the paper and check their SHA-256.

    python scripts/download_checkpoint.py [--out checkpoints/vit_base_patch16_224.augreg_in21k.safetensors]

The file is ``model.safetensors`` of timm's ``vit_base_patch16_224.augreg_in21k`` (the AugReg
ImageNet-21k ViT-B/16 of Steiner et al., 2022) from the Hugging Face Hub.
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

# Pinned to the revision of the Hugging Face repository used for the paper.
URL = ("https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k/resolve/"
       "bb70896cd6bffdd579c3d4f7284f39d0c4ab46c3/model.safetensors")
SHA256 = "2d31bb5597c720912f8ea5e4f1de73909a6911798d78ae5d1b9d63a955fed049"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, path: Path) -> None:
    """Download to ``<path>.part`` with a progress line, then rename: an interrupted download never
    leaves a partial file under the final name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")

    def progress(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            print(f"\r  {min(100, 100 * blocks * block_size // total)}% of {total / 2**20:.0f} MB", end="", flush=True)

    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, partial, reporthook=progress)
    print()
    partial.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/vit_base_patch16_224.augreg_in21k.safetensors"),
                        help="where to save the weights (default: %(default)s)")
    args = parser.parse_args()
    if not args.out.exists():
        download(URL, args.out)
    digest = sha256_file(args.out)
    if digest != SHA256:
        raise SystemExit(f"SHA-256 mismatch for {args.out}: {digest}. Delete the file and run the script again.")
    print(f"{args.out}: SHA-256 verified.")


if __name__ == "__main__":
    main()
