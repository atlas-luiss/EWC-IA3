#!/usr/bin/env python3
"""Download and arrange the datasets of the paper.

    python scripts/prepare_data.py cifar100
    python scripts/prepare_data.py imagenet-r [--tar imagenet-r.tar]
    python scripts/prepare_data.py imagenet-a [--tar imagenet-a.tar]
    python scripts/prepare_data.py imagenet-r --verify-only
    python scripts/prepare_data.py zero-shot

ImageNet-R and ImageNet-A-100 are extracted from the official archives into
<data-dir>/{imagenet-r,imagenet-a-top100}/{train,test}/<WordNet ID>/, following the file lists in
splits/. The checksum of each list and a SHA-256 digest of the extracted images are checked, so
the data are identical to those used for the paper. --verify-only checks an existing folder
without extracting.

zero-shot prepares the test splits of the five zero-shot transfer datasets of Table 2 in
<data-dir>/zero_shot: Food-101, Oxford-IIIT Pets, Flowers-102 and DTD are downloaded with
torchvision (which fetches each full archive; only the test splits are used) and the Stanford
Cars test split from the Hugging Face Hub.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPLITS = {
    "imagenet-r": {
        "url": "https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar",
        "folder": "imagenet-r",
        "list": "imagenet_r.txt",
        "list_sha256": "7ab699862fba8c8bbc092ff482b136caebb9f92b84f8876bd1d8836be8288449",
        "content_sha256": "1ea5b75dd35ee4ff16e3e37b5dd29f684ad8174f7990bc789cd86623b931b08f",
    },
    "imagenet-a": {
        "url": "https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar",
        "folder": "imagenet-a-top100",
        "list": "imagenet_a100.txt",
        "list_sha256": "384e2b227f183aaf30d02a998321f9c538668406f52452a1479e82ad1c80d547",
        "content_sha256": "ff2154aebc43c6254da4ca8a0c518cfe9e2fe99c1700636488e2f808cad4d0b9",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def read_split_list(spec: dict) -> dict[str, str]:
    """Map ``<wnid>/<file>`` to ``train`` or ``test`` after checking the list's checksum."""
    path = ROOT / "splits" / spec["list"]
    data = path.read_bytes()
    if sha256_bytes(data) != spec["list_sha256"]:
        raise SystemExit(f"Checksum mismatch for {path}; the file list was modified.")
    mapping = {}
    for line in data.decode().splitlines():
        split, key = line.split("/", 1)
        mapping[key] = split
    return mapping


def extract(tar_path: Path, mapping: dict[str, str], out: Path) -> None:
    """Extract the listed images of the archive to ``<out>/<split>/<wnid>/<file>``."""
    found = 0
    try:
        with tarfile.open(tar_path) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                key = "/".join(member.name.split("/")[-2:])
                split = mapping.get(key)
                if split is None:
                    continue
                target = out / split / key
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
                found += 1
    except (tarfile.ReadError, EOFError) as error:  # not an archive, or cut off by an interrupted download
        reason = str(error).splitlines()[0].rstrip(":") if str(error) else "unexpected end of file"
        raise SystemExit(f"{tar_path} is not a complete archive ({reason}). Delete it and run again without "
                         "--tar to download the official archive.") from None
    if found != len(mapping):
        raise SystemExit(f"{tar_path} contains {found:,} of the {len(mapping):,} listed images: it is incomplete "
                         "or not the official archive. Delete it and run again without --tar to download the "
                         "official archive.")


def content_digest(out: Path, mapping: dict[str, str]) -> str:
    """SHA-256 over the sorted lines ``<split>/<wnid>/<file><TAB><sha256 of the file>``."""
    rows = []
    for split in ("train", "test"):
        for wnid in sorted(os.listdir(out / split)):
            folder = out / split / wnid
            if not folder.is_dir():
                continue
            for name in sorted(n for n in os.listdir(folder) if n != ".DS_Store"):  # Finder's folder metadata
                key = f"{wnid}/{name}"
                if mapping.get(key) != split:
                    raise SystemExit(f"Unexpected file {folder / name}: delete {out} and prepare it again.")
                rows.append(f"{split}/{key}\t{sha256_bytes((folder / name).read_bytes())}\n")
    if len(rows) != len(mapping):
        raise SystemExit(f"{out} holds {len(rows):,} of the {len(mapping):,} listed images: delete it and prepare it "
                         "again (without --verify-only).")
    return sha256_bytes("".join(sorted(rows)).encode())


def prepare_split(name: str, data_dir: Path, tar_path: Path | None, verify_only: bool) -> None:
    """Download and extract ImageNet-R or ImageNet-A-100 (unless ``verify_only``) and check its images."""
    spec = SPLITS[name]
    out = data_dir / spec["folder"]
    mapping = read_split_list(spec)
    if verify_only and not ((out / "train").is_dir() and (out / "test").is_dir()):
        raise SystemExit(f"{out} has no train/ and test/ folders: prepare it first (without --verify-only).")
    if not verify_only:
        if tar_path is None:
            tar_path = data_dir / Path(spec["url"]).name
            if not tar_path.exists():
                download(spec["url"], tar_path)
        if not tar_path.is_file():
            raise SystemExit(f"{tar_path} not found: check the --tar path.")
        print(f"Extracting {len(mapping):,} images from {tar_path} into {out}")
        extract(tar_path, mapping, out)
    digest = content_digest(out, mapping)
    if digest != spec["content_sha256"]:
        raise SystemExit(f"The images in {out} differ from those of the paper (content digest mismatch): delete "
                         "it and prepare it again.")
    counts = {s: sum(1 for v in mapping.values() if v == s) for s in ("train", "test")}
    print(f"{out}: {counts['train']:,} training and {counts['test']:,} test images, content verified.")


def prepare_cifar100(data_dir: Path) -> None:
    from torchvision.datasets import CIFAR100

    root = data_dir / "cifar100"
    for train in (True, False):
        CIFAR100(str(root), train=train, download=True)
    print(f"{root}: CIFAR-100 ready (torchvision checks the MD5 checksums).")


def prepare_zero_shot(data_dir: Path) -> None:
    from ewc_ia3.config import ZERO_SHOT_DATASETS
    from ewc_ia3.zero_shot import missing_images, zero_shot_dataset

    root = data_dir / "zero_shot"
    for name in ZERO_SHOT_DATASETS:
        # torchvision does not extract again into existing folders, so an interrupted extraction
        # leaves a dataset whose split file or some of whose images are missing.
        try:
            dataset, classes = zero_shot_dataset(name, root, transform=None, download=True)
        except FileNotFoundError as error:
            raise SystemExit(f"{root / name} lacks {error.filename} (an interrupted extraction). "
                             f"Delete {root / name} and run the script again.") from None
        except (RuntimeError, urllib.error.URLError) as error:  # a failed download or checksum
            raise SystemExit(f"{name}: {str(error).rstrip('.')}. Run the script again.") from None
        missing = missing_images(dataset)
        if missing:
            raise SystemExit(f"{root / name} lacks {missing} of its {len(dataset)} test images (an interrupted "
                             f"extraction). Delete {root / name} and run the script again.")
        print(f"{root}: {name} test split ready ({len(dataset):,} images, {len(classes)} classes).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["cifar100", "imagenet-r", "imagenet-a", "zero-shot"],
                        help="dataset to prepare; zero-shot is needed only for the CLIP runs of Table 2")
    parser.add_argument("--data-dir", default="data", help="folder for the prepared datasets (default: data)")
    parser.add_argument("--tar", type=Path, help="the official imagenet-r.tar or imagenet-a.tar, if already downloaded")
    parser.add_argument("--verify-only", action="store_true",
                        help="check an extracted ImageNet-R or ImageNet-A-100 folder without downloading or "
                             "extracting")
    args = parser.parse_args()
    if args.dataset in ("cifar100", "zero-shot") and (args.tar or args.verify_only):
        parser.error("--tar and --verify-only apply to imagenet-r and imagenet-a only")
    data_dir = Path(args.data_dir).expanduser()
    if args.dataset == "cifar100":
        prepare_cifar100(data_dir)
    elif args.dataset == "zero-shot":
        prepare_zero_shot(data_dir)
    else:
        prepare_split(args.dataset, data_dir, args.tar, args.verify_only)


if __name__ == "__main__":
    main()
