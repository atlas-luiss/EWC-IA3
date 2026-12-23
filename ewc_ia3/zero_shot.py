"""Zero-shot transfer of the adapted CLIP model to five datasets it was not trained on."""
from __future__ import annotations

import hashlib
import io
import json
import shlex
import urllib.request
from pathlib import Path
from typing import Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

# The original download links of Stanford Cars are offline. Its test split (8,041 images,
# 196 classes) is taken from a copy on the Hugging Face Hub, pinned to the revision used for
# the paper: two Parquet files, checked by their SHA-256.
STANFORD_CARS_URL = ("https://huggingface.co/datasets/tanganke/stanford_cars/resolve/"
                     "9abf6cf7d6dfa7b95152a0d6e791ea9435b47a40/data/{}")
STANFORD_CARS_FILES = {
    "test-00000-of-00002.parquet": "ddb15e6a44573203cc1be170be2f05d1e34b22532d37579a6d53cfd05c21485a",
    "test-00001-of-00002.parquet": "22c54046e4beaeb01d4a6daa72a39c5af50feda6850dbf2b0f784cabf865ccaa",
}

# The 102 category names of Oxford Flowers-102 used for the paper. They equal torchvision's
# Flowers102.classes except "pink-yellow dahlia", which torchvision writes "pink-yellow dahlia?".
FLOWERS102_CLASSES = (
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea",
    "english marigold", "tiger lily", "moon orchid", "bird of paradise", "monkshood",
    "globe thistle", "snapdragon", "colt's foot", "king protea", "spear thistle",
    "yellow iris", "globe-flower", "purple coneflower", "peruvian lily",
    "balloon flower", "giant white arum lily", "fire lily", "pincushion flower",
    "fritillary", "red ginger", "grape hyacinth", "corn poppy",
    "prince of wales feathers", "stemless gentian", "artichoke", "sweet william",
    "carnation", "garden phlox", "love in the mist", "mexican aster",
    "alpine sea holly", "ruby-lipped cattleya", "cape flower", "great masterwort",
    "siam tulip", "lenten rose", "barbeton daisy", "daffodil", "sword lily",
    "poinsettia", "bolero deep blue", "wallflower", "marigold", "buttercup",
    "oxeye daisy", "common dandelion", "petunia", "wild pansy", "primula",
    "sunflower", "pelargonium", "bishop of llandaff", "gaura", "geranium",
    "orange dahlia", "pink-yellow dahlia", "cautleya spicata", "japanese anemone",
    "black-eyed susan", "silverbush", "californian poppy", "osteospermum",
    "spring crocus", "bearded iris", "windflower", "tree poppy", "gazania",
    "azalea", "water lily", "rose", "thorn apple", "morning glory",
    "passion flower", "lotus", "toad lily", "anthurium", "frangipani", "clematis",
    "hibiscus", "columbine", "desert-rose", "tree mallow", "magnolia", "cyclamen",
    "watercress", "canna lily", "hippeastrum", "bee balm", "ball moss", "foxglove",
    "bougainvillea", "camellia", "mallow", "mexican petunia", "bromelia",
    "blanket flower", "trumpet creeper", "blackberry lily",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2**24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stanford_cars_ready(folder: Path) -> bool:
    """True if both Parquet files of the Stanford Cars test split are present and intact."""
    return all((folder / name).is_file() and file_sha256(folder / name) == sha256
               for name, sha256 in STANFORD_CARS_FILES.items())


def _progress(blocks: int, block_size: int, total: int) -> None:
    if total > 0:
        print(f"\r  {min(100, 100 * blocks * block_size // total)}% of {total / 2**20:.0f} MB", end="", flush=True)


class StanfordCarsTest(Dataset):
    """The Stanford Cars test split, read from the two Parquet files in ``root/stanford_cars``."""

    def __init__(self, root: Path, transform=None, download: bool = False) -> None:
        folder = root / "stanford_cars"
        if download:
            folder.mkdir(parents=True, exist_ok=True)
            for name, sha256 in STANFORD_CARS_FILES.items():
                path = folder / name
                if not path.exists():
                    partial = path.with_name(path.name + ".part")  # renamed once complete and checked
                    print(f"Downloading {name} (Stanford Cars test split)")
                    urllib.request.urlretrieve(STANFORD_CARS_URL.format(name), partial, reporthook=_progress)
                    print()
                    if file_sha256(partial) != sha256:
                        partial.unlink()
                        raise RuntimeError(f"The download of {name} is corrupted (SHA-256 mismatch)")
                    partial.replace(path)
                elif file_sha256(path) != sha256:
                    raise RuntimeError(f"SHA-256 mismatch for {path}; delete the file")
        table = pa.concat_tables([pq.read_table(folder / name) for name in STANFORD_CARS_FILES])
        self.images = table.column("image")
        self.labels = table.column("label").to_pylist()
        features = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
        self.classes = list(features["label"]["names"])
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = Image.open(io.BytesIO(self.images[index]["bytes"].as_py())).convert("RGB")
        return (self.transform(image) if self.transform else image), int(self.labels[index])


def zero_shot_dataset(name: str, root: Path, transform, download: bool = False) -> tuple[Dataset, list[str]]:
    """Return the test split of a zero-shot dataset and its class names."""
    if name == "food101":
        ds = datasets.Food101(str(root / "food101"), split="test", transform=transform, download=download)
        return ds, list(ds.classes)
    if name == "pets":
        ds = datasets.OxfordIIITPet(str(root / "pets"), split="test", transform=transform, download=download)
        return ds, list(ds.classes)
    if name == "flowers102":
        ds = datasets.Flowers102(str(root / "flowers102"), split="test", transform=transform, download=download)
        return ds, list(FLOWERS102_CLASSES)
    if name == "dtd":
        ds = datasets.DTD(str(root / "dtd"), split="test", transform=transform, download=download)
        return ds, list(ds.classes)
    if name == "cars":
        ds = StanfordCarsTest(root, transform=transform, download=download)
        return ds, list(ds.classes)
    raise ValueError(f"Unknown zero-shot dataset: {name}")


def missing_images(dataset: Dataset) -> int:
    """Count the test images that a torchvision dataset lists but that are not on disk.

    torchvision checks the dataset's folders (and, for Flowers-102, its label and split files), not the
    images, so an interrupted extraction goes unnoticed until the evaluation reads a missing image.
    """
    files = getattr(dataset, "_image_files", None) or getattr(dataset, "_images", [])
    return sum(not Path(f).is_file() for f in files)


def check_zero_shot_data(root: Path, names: Sequence[str]) -> None:
    """Fail before training, not after it, if a zero-shot test set is missing or incomplete."""
    missing, incomplete = [], []
    data_dir = "" if root.parent == Path("data") else f" --data-dir {shlex.quote(str(root.parent))}"
    prepare = f"`python scripts/prepare_data.py zero-shot{data_dir}`"
    for name in names:
        if name == "cars":
            folder = root / "stanford_cars"
            if not all((folder / f).is_file() for f in STANFORD_CARS_FILES):
                missing.append(name)
            elif not stanford_cars_ready(folder):
                incomplete.append("stanford_cars")
            continue
        try:
            dataset, _ = zero_shot_dataset(name, root, transform=None)
        except RuntimeError:  # torchvision: "Dataset not found or corrupted"
            missing.append(name)
            continue
        except FileNotFoundError:  # the folders exist, but the file listing the test split does not
            incomplete.append(name)
            continue
        if missing_images(dataset):
            incomplete.append(name)  # the folder of each torchvision dataset is named after it
    if missing:
        raise FileNotFoundError(
            f"zero-shot test sets not found in {root}: {', '.join(missing)}. Prepare them with {prepare}, "
            "or run with --set zero_shot=false.")
    if incomplete:
        raise FileNotFoundError(
            f"zero-shot test sets incomplete in {root}: {', '.join(incomplete)}. Delete these folders and run "
            f"{prepare} again.")


@torch.no_grad()
def zero_shot_accuracy(model: nn.Module, tokenizer, dataset: Dataset, names: Sequence[str], *, template: str,
                       batch_size: int, num_workers: int, device: torch.device) -> float:
    """Accuracy (between 0 and 1) on ``dataset`` with one text prompt per class name."""
    prompts = [template.format(name.replace("_", " ")) for name in names]
    text = model.encode_text(tokenizer(prompts).to(device))
    text = text / text.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=torch.cuda.is_available())
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        image = model.encode_image(images)
        image = image / image.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        correct += int((torch.argmax(image @ text.t(), dim=1) == labels).sum().item())
        total += int(labels.numel())
    return correct / max(1, total)


def evaluate_zero_shot(model: nn.Module, tokenizer, *, root: Path, names: Sequence[str], transform, template: str,
                       batch_size: int, num_workers: int, device: torch.device) -> dict[str, float]:
    """Zero-shot accuracy (between 0 and 1) on the test split of each dataset in ``names``."""
    results = {}
    for name in names:
        dataset, classes = zero_shot_dataset(name, root, transform)
        results[name] = zero_shot_accuracy(
            model, tokenizer, dataset, classes, template=template,
            batch_size=batch_size, num_workers=num_workers, device=device,
        )
    return results
