"""Class-incremental streams: datasets, transforms, data loaders and class names."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAME_FILES = {"imagenet_r": "imagenet_r.txt", "imagenet_a": "imagenet_a100.txt"}


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_worker_id: int) -> None:
    """Seed Python and NumPy in a loader worker from the seed that PyTorch gave it."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def seeded_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def vit_transforms(dataset: str, image_size: int = 224):
    """Return the (training, evaluation) transforms of the ViT-B/16 streams.

    They follow the official code of the EWC-LoRA baseline for each dataset. Training uses a
    random resized crop and a horizontal flip; evaluation resizes the image (and, for ImageNet-R
    and ImageNet-A-100, crops its center). Pixel values are not normalized: they stay in [0, 1].
    """
    if dataset == "cifar100":  # the 32x32 images are resized to the full input size
        crop = transforms.RandomResizedCrop(image_size)
        evaluation = [transforms.Resize(image_size)]
    elif dataset == "imagenet_r":
        crop = transforms.RandomResizedCrop(image_size)
        evaluation = [transforms.Resize(image_size + 32), transforms.CenterCrop(image_size)]
    elif dataset == "imagenet_a":
        crop = transforms.RandomResizedCrop(image_size, scale=(0.05, 1.0))
        evaluation = [transforms.Resize(image_size + 32, interpolation=transforms.InterpolationMode.BICUBIC),
                      transforms.CenterCrop(image_size)]
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    train = [crop, transforms.RandomHorizontalFlip(), transforms.ToTensor()]
    return transforms.Compose(train), transforms.Compose([*evaluation, transforms.ToTensor()])


def _to_rgb(image):
    return image.convert("RGB")


def clip_train_transform(image_size: int = 224):
    """CLIP's preprocessing plus a random horizontal flip."""
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        _to_rgb,
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def build_datasets(dataset: str, root: Path, train_transform, eval_transform):
    """Return (train, train with the evaluation transform, test) datasets.

    CIFAR-100 uses torchvision's split; ImageNet-R and ImageNet-A-100 use the fixed
    ``train``/``test`` folders written by ``scripts/prepare_data.py``.
    """
    if dataset == "cifar100":
        def make(train, transform):
            return datasets.CIFAR100(str(root), train=train, transform=transform, download=False)

        return make(True, train_transform), make(True, eval_transform), make(False, eval_transform)
    train = datasets.ImageFolder(str(root / "train"), transform=train_transform)
    train_eval = datasets.ImageFolder(str(root / "train"), transform=eval_transform)
    test = datasets.ImageFolder(str(root / "test"), transform=eval_transform)
    if test.classes != train.classes:
        raise RuntimeError(f"{root}: train and test folders hold different classes.")
    return train, train_eval, test


def num_classes(dataset) -> int:
    return len(dataset.classes)


def task_classes(total_classes: int, num_tasks: int) -> list[list[int]]:
    """Split the classes, in their dataset order, into ``num_tasks`` tasks of equal size."""
    if total_classes % num_tasks:
        raise ValueError(f"{total_classes} classes cannot be split into {num_tasks} equal tasks.")
    per_task = total_classes // num_tasks
    return [list(range(t * per_task, (t + 1) * per_task)) for t in range(num_tasks)]


class ClassSubset(Dataset):
    """The examples of ``base`` whose label is in ``classes``, in their original order."""

    def __init__(self, base: Dataset, classes: Iterable[int]) -> None:
        self.base = base
        wanted = set(int(c) for c in classes)
        self.indices = [i for i, y in enumerate(base.targets) if int(y) in wanted]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.base[self.indices[idx]]


def make_loader(dataset: Dataset, classes: Sequence[int], *, batch_size: int, num_workers: int,
                shuffle: bool, generator: torch.Generator) -> DataLoader:
    """Data loader over the examples of ``classes``.

    ``generator`` drives the shuffling and the seeds of the worker processes, which in turn
    seed the random augmentations; keep ``num_workers`` fixed to reproduce a run.
    """
    return DataLoader(
        ClassSubset(dataset, classes),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
    )


def class_names(dataset_name: str, dataset) -> list[str]:
    """Class names for CLIP's text prompts, in the order of the dataset's labels.

    CIFAR-100 uses torchvision's names; ImageNet-R and ImageNet-A-100 use the files in
    ``class_names/`` (one name per line, in the sorted order of the WordNet IDs).
    """
    if dataset_name == "cifar100":
        return [name.replace("_", " ") for name in dataset.classes]
    path = REPO_ROOT / "class_names" / CLASS_NAME_FILES[dataset_name]
    names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(names) != len(dataset.classes):
        raise ValueError(f"{path} lists {len(names)} names for {len(dataset.classes)} classes.")
    return names
