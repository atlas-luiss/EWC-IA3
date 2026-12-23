"""Run configuration: a YAML file plus command-line overrides."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DATASET_DIRS = {"cifar100": "cifar100", "imagenet_r": "imagenet-r", "imagenet_a": "imagenet-a-top100"}
NUM_CLASSES = {"cifar100": 100, "imagenet_r": 200, "imagenet_a": 100}
METHODS = ("ewc_ia3", "seq_ia3", "joint_ia3")
OBJECTIVES = ("prototype", "linear")  # training losses of the ViT-B/16 runs; the first is the default
ZERO_SHOT_DATASETS = ["food101", "pets", "flowers102", "dtd", "cars"]


def to_number(name: str, value: Any, kind: str = "a number") -> float:
    """``float(value)``, with an error message that names the key."""
    if not isinstance(value, bool):
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    raise ValueError(f"{name} must be {kind}, got {value!r}")


@dataclass
class Config:
    """All settings of one run. Every key of a config file must be a field of this class.

    ``method`` selects the row of the tables:
      ewc_ia3    IA3 trained on the stream with online EWC of strength ``ewc_lambda``;
      seq_ia3    the same without the penalty (``ewc_lambda`` is set to 0);
      joint_ia3  IA3 trained once on all classes together (one task, no penalty).

    ``objective`` selects the training loss of the ViT-B/16 runs; the CLIP runs do not use it. Both
    choices are evaluated with the nearest-class-mean head:
      prototype  the prototype loss of the paper (default);
      linear     cross-entropy through a linear head over the task's classes.
    """

    backbone: str  # "vit" (ViT-B/16, ImageNet-21k) or "clip" (CLIP ViT-B/16)
    dataset: str
    num_tasks: int
    epochs: int
    batch_size: int
    ewc_lambda: float
    method: str = "ewc_ia3"
    seed: int = 42
    max_tasks: int | None = None  # stop after this many tasks (quick checks)
    lr: float = 5e-4  # ViT: start of a cosine schedule, restarted at each task; CLIP: constant
    weight_decay: float = 1e-4
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    eps: float = 1e-8
    amp: bool = True  # bfloat16 autocast for training on GPUs
    num_workers: int = 4
    data_dir: str = "data"
    output_dir: str = "outputs"
    # ViT only
    checkpoint: str = "checkpoints/vit_base_patch16_224.augreg_in21k.safetensors"
    objective: str | None = None  # "prototype" (default) or "linear"
    proto_temperature: float = 0.07  # temperature of the prototype loss
    # CLIP only
    clip_model: str = "ViT-B/16"  # the only CLIP model tested
    clip_download_root: str | None = None
    prompt_template: str = "a good photo of a {}."
    zero_shot: bool = True  # zero-shot transfer after the last task, from <data_dir>/zero_shot
    zero_shot_datasets: list[str] = field(default_factory=lambda: list(ZERO_SHOT_DATASETS))
    zero_shot_template: str = "a photo of a {}."

    def __post_init__(self) -> None:
        if self.backbone not in {"vit", "clip"}:
            raise ValueError(f"backbone must be 'vit' or 'clip', got {self.backbone!r}")
        if self.dataset not in DATASET_DIRS:
            raise ValueError(f"dataset must be one of {sorted(DATASET_DIRS)}, got {self.dataset!r}")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.backbone == "clip":
            if self.objective is not None:
                raise ValueError("objective is an option of the ViT-B/16 runs; the CLIP runs do not use it")
        elif self.objective is None:
            self.objective = OBJECTIVES[0]
        elif self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {self.objective!r}")
        for name in ("lr", "weight_decay", "eps", "ewc_lambda", "proto_temperature"):
            setattr(self, name, to_number(name, getattr(self, name)))
        if not isinstance(self.betas, (list, tuple)) or len(self.betas) != 2:
            raise ValueError(f"betas must be a list of two numbers, got {self.betas!r}")
        self.betas = [to_number("betas", b) for b in self.betas]
        self.checkpoint = str(Path(self.checkpoint).expanduser())
        if self.clip_download_root is not None:
            self.clip_download_root = str(Path(self.clip_download_root).expanduser())
        for name in ("num_tasks", "epochs", "batch_size", "seed", "num_workers", "max_tasks"):
            value = getattr(self, name)
            if value is None and name == "max_tasks":
                continue
            number = to_number(name, value, "an integer")
            if not number.is_integer():
                raise ValueError(f"{name} must be an integer, got {value!r}")
            setattr(self, name, int(number))
        if (not isinstance(self.zero_shot_datasets, list) or not self.zero_shot_datasets
                or any(name not in ZERO_SHOT_DATASETS for name in self.zero_shot_datasets)):
            raise ValueError(f"zero_shot_datasets must be a non-empty list of names from {ZERO_SHOT_DATASETS}, "
                             f"got {self.zero_shot_datasets!r}")
        for name in ("amp", "zero_shot"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be true or false, got {getattr(self, name)!r}")
        if self.method != "ewc_ia3":
            self.ewc_lambda = 0.0
        if self.method == "joint_ia3":
            self.num_tasks = 1
            self.max_tasks = None  # a single task
        for name in ("lr", "proto_temperature"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        for name in ("ewc_lambda", "weight_decay", "eps", "seed", "num_workers"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if not all(0.0 <= b < 1.0 for b in self.betas):
            raise ValueError(f"betas must be in [0, 1), got {self.betas}")
        for name in ("num_tasks", "epochs", "batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if NUM_CLASSES[self.dataset] % self.num_tasks:
            raise ValueError(f"the {NUM_CLASSES[self.dataset]} classes of {self.dataset} cannot be split into "
                             f"{self.num_tasks} equal tasks")
        if NUM_CLASSES[self.dataset] // self.num_tasks < 2:
            raise ValueError(f"num_tasks={self.num_tasks} leaves one class per task of {self.dataset}; training needs "
                             "at least two")
        if self.backbone == "vit" and self.objective == "prototype" and self.batch_size < 2:
            raise ValueError("batch_size must be >= 2: the prototype loss compares the images of a minibatch")
        if self.max_tasks is not None and not 1 <= self.max_tasks <= self.num_tasks:
            raise ValueError(f"max_tasks must be in [1, {self.num_tasks}], got {self.max_tasks}")

    @property
    def data_root(self) -> Path:
        return Path(self.data_dir).expanduser() / DATASET_DIRS[self.dataset]

    @property
    def zero_shot_root(self) -> Path:
        return Path(self.data_dir).expanduser() / "zero_shot"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    """Read a YAML config and apply ``overrides`` (key -> value) on top of it."""
    with open(path) as f:
        values = yaml.safe_load(f) or {}
    values.update(overrides or {})
    known = {f.name for f in dataclasses.fields(Config)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"unknown config keys: {', '.join(unknown)} (the keys are the fields of Config in "
                         "ewc_ia3/config.py)")
    missing = sorted(f.name for f in dataclasses.fields(Config) if f.name not in values
                     and f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING)
    if missing:
        raise ValueError(f"missing config keys: {', '.join(missing)}")
    return Config(**values)


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """Parse ``key=value`` strings; values are read as YAML (numbers, booleans, null, lists)."""
    overrides = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--set takes key=value pairs, got {item!r}")
        try:
            overrides[key.strip()] = yaml.safe_load(value)
        except yaml.YAMLError:
            raise ValueError(f"--set {item}: the value is not valid YAML") from None
    return overrides
