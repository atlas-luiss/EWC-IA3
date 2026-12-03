"""EWC-IA3 on ViT-B/16 (ImageNet-21k) with a nearest-class-mean head (Table 1)."""
from __future__ import annotations

import contextlib
import logging
import math
from typing import Sequence

import numpy as np
import timm
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from .config import Config
from .data import build_datasets, make_loader, num_classes, seeded_generator, set_seed, task_classes, vit_transforms
from .ewc import OnlineEWC
from .ia3 import add_ia3_to_vit, ia3_parameters
from .metrics import NearestClassMean, StreamMetrics, task_accuracies

log = logging.getLogger("ewc_ia3")
VIT_NAME = "vit_base_patch16_224.augreg_in21k"


def load_vit(checkpoint: str) -> nn.Module:
    """Frozen ViT-B/16 pre-trained on ImageNet-21k; its classification head is removed."""
    model = timm.create_model(VIT_NAME, pretrained=False)
    state = load_file(checkpoint) if checkpoint.endswith(".safetensors") else torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.head = nn.Identity()
    for p in model.parameters():
        p.requires_grad = False
    return model


def cls_features(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    return model.forward_features(images)[:, 0]


def prototype_logits(features: torch.Tensor, labels: torch.Tensor, classes: Sequence[int],
                     temperature: float) -> torch.Tensor:
    """Cosine similarities to the class prototypes of the mini-batch, divided by the temperature.

    The prototype of a class is the mean of the normalized features of its examples in the
    batch. An example is compared with the prototype of its own class computed without itself,
    unless it is the only example of that class. Classes absent from the batch get a zero
    prototype, so their similarity is 0.
    """
    features = F.normalize(features, dim=1)
    prototypes = []
    for c in torch.as_tensor(list(classes), device=features.device, dtype=torch.long):
        mask = labels == c
        if not bool(mask.any()):
            prototypes.append(features.new_zeros(features.shape))
            continue
        members = features[mask]
        if members.shape[0] > 1:
            total = members.sum(dim=0, keepdim=True)
            leave_one_out = (total - features) / float(members.shape[0] - 1)
            prototypes.append(torch.where(mask[:, None], leave_one_out, total / float(members.shape[0])))
        else:
            prototypes.append(members.mean(dim=0, keepdim=True).expand_as(features))
    prototypes = F.normalize(torch.stack(prototypes, dim=1), dim=2)
    return torch.sum(features[:, None, :] * prototypes, dim=2) / float(temperature)


def local_labels(labels: torch.Tensor, classes: Sequence[int]) -> torch.Tensor:
    class_ids = torch.as_tensor(list(classes), device=labels.device, dtype=torch.long)
    return torch.searchsorted(class_ids, labels)


@torch.no_grad()
def extract(model: nn.Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    features, labels = [], []
    for images, y in loader:
        features.append(cls_features(model, images.to(device, non_blocking=True)).cpu().to(torch.float32))
        labels.append(y.to(torch.int64))
    return torch.cat(features).numpy(), torch.cat(labels).numpy()


def train_task(model, modules, ewc: OnlineEWC, loader, classes, cfg: Config, device, task: int,
               estimate_fisher: bool) -> None:
    if estimate_fisher:
        ewc.start_fisher_estimation()
    optimizer = torch.optim.Adam(ia3_parameters(modules), lr=cfg.lr, betas=tuple(cfg.betas), eps=cfg.eps,
                                 weight_decay=cfg.weight_decay)
    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if cfg.amp and device.type == "cuda"
                else contextlib.nullcontext())
    model.train()
    for epoch in range(cfg.epochs):
        loss_sum, correct, seen, steps = 0.0, 0, 0, 0
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if torch.unique(labels).numel() < 2:  # the prototype loss needs two classes in the batch
                continue
            optimizer.zero_grad(set_to_none=True)
            with autocast:
                logits = prototype_logits(cls_features(model, images), labels, classes, cfg.proto_temperature)
                loss = F.cross_entropy(logits, local_labels(labels, classes)) + ewc.penalty()
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"task {task}, epoch {epoch + 1}: the loss is {loss_value}, so the run "
                                         "stops (its results would be wrong). Check the values changed with "
                                         "--set, such as lr or ewc_lambda, or train in float32 with "
                                         "--set amp=false.")
            loss.backward()
            optimizer.step()
            loss_sum += loss_value
            correct += int((torch.argmax(logits, dim=1) == local_labels(labels, classes)).sum())
            seen += int(labels.numel())
            steps += 1
        log.info(f"task {task}/{cfg.num_tasks}, epoch {epoch + 1}/{cfg.epochs}: "
                 f"loss {loss_sum / max(1, steps):.4f}, train accuracy {100 * correct / max(1, seen):.2f}%")
    if estimate_fisher:
        ewc.consolidate()


def run(cfg: Config, device: torch.device) -> dict:
    set_seed(cfg.seed)
    train_tf, eval_tf = vit_transforms()
    train_set, train_eval_set, test_set = build_datasets(cfg.dataset, cfg.data_root, train_tf, eval_tf)
    model = load_vit(cfg.checkpoint)
    modules = add_ia3_to_vit(model)
    model.to(device)
    log.info(f"IA3 parameters: {sum(m.dim for m in modules):,}")

    ewc = OnlineEWC(modules, cfg.ewc_lambda)
    head = NearestClassMean()
    metrics = StreamMetrics()
    tasks = task_classes(num_classes(train_set), cfg.num_tasks)
    seen: list[int] = []
    loader_args = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    for t, classes in enumerate(tasks[: cfg.max_tasks], start=1):
        seen = sorted(set(seen) | set(classes))
        # Each loader gets its own generator, seeded with the run's seed.
        train_loader = make_loader(train_set, classes, shuffle=True, generator=seeded_generator(cfg.seed),
                                   **loader_args)
        proto_loader = make_loader(train_eval_set, classes, shuffle=False, generator=seeded_generator(cfg.seed),
                                   **loader_args)
        test_loader = make_loader(test_set, seen, shuffle=False, generator=seeded_generator(cfg.seed), **loader_args)

        # The Fisher is only needed when later tasks follow (not for joint training).
        train_task(model, modules, ewc, train_loader, classes, cfg, device, t, estimate_fisher=cfg.num_tasks > 1)

        head.add_classes(*extract(model, proto_loader, device))
        features, labels = extract(model, test_loader, device)
        accuracies = task_accuracies(labels, head.predict(features, seen), tasks[:t])
        avg_acc, avg_forgetting = metrics.update(accuracies)
        log.info(f"after task {t}/{cfg.num_tasks}: A_t = {100 * avg_acc:.2f}%, F_t = {100 * avg_forgetting:.2f}%")

    return {"final_avg_accuracy": 100 * avg_acc, "final_avg_forgetting": 100 * avg_forgetting,
            "accuracy_matrix": metrics.matrix}
