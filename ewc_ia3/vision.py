"""EWC-IA3 on ViT-B/16 (ImageNet-21k) with a nearest-class-mean head: the README's updated Table 1.

Each task is learned with the prototype loss or with the cross-entropy through a linear head
over its classes (``objective`` in the config). After each task, the mean feature of each new
class is stored; at test time an image is assigned to the seen class whose mean is most similar.
"""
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
LINEAR_HEAD_INIT_STD = 1e-3  # standard deviation of the initial weights of the linear head


def load_vit(checkpoint: str) -> nn.Module:
    """Frozen ViT-B/16 pretrained on ImageNet-21k; its classification head is removed."""
    model = timm.create_model(VIT_NAME, pretrained=False)
    state = load_file(checkpoint) if checkpoint.endswith(".safetensors") else torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.head = nn.Identity()
    for p in model.parameters():
        p.requires_grad = False
    return model


def cls_features(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Final feature of the class token of each image."""
    return model.forward_features(images)[:, 0]


def prototype_logits(features: torch.Tensor, labels: torch.Tensor, classes: Sequence[int],
                     temperature: float) -> torch.Tensor:
    """Cosine similarities to the class prototypes of the minibatch, divided by the temperature.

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


class LinearHead(nn.Module):
    """Linear classification head over the classes of one task (``objective: linear``).

    A new head is drawn for each task and discarded after it; evaluation always uses the
    nearest-class-mean head.
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.linear(features, self.weight, self.bias)


def new_linear_head(in_features: int, classes: Sequence[int], device: torch.device) -> LinearHead:
    """A linear head for the classes of a new task: weights from N(0, 0.001^2), zero biases.

    The weights are drawn for a layer over every class seen so far, and the task's rows are kept.
    The runs of the README's updated Table 1 used one layer that grew with each task; drawing the
    weights this way uses the same random numbers, so those runs are reproduced exactly.
    """
    layer = nn.Linear(in_features, max(classes) + 1, device=device)
    nn.init.normal_(layer.weight, std=LINEAR_HEAD_INIT_STD)
    rows = torch.as_tensor(list(classes), device=device)
    return LinearHead(layer.weight.detach()[rows].clone(), torch.zeros(len(rows), device=device))


def local_labels(labels: torch.Tensor, classes: Sequence[int]) -> torch.Tensor:
    """Replace each label by its position in ``classes``, the sorted classes of the task."""
    class_ids = torch.as_tensor(list(classes), device=labels.device, dtype=torch.long)
    return torch.searchsorted(class_ids, labels)


@torch.no_grad()
def extract(model: nn.Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Return the features and the labels of all images of ``loader``."""
    model.eval()
    features, labels = [], []
    for images, y in loader:
        features.append(cls_features(model, images.to(device, non_blocking=True)).cpu().to(torch.float32))
        labels.append(y.to(torch.int64))
    return torch.cat(features).numpy(), torch.cat(labels).numpy()


def train_task(model, modules, ewc: OnlineEWC, loader, classes, cfg: Config, device, task: int,
               estimate_fisher: bool, head: LinearHead | None = None) -> None:
    """Train the IA3 adapter (and ``head``, with ``objective: linear``) on one task.

    The optimizer and the learning-rate schedule start afresh at each task. The learning rate
    follows a cosine from ``cfg.lr`` toward 0 over the task's epochs, updated once per epoch.
    """
    if estimate_fisher:
        ewc.start_fisher_estimation()
    parameters = ia3_parameters(modules) + ([] if head is None else list(head.parameters()))
    optimizer = torch.optim.Adam(parameters, lr=cfg.lr, betas=tuple(cfg.betas), eps=cfg.eps,
                                 weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if cfg.amp and device.type == "cuda"
                else contextlib.nullcontext())
    model.train()
    for epoch in range(cfg.epochs):
        loss_sum, correct, seen, steps = 0.0, 0, 0, 0
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if head is None and torch.unique(labels).numel() < 2:  # the prototype loss needs two classes
                continue
            optimizer.zero_grad(set_to_none=True)
            with autocast:
                features = cls_features(model, images)
                if head is None:
                    logits = prototype_logits(features, labels, classes, cfg.proto_temperature)
                else:
                    logits = head(features)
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
                 f"loss {loss_sum / max(1, steps):.4f}, train accuracy {100 * correct / max(1, seen):.2f}%, "
                 f"learning rate {optimizer.param_groups[0]['lr']:.2e}")
        scheduler.step()
    if estimate_fisher:
        ewc.consolidate()


def run(cfg: Config, device: torch.device) -> dict:
    """Learn the tasks of the stream one after another and evaluate after each of them.

    Returns A_T and F_T in %, and ``accuracy_matrix``: its row t holds the accuracies (between 0
    and 1) on tasks 1, ..., t after learning task t.
    """
    set_seed(cfg.seed)
    train_tf, eval_tf = vit_transforms(cfg.dataset)
    train_set, train_eval_set, test_set = build_datasets(cfg.dataset, cfg.data_root, train_tf, eval_tf)
    model = load_vit(cfg.checkpoint)
    modules = add_ia3_to_vit(model)
    model.to(device)
    log.info(f"IA3 parameters: {sum(m.dim for m in modules):,}")

    ewc = OnlineEWC(modules, cfg.ewc_lambda)
    ncm = NearestClassMean()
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

        linear_head = new_linear_head(model.num_features, classes, device) if cfg.objective == "linear" else None
        # The Fisher is only needed when later tasks follow (not for joint training).
        train_task(model, modules, ewc, train_loader, classes, cfg, device, t, estimate_fisher=cfg.num_tasks > 1,
                   head=linear_head)

        ncm.add_classes(*extract(model, proto_loader, device))
        features, labels = extract(model, test_loader, device)
        accuracies = task_accuracies(labels, ncm.predict(features, seen), tasks[:t])
        avg_acc, avg_forgetting = metrics.update(accuracies)
        log.info(f"after task {t}/{cfg.num_tasks}: A_t = {100 * avg_acc:.2f}%, F_t = {100 * avg_forgetting:.2f}%")

    return {"final_avg_accuracy": 100 * avg_acc, "final_avg_forgetting": 100 * avg_forgetting,
            "accuracy_matrix": metrics.matrix}
