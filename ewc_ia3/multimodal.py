"""EWC-IA3 on CLIP ViT-B/16 with CLIP's own image-text classifier (Table 2).

IA3 gates are added to both encoders. Each task is learned with the cross-entropy over the
image-text similarities of its classes; at test time an image is assigned to the seen class
whose text prompt is most similar. After the last task, zero-shot transfer is measured on
five datasets that the model was not trained on.
"""
from __future__ import annotations

import contextlib
import logging
import math
from typing import Sequence

import clip
import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .data import (
    build_datasets,
    class_names,
    clip_train_transform,
    make_loader,
    num_classes,
    seeded_generator,
    set_seed,
    task_classes,
)
from .ewc import OnlineEWC
from .ia3 import add_ia3_to_clip, ia3_parameters
from .metrics import StreamMetrics, task_accuracies
from .zero_shot import check_zero_shot_data, evaluate_zero_shot

log = logging.getLogger("ewc_ia3")
LOG_SCALE_LIMIT = 6.0


def normalize(x: torch.Tensor) -> torch.Tensor:
    """Scale each feature vector to unit length."""
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def clip_loss(model, images, labels, tokens, classes: Sequence[int], device) -> torch.Tensor:
    """Cross-entropy over CLIP's scaled image-text similarities to the classes of the task."""
    to_local = torch.full((max(classes) + 1,), -1, device=device, dtype=torch.long)
    to_local[torch.as_tensor(classes, device=device)] = torch.arange(len(classes), device=device)
    image = normalize(model.encode_image(images))
    text = normalize(model.encode_text(tokens))
    logits = model.logit_scale.exp() * image @ text.t()
    return F.cross_entropy(logits, to_local[labels])


@torch.no_grad()
def clamp_log_scales(modules) -> None:
    """Keep the log-scales within [-6, 6] (a safeguard; exp(6) is about 400).

    NaN values stay NaN, so that the check of the next loss stops the run.
    """
    for m in modules:
        m.log_scale.clamp_(-LOG_SCALE_LIMIT, LOG_SCALE_LIMIT)


def train_task(model, modules, ewc: OnlineEWC, loader, tokens, classes, cfg: Config, device, task: int,
               estimate_fisher: bool) -> None:
    """Train the IA3 adapters of both encoders on one task, with a fresh optimizer and a constant
    learning rate."""
    if estimate_fisher:
        ewc.start_fisher_estimation()
    optimizer = torch.optim.Adam(ia3_parameters(modules), lr=cfg.lr, betas=tuple(cfg.betas), eps=cfg.eps,
                                 weight_decay=cfg.weight_decay)
    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if cfg.amp and device.type == "cuda"
                else contextlib.nullcontext())
    model.train()
    for epoch in range(cfg.epochs):
        loss_sum, steps = 0.0, 0
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast:
                loss = clip_loss(model, images, labels, tokens, classes, device) + ewc.penalty()
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"task {task}, epoch {epoch + 1}: the loss is {loss_value}, so the run "
                                         "stops (its results would be wrong). Check the values changed with "
                                         "--set, such as lr or ewc_lambda, or train in float32 with "
                                         "--set amp=false.")
            loss.backward()
            optimizer.step()
            clamp_log_scales(modules)
            loss_sum += loss_value
            steps += 1
        log.info(f"task {task}/{cfg.num_tasks}, epoch {epoch + 1}/{cfg.epochs}: loss {loss_sum / max(1, steps):.4f}")
    if estimate_fisher:
        ewc.consolidate()


@torch.no_grad()
def predict(model, loader, text: torch.Tensor, classes: Sequence[int], device) -> tuple[np.ndarray, np.ndarray]:
    """Return the predicted and the true labels of all images of ``loader``.

    ``text`` holds the normalized text features of ``classes``, one row per class.
    """
    model.eval()
    class_ids = np.asarray(list(classes), dtype=np.int64)
    preds, labels = [], []
    for images, y in loader:
        image = normalize(model.encode_image(images.to(device, non_blocking=True)))
        preds.append(class_ids[torch.argmax(image @ text.t(), dim=1).cpu().numpy()])
        labels.append(y.numpy())
    return np.concatenate(preds), np.concatenate(labels)


def run(cfg: Config, device: torch.device) -> dict:
    """Learn the tasks of the stream one after another and evaluate after each of them.

    Returns the same results as ``ewc_ia3.vision.run`` and, with ``zero_shot: true``, the zero-shot
    accuracy on each of the five datasets and their mean, in %.
    """
    if cfg.zero_shot:
        check_zero_shot_data(cfg.zero_shot_root, cfg.zero_shot_datasets)
    set_seed(cfg.seed)
    model, eval_tf = clip.load(cfg.clip_model, device=device, jit=False, download_root=cfg.clip_download_root)
    if not cfg.amp:
        model.float()  # clip.load keeps float16 weights on GPUs; amp=false trains in float32
    model.eval()
    train_set, _, test_set = build_datasets(cfg.dataset, cfg.data_root, clip_train_transform(), eval_tf)
    names = class_names(cfg.dataset, train_set)
    for p in model.parameters():
        p.requires_grad = False
    modules = add_ia3_to_clip(model)
    model.to(device)
    log.info(f"IA3 parameters: {sum(m.dim for m in modules):,}")

    def tokenize(classes: Sequence[int]) -> torch.Tensor:
        return clip.tokenize([cfg.prompt_template.format(names[c]) for c in classes]).to(device)

    ewc = OnlineEWC(modules, cfg.ewc_lambda)
    metrics = StreamMetrics()
    tasks = task_classes(num_classes(train_set), cfg.num_tasks)
    generator = seeded_generator(cfg.seed)  # one generator for the whole stream
    seen: list[int] = []
    for t, classes in enumerate(tasks[: cfg.max_tasks], start=1):
        seen = sorted(set(seen) | set(classes))
        train_loader = make_loader(train_set, classes, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                                   shuffle=True, generator=generator)
        # The Fisher is only needed when later tasks follow (not for joint training). Seq-IA3 has no
        # penalty, but estimates it as well, so that its attention is computed in the same way as for
        # EWC-IA3 (see IA3MultiheadAttention).
        train_task(model, modules, ewc, train_loader, tokenize(classes), classes, cfg, device, t,
                   estimate_fisher=cfg.num_tasks > 1)

        test_loader = make_loader(test_set, seen, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                                  shuffle=False, generator=seeded_generator(cfg.seed))
        with torch.no_grad():
            text = normalize(model.encode_text(tokenize(seen)))
        preds, labels = predict(model, test_loader, text, seen, device)
        avg_acc, avg_forgetting = metrics.update(task_accuracies(labels, preds, tasks[:t]))
        log.info(f"after task {t}/{cfg.num_tasks}: A_t = {100 * avg_acc:.2f}%, F_t = {100 * avg_forgetting:.2f}%")

    results = {"final_avg_accuracy": 100 * avg_acc, "final_avg_forgetting": 100 * avg_forgetting,
               "accuracy_matrix": metrics.matrix}
    if cfg.zero_shot:
        zero_shot = evaluate_zero_shot(
            model, clip.tokenize, root=cfg.zero_shot_root, names=cfg.zero_shot_datasets,
            transform=eval_tf, template=cfg.zero_shot_template, batch_size=cfg.batch_size,
            num_workers=cfg.num_workers, device=device,
        )
        results["zero_shot_accuracy"] = {k: 100 * v for k, v in zero_shot.items()}
        results["zero_shot_average"] = 100 * float(np.mean(list(zero_shot.values())))
        log.info("zero-shot: " + ", ".join(f"{k} {100 * v:.2f}%" for k, v in zero_shot.items()))
    return results
