"""Online EWC on the IA3 log-scales.

While learning task t, the loss is

    L_t(a) = l_t(a) + (lambda / 2) * sum_i F_i * (a_i - a*_i)^2,

where l_t is the loss of task t, a* are the log-scales at the end of task t-1 (the anchor)
and F is the consolidated diagonal Fisher: the sum of the per-task Fisher estimates of tasks
1, ..., t-1.

The Fisher of task t is estimated while task t is learned. At every training step, each IA3
gate squares the per-example scores of its log-scales (per class prompt in CLIP's text encoder;
see ``ewc_ia3.ia3``). At the end of the task, their average over all examples and steps is added
to F.
"""
from __future__ import annotations

from typing import Sequence

import torch

from .ia3 import FisherAccumulator, IA3Module


class OnlineEWC:
    """Online EWC penalty, Fisher consolidation and anchor for a list of IA3 modules.

    ``modules`` is the list that ``add_ia3_to_vit`` or ``add_ia3_to_clip`` returns, and ``strength``
    is lambda, the strength of the penalty (``ewc_lambda`` in the configs). For each task, call
    ``start_fisher_estimation()`` before its first step, add ``penalty()`` to the task loss at every
    step, and call ``consolidate()`` after its last step. The Fisher estimate assumes that the task
    loss is a mean over the batch and is not scaled before ``backward()``: a summed loss multiplies
    it by the square of the batch size, and a ``GradScaler`` by the square of the loss scale.
    """

    def __init__(self, modules: Sequence[IA3Module], strength: float) -> None:
        self.modules = list(modules)
        if not self.modules:
            raise ValueError("no IA3 modules: pass the list that add_ia3_to_vit() or add_ia3_to_clip() returns")
        self.strength = float(strength)
        self.fisher = [torch.zeros_like(m.log_scale.detach()) for m in self.modules]
        self.anchor = [m.log_scale.detach().clone() for m in self.modules]

    def penalty(self) -> torch.Tensor:
        """(lambda / 2) * sum_i F_i (a_i - a*_i)^2 over all IA3 modules."""
        zero = self.modules[0].log_scale.new_zeros(())
        if self.strength <= 0.0:
            return zero
        penalty = zero
        for module, fisher, anchor in zip(self.modules, self.fisher, self.anchor, strict=True):
            a = module.log_scale
            penalty = penalty + torch.sum(fisher.to(a) * (a - anchor.to(a)).square())
        return 0.5 * self.strength * penalty

    def start_fisher_estimation(self) -> None:
        """Attach a fresh Fisher accumulator to every IA3 module for the current task.

        Until ``consolidate()``, every backward pass adds the scores of its examples to the task's
        Fisher, and every forward pass with gradients enabled counts its examples: run any
        evaluation in between under ``torch.no_grad()``.
        """
        if any(m.fisher is not None for m in self.modules):
            raise RuntimeError("call consolidate() at the end of each task, before start_fisher_estimation() "
                               "for the next one")
        if not all(m.log_scale.requires_grad for m in self.modules):
            raise RuntimeError("the IA3 log-scales are frozen: freeze the model's own parameters before "
                               "add_ia3_to_vit() or add_ia3_to_clip(), not after")
        for module in self.modules:
            module.fisher = FisherAccumulator(module.dim, module.log_scale.device)

    @torch.no_grad()
    def consolidate(self) -> None:
        """End of task: add the task's Fisher to F and move the anchor to the current log-scales."""
        for module, fisher, anchor in zip(self.modules, self.fisher, self.anchor, strict=True):
            accumulator = module.fisher
            if accumulator is None:
                raise RuntimeError("call start_fisher_estimation() before consolidate()")
            module.fisher = None
            a = module.log_scale
            task_fisher = accumulator.sq_sum.to(a) / torch.clamp(accumulator.count, min=1.0).to(a)
            fisher.add_(task_fisher.to(fisher))
            anchor.copy_(a.detach().to(anchor))
