"""Online EWC on the IA3 log-scales.

While learning task t, the loss is

    L_t(a) = l_t(a) + (lambda / 2) * sum_i F_i * (a_i - a*_i)^2,

where l_t is the loss of task t, a* are the log-scales at the end of task t-1 (the anchor)
and F is the consolidated diagonal Fisher: the sum of the per-task Fisher estimates of tasks
1, ..., t-1.

The Fisher of task t is estimated while task t is learned. At every training step each IA3
gate squares the per-example scores of its log-scales (see ``ewc_ia3.ia3``); at the end of the
task their average over all examples and steps is added to F.
"""
from __future__ import annotations

from typing import Sequence

import torch

from .ia3 import FisherAccumulator, IA3Module


class OnlineEWC:
    """Online EWC penalty, Fisher consolidation and anchor for a list of IA3 modules."""

    def __init__(self, modules: Sequence[IA3Module], strength: float) -> None:
        self.modules = list(modules)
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
        """Attach a fresh Fisher accumulator to every IA3 module for the current task."""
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
