"""IA3 adapters: learned per-channel scales on the activations of a frozen Transformer.

An IA3 gate rescales channel i of an activation h by exp(a_i). The log-scales a are the only
trainable parameters; they start at zero, so the adapted model starts as the pre-trained one.
In every Transformer block we gate the query, key and value outputs, the output of the
attention projection, the hidden activation of the feed-forward network (after its
non-linearity) and the output of the feed-forward network. This gives 82,944 parameters on
ViT-B/16 and 138,240 on CLIP ViT-B/16 (image and text encoders).

Because a_i enters multiplicatively, the gradient of a loss with respect to a_i is
sum_p h'_{p,i} * dL/dh'_{p,i}, where h' = exp(a) * h is the gated activation and p runs over the
positions (tokens) that share a_i. Each gate evaluates this sum separately for every example n
of the batch, from the activation gradients of an ordinary backward pass, and multiplies it by
the batch size: the result is the gradient of example n's own loss whenever that loss depends
only on example n's activations. Squared and averaged, these scores give the diagonal Fisher
estimate of each task: see ``FisherAccumulator`` and ``ewc_ia3.ewc``.
"""
from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn


class FisherAccumulator:
    """Running sums for the diagonal Fisher of one IA3 module during one task.

    ``sq_sum[i]`` adds up the squared per-example scores of a_i, and ``count`` adds up the
    number of examples that produced them.
    """

    def __init__(self, dim: int, device: torch.device) -> None:
        self.sq_sum = torch.zeros(dim, device=device)
        self.count = torch.zeros((), device=device)

    def add_examples(self, num: int) -> None:
        with torch.no_grad():
            self.count.add_(float(num))

    def watch(self, gated: torch.Tensor, offset: int, batch_dim: int) -> None:
        """Add the squared per-example scores of ``gated`` to ``sq_sum[offset:]`` in backward.

        ``gated`` holds the gated activation h' with channels in its last dimension and
        examples in ``batch_dim``. The hook receives dL/dh' of the batch-mean loss.
        """
        activation = gated.detach()
        dim = int(gated.shape[-1])
        reduce_dims = tuple(d for d in range(gated.dim()) if d not in (batch_dim, gated.dim() - 1))

        def hook(grad: torch.Tensor) -> None:
            # Multiply in the activation's dtype and sum over positions in float32.
            score = (activation * grad.detach()).sum(dim=reduce_dims, dtype=torch.float32)
            # The loss is a mean over the batch; rescale to per-example gradients.
            batch_size = int(activation.shape[batch_dim])
            score = score * float(batch_size)
            sq = score.square().sum(dim=0)
            sq.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            with torch.no_grad():
                self.sq_sum[offset : offset + dim].add_(sq.to(self.sq_sum))

        gated.register_hook(hook)


class IA3Module(nn.Module):
    """Base class: one log-scale vector for the gates of a wrapped module.

    ``batch_dim`` is the example dimension of the gated activations: 0 in timm's ViT
    ([batch, tokens, channels]) and 1 in CLIP ([sequence, batch, channels]).
    """

    def init_log_scale(self, dim: int, device: torch.device | None, batch_dim: int) -> None:
        self.dim = int(dim)
        self.batch_dim = int(batch_dim)
        self.log_scale = nn.Parameter(torch.zeros(self.dim, device=device))
        self.fisher: FisherAccumulator | None = None

    def gate(self, offset: int, log_scale: torch.Tensor, activation: torch.Tensor) -> torch.Tensor:
        """Return exp(log_scale) * activation and, while a Fisher accumulator is attached,
        register the hook that collects its per-example scores."""
        scale = torch.exp(log_scale).to(device=activation.device, dtype=activation.dtype)
        gated = activation * scale
        if self.fisher is not None and gated.requires_grad:
            self.fisher.watch(gated, offset, self.batch_dim)
        return gated

    def count_examples(self, activation: torch.Tensor) -> None:
        if self.fisher is not None and torch.is_grad_enabled():
            self.fisher.add_examples(int(activation.shape[self.batch_dim]))


class IA3Linear(IA3Module):
    """Gates the output channels of a frozen linear layer."""

    def __init__(self, base: nn.Linear, batch_dim: int = 0) -> None:
        super().__init__()
        self.base = base
        self.init_log_scale(base.out_features, base.weight.device, batch_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        self.count_examples(y)
        return self.gate(0, self.log_scale, y)


class IA3Activation(IA3Module):
    """Gates the output of a non-linearity, i.e., the hidden activation of a feed-forward network."""

    def __init__(self, base: nn.Module, dim: int, device: torch.device | None, batch_dim: int = 0) -> None:
        super().__init__()
        self.base = base
        self.init_log_scale(dim, device, batch_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        self.count_examples(y)
        return self.gate(0, self.log_scale, y)


class IA3MultiheadAttention(IA3Module):
    """CLIP's self-attention with gates on the query, key, value and output channels.

    CLIP uses ``nn.MultiheadAttention`` with packed input projections and sequence-first
    tensors [sequence, batch, channels]. Without a Fisher accumulator, the q/k/v scales are
    folded into the packed projection, and PyTorch's ``multi_head_attention_forward``
    computes the attention. With an accumulator, an explicit computation exposes the gated
    q, k, v and output activations. The two paths compute the same function (up to
    floating-point rounding).
    """

    def __init__(self, base: nn.MultiheadAttention) -> None:
        super().__init__()
        if base.batch_first or base.in_proj_weight is None or base.bias_k is not None or base.add_zero_attn:
            raise ValueError("Expected CLIP's sequence-first self-attention with packed projections.")
        self.base = base
        self.embed_dim = int(base.embed_dim)
        self.init_log_scale(4 * self.embed_dim, base.in_proj_weight.device, batch_dim=1)

    def forward(self, query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None,
                average_attn_weights=True, is_causal=False):
        if key_padding_mask is not None:
            raise ValueError("key_padding_mask is not supported.")
        if self.fisher is not None:
            return self._forward_explicit(query, key, value, attn_mask, is_causal)
        return self._forward_fused(query, key, value, need_weights, attn_mask, average_attn_weights, is_causal)

    def _forward_fused(self, query, key, value, need_weights, attn_mask, average_attn_weights, is_causal):
        e = self.embed_dim
        log_scale = self.log_scale
        q_scale, k_scale, v_scale = torch.split(log_scale[: 3 * e], e, dim=0)
        qkv_scale = torch.cat((torch.exp(q_scale), torch.exp(k_scale), torch.exp(v_scale)), dim=0).to(
            device=self.base.in_proj_weight.device, dtype=self.base.in_proj_weight.dtype
        )
        in_proj_weight = self.base.in_proj_weight * qkv_scale[:, None]
        in_proj_bias = self.base.in_proj_bias * qkv_scale
        out, weights = F.multi_head_attention_forward(
            query, key, value, self.base.embed_dim, self.base.num_heads,
            in_proj_weight, in_proj_bias, None, None, False, self.base.dropout,
            self.base.out_proj.weight, self.base.out_proj.bias,
            training=self.training, need_weights=need_weights, attn_mask=attn_mask,
            average_attn_weights=average_attn_weights, is_causal=is_causal,
        )
        out_scale = torch.exp(log_scale[3 * e :]).to(device=out.device, dtype=out.dtype)
        return out * out_scale, weights

    def _forward_explicit(self, query, key, value, attn_mask, is_causal):
        if attn_mask is not None and not attn_mask.is_floating_point():
            raise ValueError("Expected an additive (floating-point) attention mask.")
        e = self.embed_dim
        heads = int(self.base.num_heads)
        weight, bias = self.base.in_proj_weight, self.base.in_proj_bias
        q = F.linear(query, weight[:e], bias[:e])
        k = F.linear(key, weight[e : 2 * e], bias[e : 2 * e])
        v = F.linear(value, weight[2 * e :], bias[2 * e :])
        self.count_examples(q)
        log_scale = self.log_scale
        q = self.gate(0, log_scale[:e], q)
        k = self.gate(e, log_scale[e : 2 * e], k)
        v = self.gate(2 * e, log_scale[2 * e : 3 * e], v)

        length, batch, _ = q.shape

        def split_heads(t: torch.Tensor) -> torch.Tensor:  # [seq, batch, e] -> [batch, heads, seq, e / heads]
            return t.reshape(t.shape[0], batch, heads, e // heads).permute(1, 2, 0, 3)

        attn = F.scaled_dot_product_attention(
            split_heads(q), split_heads(k), split_heads(v),
            attn_mask=attn_mask.to(q.dtype) if attn_mask is not None else None,
            dropout_p=float(self.base.dropout) if self.training else 0.0,
            is_causal=is_causal,
        )
        attn = attn.permute(2, 0, 1, 3).reshape(length, batch, e)
        out = F.linear(attn, self.base.out_proj.weight, self.base.out_proj.bias)
        return self.gate(3 * e, log_scale[3 * e :], out), None


def add_ia3_to_vit(model: nn.Module) -> list[IA3Module]:
    """Add IA3 gates to every block of a timm Vision Transformer."""
    for block in model.blocks:
        block.attn.qkv = IA3Linear(block.attn.qkv)
        block.attn.proj = IA3Linear(block.attn.proj)
        block.mlp.act = IA3Activation(block.mlp.act, block.mlp.fc1.out_features, block.mlp.fc1.weight.device)
        block.mlp.fc2 = IA3Linear(block.mlp.fc2)
    return ia3_modules(model)


def add_ia3_to_clip(model: nn.Module) -> list[IA3Module]:
    """Add IA3 gates to every block of both CLIP encoders (``visual`` and the text ``transformer``)."""
    for encoder in (model.visual.transformer, model.transformer):
        for block in encoder.resblocks:
            block.attn = IA3MultiheadAttention(block.attn)
            mlp = block.mlp
            mlp.gelu = IA3Activation(mlp.gelu, mlp.c_fc.out_features, mlp.c_fc.weight.device, batch_dim=1)
            mlp.c_proj = IA3Linear(mlp.c_proj, batch_dim=1)
    return ia3_modules(model)


def ia3_modules(model: nn.Module) -> list[IA3Module]:
    return [m for m in model.modules() if isinstance(m, IA3Module)]


def ia3_parameters(modules: Iterable[IA3Module]) -> list[nn.Parameter]:
    return [m.log_scale for m in modules]
