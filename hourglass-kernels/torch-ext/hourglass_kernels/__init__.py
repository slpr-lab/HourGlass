# Copyright 2026 The HourGlass Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CUDA operators for HourGlass inference, built with kernel-builder.

Each operator stands in for a short chain of PyTorch operations of the HourGlass decoder, or of the MOSS
audio codec the processor runs, and is written to return the same bits as that chain on one stack: PyTorch
2.11 built for CUDA 12.8, a GPU of compute capability 9.0, and this package compiled by nvcc 12.8.93 without
fast math. Off that stack the bits may differ, so the HourGlass code enables these operators only on it.

The decoder's operators (``rms_norm``, ``residual_rms_norm``, ``swiglu``, ``rotary`` and ``choice``) take
float32 or bfloat16 tensors of rank 1 to 4; the codec's (``rope_interleaved`` and ``scale_residual``) take
float32 tensors only. All take tensors on one CUDA device and run inference only (no autograd). They are
written never to synchronise with the host, so that they can be recorded in a CUDA graph.
"""

from __future__ import annotations

import torch

from ._ops import ops

__all__ = [
    "choice", "residual_rms_norm", "rms_norm", "rope_interleaved", "rotary", "scale_residual", "swiglu"
]


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``F.rms_norm(x, (D,), weight, eps)``.

    Args:
        x: Input. Shape: (..., D)
        weight: Per-channel weight, the dtype of ``x``. Shape: (D,)
        eps: Added to the mean square.
    Returns:
        Contiguous, the shape and dtype of ``x``.
    """
    return ops.rms_norm(x, weight, eps)


def residual_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``h = x + residual``, then ``F.rms_norm(h, (D,), weight, eps)``.

    Args:
        x: Residual stream. Shape: (..., D)
        residual: The update added to it. Shape: (..., D)
        weight: Per-channel weight of the norm. Shape: (D,)
        eps: Added to the mean square.
    Returns:
        ``(h, normed)``, both contiguous, in the promoted dtype of ``x`` and ``residual``.
    """
    return ops.residual_rms_norm(x, residual, weight, eps)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """``F.silu(gate) * up``.

    Args:
        gate: Gate projection. Shape: (..., F)
        up: Up projection, the shape and dtype of ``gate``. Shape: (..., F)
    Returns:
        The shape and dtype of ``gate``.
    """
    return ops.swiglu(gate, up)


def rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotary position embedding: ``x * cos + rotate_half(x) * sin`` for ``x`` in ``q`` and ``k``.

    The tables are cast to the dtype of ``q`` first; channel ``i`` pairs with channel ``i + D/2``.

    Args:
        q: Queries. Shape: (B, H, L, D)
        k: Keys. Shape: (B, Hkv, L, D)
        cos: Cosines. Shape: (B, L, D)
        sin: Sines. Shape: (B, L, D)
    Returns:
        ``(q, k)`` rotated, contiguous, shapes and dtypes unchanged.
    """
    return ops.rotary(q, k, cos, sin)


def choice(
    cond: torch.Tensor, uncond: torch.Tensor | None, vocab: int, cfg_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy token per cell under classifier-free guidance, and its log-probability.

    ``guided = cond + cfg_scale * (cond - uncond)`` (``cond`` alone when ``uncond`` is ``None``) over the
    first ``vocab`` columns, then ``log_softmax(guided.float())``, its argmax and the log-probability there.

    Args:
        cond: Conditional logits. Shape: (B, T, Q, V)
        uncond: Unconditional logits of the same shape and dtype, or ``None``.
        vocab: Columns to choose from, at most V.
        cfg_scale: Guidance scale.
    Returns:
        ``(tokens, scores)``: int64 token ids and float32 log-probabilities. Shape: (B, T, Q) each
    """
    return ops.choice(cond, uncond, vocab, cfg_scale)


def rope_interleaved(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The codec's rotary embedding: ``torch.stack([r * cos - m * sin, r * sin + m * cos], dim=-1)`` flattened
    over its last two dimensions, for ``x`` in ``q`` and ``k``, where ``r = x[..., 0::2]`` and
    ``m = x[..., 1::2]``.

    Channel ``2i`` pairs with channel ``2i + 1``. Float32 only.

    Args:
        q: Queries, with a contiguous last dimension. Shape: (B, H, T, D)
        k: Keys, the shape of ``q``, with a contiguous last dimension. Shape: (B, H, T, D)
        cos: Cosines, contiguous. Shape: (B, 1, T, D/2)
        sin: Sines, contiguous. Shape: (B, 1, T, D/2)
    Returns:
        ``(q, k)`` rotated, contiguous. Shape: (B, H, T, D) each
    """
    return ops.rope_interleaved(q, k, cos, sin)


def scale_residual(x: torch.Tensor, scale: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
    """The codec's residual add after a layer scale: ``x + scale * update``. Float32 only.

    It takes contiguous tensors and returns a contiguous one, so the HourGlass codec code calls it only where
    the residual stream ``x`` and ``update`` are contiguous; elsewhere it runs the codec's own expression.

    Args:
        x: Residual stream, contiguous. Shape: (..., C)
        scale: Per-channel scale, contiguous. Shape: (C,)
        update: The update, contiguous, the shape of ``x``. Shape: (..., C)
    Returns:
        Contiguous, the shape of ``x``.
    """
    return ops.scale_residual(x, scale, update)
