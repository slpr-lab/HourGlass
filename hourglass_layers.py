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
#
# Portions of this file are adapted from other projects licensed under the Apache License, Version 2.0:
#
# - BypassGate follows the bypass module of ZipVoice's Zipformer, and ResampleTap the arrangement of its
#   downsampled encoder stacks around that module (zipvoice/models/modules/zipformer.py of
#   https://github.com/k2-fsa/ZipVoice), Copyright 2022-2024 Xiaomi Corp. (authors: Daniel Povey,
#   Zengwei Yao, Wei Kang, Han Zhu);
# - the layout of FreeCodecEmbedding and FreeCodecHeads (one table for all codec levels with per-level
#   offsets, one output layer for all levels) follows OmniVoice's model code (omnivoice/models/omnivoice.py
#   of https://github.com/k2-fsa/OmniVoice), Copyright 2026 Xiaomi Corp. (authors: Han Zhu);
# - ConvModule is adapted from the convolution module of DELTA-TTS (delta_tts/model.py of
#   https://github.com/slpr-lab/DELTA-TTS), Copyright 2026 Junwon Moon, changed here to an RMS norm as its
#   first norm, an inner width of bottleneck_ratio times the model width, padded frames zeroed before the
#   depthwise convolution and on the branch output, and no dropout. That module follows the convolution
#   module of the Conformer as described in "Conformer: Convolution-augmented Transformer for Speech
#   Recognition" (https://arxiv.org/abs/2005.08100).
"""Layers of the HourGlass backbone and its audio input and output.

A sequence is one text prefix followed by audio frames. The backbone has five stages; the audio part of
stages whose rate is below the 80 ms frame grid is a round trip off the full-rate stream: average-pooled
down, run through the stage's blocks, interpolated back up, and mixed with the full-rate stream by a
learned per-channel gate. The text prefix is never resampled.

While a decode runs with ``use_kernels=True`` and the CUDA kernels loaded (``hourglass_kernels_loader``),
the kernel operators are attached as ``_kernel_ops`` to every :class:`RMSNorm`, :class:`SwiGLUMLP`,
:class:`SelfAttention` and :class:`DLLMBlock`, which then call them in place of the PyTorch operations
they stand in for. Without them (the class default ``None``) every layer runs PyTorch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

__all__ = [
    "BypassGate",
    "ConvDownsample",
    "ConvModule",
    "ConvUpsample",
    "DLLMBlock",
    "FreeCodecEmbedding",
    "FreeCodecHeads",
    "HourglassBackbone",
    "MultiScaleRoPE",
    "RMSNorm",
    "ResampleTap",
    "SelfAttention",
    "SwiGLUMLP",
    "apply_rotary",
    "linear_upsample2x",
    "rope_inverse_frequencies",
]

# Epsilon of the convolution module's norms, fixed whatever `rms_norm_eps` the transformer blocks use.
_CONV_NORM_EPS = 1e-5


class RMSNorm(nn.Module):
    """Root-mean-square norm with a learned per-channel weight and no bias.

    Args:
        dim: Size of the normalised last dimension.
        eps: Added to the mean square before the reciprocal square root.
    """

    # The CUDA kernel operators while attached for a decode (module docstring); None runs PyTorch.
    _kernel_ops: Any = None

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))  # (D,)
        self.eps = eps
        self.normalized_shape = (dim,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise the last dimension.

        Args:
            x: Input. Shape: (..., D)
        Returns:
            Same shape and dtype as ``x``.
        """
        if self._kernel_ops is not None:
            return self._kernel_ops.rms_norm(x, self.weight, self.eps)  # (..., D)
        return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)  # (..., D)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map the two halves (a, b) of the last dimension to (-b, a). Shape kept: (..., Dh)"""
    first, second = x.chunk(2, dim=-1)  # 2 x (..., Dh/2)
    return torch.cat((-second, first), dim=-1)  # (..., Dh)


def apply_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate queries and keys by their positions' angles (channel ``i`` pairs with ``i + Dh/2``).

    Args:
        q: Queries. Shape: (B, H, L, Dh)
        k: Keys. Shape: (B, Hkv, L, Dh)
        cos: Cosines of the angles, any float dtype. Shape: (B, L, Dh)
        sin: Sines of the angles. Shape: (B, L, Dh)
    Returns:
        ``(q, k)`` rotated, shapes and dtypes unchanged.
    """
    cos = cos.to(q.dtype)[:, None]  # (B, 1, L, Dh)
    sin = sin.to(q.dtype)[:, None]  # (B, 1, L, Dh)
    q = q * cos + _rotate_half(q) * sin  # (B, H, L, Dh)
    k = k * cos + _rotate_half(k) * sin  # (B, Hkv, L, Dh)
    return q, k


def rope_inverse_frequencies(head_dim: int, theta: float) -> torch.Tensor:
    """Rotary inverse frequencies ``theta ** (-2i / head_dim)``, computed in float32 on the CPU.

    Callers cast the result to the model's parameter dtype; in bfloat16 the angles are then products with
    the rounded frequencies.

    Args:
        head_dim: Channels per attention head (even).
        theta: Rotary base.
    Returns:
        float32 CPU tensor. Shape: (head_dim/2,)
    """
    exponent = torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu") / head_dim  # (Dh/2,)
    return theta**-exponent  # (Dh/2,)


class MultiScaleRoPE(nn.Module):
    """Rotary angles over one [text | audio] sequence.

    Text token ``j`` sits at position ``j``. Audio frame ``i`` of a row whose transcript has ``n`` real
    tokens sits at ``n + i * scale``, with the stage's scale; the stage scales make every stage advance the
    same number of positions per second of audio. The audio offset is each row's own text length rather
    than the padded one, so a row's angles do not depend on what it is batched with.

    ``inv_freq`` is a non-persistent buffer. Loading a checkpoint through ``from_pretrained`` builds the
    model on the meta device and hands such buffers back uninitialised, so ``HourGlassModel._init_weights``
    rebuilds it with :meth:`reset_frequencies`.

    Args:
        head_dim: Channels per attention head (even).
        theta: Rotary base.
    """

    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        self.theta = theta
        self.inv_freq: torch.Tensor
        self.register_buffer("inv_freq", rope_inverse_frequencies(head_dim, theta), persistent=False)

    def reset_frequencies(self, dtype: torch.dtype) -> None:
        """Recompute ``inv_freq`` in float32 on the CPU, cast it to ``dtype`` and keep its current device.

        Args:
            dtype: The model's parameter dtype.
        """
        values = rope_inverse_frequencies(self.head_dim, self.theta).to(dtype)  # (Dh/2,)
        self.inv_freq = values.to(self.inv_freq.device)

    def forward(
        self, text_len: int, audio_len: int, audio_scale: float, text_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Angles for a padded text prefix followed by one stage's audio frames.

        Args:
            text_len: Padded prefix length S.
            audio_len: Audio frames at this stage's rate, T_s.
            audio_scale: Position step between neighbouring frames at this stage.
            text_lengths: Real prefix tokens per row, where its audio positions start. Shape: (B,)
        Returns:
            ``(cos, sin)``, float32. Shape: (B, S + T_s, Dh) each
        """
        inv_freq = self.inv_freq  # (Dh/2,)
        device = inv_freq.device
        batch = text_lengths.shape[0]
        text_pos = torch.arange(text_len, dtype=torch.float32, device=device)  # (S,)
        text_pos = text_pos[None, :].expand(batch, text_len)  # (B, S)
        audio_pos = (
            text_lengths.to(device=device, dtype=torch.float32)[:, None]
            + torch.arange(audio_len, dtype=torch.float32, device=device)[None, :] * audio_scale
        )  # (B, T_s)
        positions = torch.cat([text_pos, audio_pos], dim=1)  # (B, S + T_s)
        angles = positions[:, :, None] * inv_freq[None, None, :]  # (B, S + T_s, Dh/2)
        emb = torch.cat([angles, angles], dim=-1)  # (B, S + T_s, Dh)
        return emb.cos(), emb.sin()


class SelfAttention(nn.Module):
    """Bidirectional grouped-query self-attention with rotary positions and a key padding mask.

    Args:
        dim: Model width.
        num_heads: Query heads.
        num_kv_heads: Key/value heads; each serves ``num_heads // num_kv_heads`` query heads.
    """

    # The CUDA kernel operators while attached for a decode (module docstring); None runs PyTorch.
    _kernel_ops: Any = None

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, dim, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, key_mask: torch.Tensor
    ) -> torch.Tensor:
        """Attend every position to every unmasked key.

        Args:
            x: Hidden states. Shape: (B, L, D)
            cos: Rotary cosines. Shape: (B, L, Dh)
            sin: Rotary sines. Shape: (B, L, Dh)
            key_mask: True where a position may serve as a key. Shape: (B, L)
        Returns:
            Attention output. Shape: (B, L, D)
        """
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)  # (B, L, H, Dh)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)  # (B, L, Hkv, Dh)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)  # (B, L, Hkv, Dh)
        rotate = apply_rotary if self._kernel_ops is None else self._kernel_ops.rotary
        q, k = rotate(q.transpose(1, 2), k.transpose(1, 2), cos, sin)  # (B, H, L, Dh), (B, Hkv, L, Dh)
        v = v.transpose(1, 2)  # (B, Hkv, L, Dh)
        # Key/value heads are copied out to the query head count and SDPA is held to the memory-efficient
        # and math kernels, with a dense boolean mask.
        repeat = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(repeat, dim=1)  # (B, H, L, Dh)
        v = v.repeat_interleave(repeat, dim=1)  # (B, H, L, Dh)
        attn_mask = key_mask[:, None, None, :]  # (B, 1, 1, L), True = attend
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # (B, H, L, Dh)
        out = out.transpose(1, 2).reshape(bsz, seq_len, -1)  # (B, L, H*Dh)
        return self.o_proj(out)  # (B, L, D)


class SwiGLUMLP(nn.Module):
    """Gated feed-forward layer: ``down(silu(gate(x)) * up(x))``.

    Args:
        dim: Model width.
        ffn_dim: Hidden width.
    """

    # The CUDA kernel operators while attached for a decode (module docstring); None runs PyTorch.
    _kernel_ops: Any = None

    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer. Shapes: (B, L, D) -> (B, L, D)."""
        if self._kernel_ops is not None:
            return self.down_proj(self._kernel_ops.swiglu(self.gate_proj(x), self.up_proj(x)))  # (B, L, D)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))  # (B, L, D)


class ConvModule(nn.Module):
    """Convolution module on the audio frames, added back to its input.

    ``x + pw2(silu(dw_norm(dw(glu(pw1(norm(x)))))))``, where ``dw`` is a depthwise convolution over time
    at an inner width of ``dim * bottleneck_ratio``. Padded frames are zeroed before the convolution, the
    only operation that mixes frames, and the branch adds nothing at padded frames.

    Args:
        dim: Model width.
        kernel_size: Depthwise kernel, odd.
        bottleneck_ratio: Inner width relative to ``dim``.
        norm: Pre-norm; the released model uses ``"rms"``, the only value supported.
        dw_norm: Norm after the depthwise convolution; ``"layer"``, the only value supported.
    """

    def __init__(
        self, dim: int, kernel_size: int, bottleneck_ratio: float, norm: str = "rms", dw_norm: str = "layer"
    ) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        if norm != "rms" or dw_norm != "layer":
            raise ValueError(f"supported norms are norm='rms', dw_norm='layer'; got {norm!r}, {dw_norm!r}")
        inner = max(1, int(dim * bottleneck_ratio))
        self.norm = RMSNorm(dim, eps=_CONV_NORM_EPS)
        self.pw1 = nn.Linear(dim, 2 * inner)
        self.glu = nn.GLU(dim=-1)
        self.dw = nn.Conv1d(inner, inner, kernel_size, padding=kernel_size // 2, groups=inner)
        self.dw_norm = nn.LayerNorm(inner, eps=_CONV_NORM_EPS)
        self.act = nn.SiLU()
        self.pw2 = nn.Linear(inner, dim)

    def forward(self, x: torch.Tensor, length_mask: torch.Tensor) -> torch.Tensor:
        """Apply the module.

        Args:
            x: Audio states. Shape: (B, T, D)
            length_mask: True on real frames. Shape: (B, T)
        Returns:
            Same shape as ``x``. Shape: (B, T, D)
        """
        keep = length_mask.to(x.dtype)[:, :, None]  # (B, T, 1)
        branch = self.glu(self.pw1(self.norm(x)))  # (B, T, Di)
        branch = branch * keep  # (B, T, Di)
        branch = self.dw(branch.transpose(1, 2)).transpose(1, 2)  # (B, T, Di)
        branch = self.pw2(self.act(self.dw_norm(branch)))  # (B, T, D)
        return x + branch * keep  # (B, T, D)


class ConvDownsample(nn.Module):
    """Convolution module, then average pooling by ``factor`` (2 or 4).

    The pool window is ``2 * factor`` frames with stride ``factor`` and padding ``factor // 2``. Padded
    frames are zeroed before pooling and every window divides by its full size, so a row's output does
    not depend on how much padding its batch adds.

    Args:
        dim: Model width.
        kernel_size: Depthwise kernel of the convolution module.
        bottleneck_ratio: Its inner width relative to ``dim``.
        factor: Rate reduction, 2 or 4.
        norm: Its pre-norm.
        dw_norm: Its depthwise norm.
    """

    def __init__(
        self, dim: int, kernel_size: int, bottleneck_ratio: float, factor: int, norm: str, dw_norm: str
    ) -> None:
        super().__init__()
        if factor not in (2, 4):
            raise ValueError(f"factor must be 2 or 4, got {factor}")
        self.factor = factor
        self.conv = ConvModule(dim, kernel_size, bottleneck_ratio, norm, dw_norm)
        self.pool = nn.AvgPool1d(2 * factor, stride=factor, padding=factor // 2, count_include_pad=True)

    def forward(self, x: torch.Tensor, length_mask: torch.Tensor) -> torch.Tensor:
        """Reduce the frame rate.

        Args:
            x: Audio states; T a multiple of ``factor``. Shape: (B, T, D)
            length_mask: True on real frames. Shape: (B, T)
        Returns:
            Pooled states. Shape: (B, T/factor, D)
        """
        x = self.conv(x, length_mask)  # (B, T, D)
        x = x * length_mask.to(x.dtype)[:, :, None]  # (B, T, D)
        return self.pool(x.transpose(1, 2)).transpose(1, 2)  # (B, T/factor, D)


def linear_upsample2x(x: torch.Tensor) -> torch.Tensor:
    """Double the frame rate by linear interpolation, the frame after the last one taken as zero.

    Output frame ``2i`` is ``0.25 * x[i-1] + 0.75 * x[i]`` (frame 0 repeats itself as its left
    neighbour) and output frame ``2i+1`` is ``0.75 * x[i] + 0.25 * x[i+1]``. This is linear
    interpolation with ``align_corners=False`` on ``x`` with one zero frame appended. Half-precision input
    is accumulated in float32 and rounded once.

    Args:
        x: Audio states. Shape: (B, T, D)
    Returns:
        Interpolated states, dtype of ``x``. Shape: (B, 2T, D)
    """
    batch, frames, dim = x.shape
    work = x if x.dtype in (torch.float32, torch.float64) else x.float()  # (B, T, D)
    prev = torch.cat([work[:, :1], work[:, :-1]], dim=1)  # (B, T, D)
    nxt = F.pad(work[:, 1:], (0, 0, 0, 1))  # (B, T, D), zero after the last frame
    even = 0.25 * prev + 0.75 * work  # (B, T, D)
    odd = 0.75 * work + 0.25 * nxt  # (B, T, D)
    return torch.stack([even, odd], dim=2).reshape(batch, 2 * frames, dim).to(x.dtype)  # (B, 2T, D)


class ConvUpsample(nn.Module):
    """Linear interpolation by ``factor`` (2 or 4), then a convolution module.

    Padded input frames are zeroed before each doubling, so the zero neighbour after a row's last frame is
    there whether or not the row is the longest in its batch.

    Args:
        dim: Model width.
        kernel_size: Depthwise kernel of the convolution module.
        bottleneck_ratio: Its inner width relative to ``dim``.
        factor: Rate increase, 2 or 4.
        norm: Its pre-norm.
        dw_norm: Its depthwise norm.
    """

    def __init__(
        self, dim: int, kernel_size: int, bottleneck_ratio: float, factor: int, norm: str, dw_norm: str
    ) -> None:
        super().__init__()
        if factor not in (2, 4):
            raise ValueError(f"factor must be 2 or 4, got {factor}")
        self.factor = factor
        self.conv = ConvModule(dim, kernel_size, bottleneck_ratio, norm, dw_norm)

    def forward(self, x: torch.Tensor, in_mask: torch.Tensor, out_mask: torch.Tensor) -> torch.Tensor:
        """Raise the frame rate.

        Args:
            x: Audio states. Shape: (B, T, D)
            in_mask: True on real frames at the input rate. Shape: (B, T)
            out_mask: True on real frames at the output rate. Shape: (B, factor*T)
        Returns:
            Upsampled states. Shape: (B, factor*T, D)
        """
        x = x * in_mask.to(x.dtype)[:, :, None]  # (B, T, D)
        x = linear_upsample2x(x)  # (B, 2T, D)
        if self.factor == 4:
            mid_mask = in_mask.repeat_interleave(2, dim=1)  # (B, 2T)
            x = x * mid_mask.to(x.dtype)[:, :, None]  # (B, 2T, D)
            x = linear_upsample2x(x)  # (B, 4T, D)
        return self.conv(x, out_mask)  # (B, factor*T, D)


class BypassGate(nn.Module):
    """Per-channel mix of a stage's input and its output: ``src_orig + (src - src_orig) * bypass_scale``.

    A scale of 1 passes the stage's output through; 0 skips the stage.

    Args:
        dim: Model width.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.bypass_scale = nn.Parameter(torch.full((dim,), 0.5))  # (D,)

    def forward(self, src_orig: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        """Mix. Shapes: ``src_orig`` and ``src`` (B, T, D) -> (B, T, D)."""
        return src_orig + (src - src_orig) * self.bypass_scale  # (B, T, D)


class ResampleTap(nn.Module):
    """The resamplers and gate of one stage that runs below the full frame rate.

    The stage's blocks stay in ``HourglassBackbone.stages``. The tap pools straight from the full-rate
    stream by its own factor (a quarter-rate stage reads ``down4(x)``, not a pooled half-rate signal).

    Args:
        dim: Model width.
        factor: Rate reduction relative to the frame grid, 2 or 4.
        level: Index of this rate in the list of valid-frame masks (1 for 2, 2 for 4).
        kernel_size: Depthwise kernel of both resamplers' convolution modules.
        bottleneck_ratio: Their inner width relative to ``dim``.
        norm: Their pre-norm.
        dw_norm: Their depthwise norm.
    """

    def __init__(
        self,
        dim: int,
        factor: int,
        level: int,
        kernel_size: int,
        bottleneck_ratio: float,
        norm: str,
        dw_norm: str,
    ) -> None:
        super().__init__()
        self.factor = factor
        self.level = level
        self.down = ConvDownsample(dim, kernel_size, bottleneck_ratio, factor, norm, dw_norm)
        self.up = ConvUpsample(dim, kernel_size, bottleneck_ratio, factor, norm, dw_norm)
        self.bypass = BypassGate(dim)


class DLLMBlock(nn.Module):
    """Pre-norm transformer block followed by a convolution module on the audio frames.

    ``x += attn(norm1(x))``, ``x += mlp(norm2(x))``, then the convolution module on the audio part only;
    the text prefix passes it unchanged.

    Args:
        dim: Model width.
        num_heads: Query heads.
        num_kv_heads: Key/value heads.
        ffn_dim: Hidden width of the feed-forward layer.
        rms_norm_eps: Epsilon of the two RMS norms.
        conv_kernel_size: Depthwise kernel of the convolution module.
        conv_bottleneck_ratio: Its inner width relative to ``dim``.
        conv_norm: Its pre-norm.
        conv_dw_norm: Its depthwise norm.
    """

    # The CUDA kernel operators while attached for a decode (module docstring); None runs PyTorch.
    _kernel_ops: Any = None

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        ffn_dim: int,
        rms_norm_eps: float,
        conv_kernel_size: int,
        conv_bottleneck_ratio: float,
        conv_norm: str,
        conv_dw_norm: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(dim, eps=rms_norm_eps)
        self.self_attn = SelfAttention(dim, num_heads, num_kv_heads)
        self.post_attention_layernorm = RMSNorm(dim, eps=rms_norm_eps)
        self.mlp = SwiGLUMLP(dim, ffn_dim)
        self.conv_module = ConvModule(dim, conv_kernel_size, conv_bottleneck_ratio, conv_norm, conv_dw_norm)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_mask: torch.Tensor,
        prefix_len: int,
        audio_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run the block over one [text prefix | audio] sequence.

        Args:
            x: Hidden states. Shape: (B, S + T_s, D)
            cos: Rotary cosines. Shape: (B, S + T_s, Dh)
            sin: Rotary sines. Shape: (B, S + T_s, Dh)
            key_mask: True on positions that may serve as keys. Shape: (B, S + T_s)
            prefix_len: Text prefix length S.
            audio_mask: True on real frames at this stage's rate. Shape: (B, T_s)
        Returns:
            Same shape as ``x``. Shape: (B, S + T_s, D)
        """
        update = self.self_attn(self.input_layernorm(x), cos, sin, key_mask)  # (B, S + T_s, D)
        if self._kernel_ops is None:
            x = x + update  # (B, S + T_s, D)
            normed = self.post_attention_layernorm(x)  # (B, S + T_s, D)
        else:
            # One operator for the residual add and the norm after it; both results come back.
            norm = self.post_attention_layernorm
            x, normed = self._kernel_ops.residual_rms_norm(x, update, norm.weight, norm.eps)
        x = x + self.mlp(normed)  # (B, S + T_s, D)
        audio = self.conv_module(x[:, prefix_len:], audio_mask)  # (B, T_s, D)
        return torch.cat([x[:, :prefix_len], audio], dim=1)  # (B, S + T_s, D)


class HourglassBackbone(nn.Module):
    """Transformer stages over [text prefix | audio], the audio part at a per-stage frame rate.

    A stage with factor 1 runs on the full-rate audio stream. A stage with factor 2 or 4 runs on a copy
    pooled from that stream by its :class:`ResampleTap`, whose result is interpolated back and mixed into
    the stream by the tap's gate. Audio is padded to a multiple of the largest factor inside and cropped
    back on the way out; a pooled frame is real when it covers at least one real frame.

    Args:
        dim: Model width.
        depths: Blocks per stage.
        stage_factors: Frame-rate reduction of each stage, 1, 2 or 4.
        num_heads: Query heads.
        num_kv_heads: Key/value heads.
        ffn_dim: Hidden width of the feed-forward layers.
        rope_scales: Rotary position step per audio frame in each stage.
        rope_theta: Rotary base.
        rms_norm_eps: Epsilon of the blocks' RMS norms and the final norm.
        conv_kernel_sizes: Depthwise kernel of each stage's convolution modules.
        conv_bottleneck_ratio: Their inner width relative to ``dim``.
        conv_norm: Their pre-norm.
        conv_dw_norm: Their depthwise norm.
    """

    def __init__(
        self,
        *,
        dim: int,
        depths: Sequence[int],
        stage_factors: Sequence[int],
        num_heads: int,
        num_kv_heads: int,
        ffn_dim: int,
        rope_scales: Sequence[float],
        rope_theta: float,
        rms_norm_eps: float,
        conv_kernel_sizes: Sequence[int],
        conv_bottleneck_ratio: float,
        conv_norm: str,
        conv_dw_norm: str,
    ) -> None:
        super().__init__()
        num_stages = len(stage_factors)
        per_stage = {"depths": depths, "rope_scales": rope_scales, "conv_kernel_sizes": conv_kernel_sizes}
        for name, values in per_stage.items():
            if len(values) != num_stages:
                raise ValueError(f"{name} needs one entry per stage ({num_stages}), got {len(values)}")
        if any(f not in (1, 2, 4) for f in stage_factors):
            raise ValueError(f"stage factors must be 1, 2 or 4, got {list(stage_factors)}")
        self.rope = MultiScaleRoPE(dim // num_heads, rope_theta)
        self.rope_scales = tuple(float(s) for s in rope_scales)
        self.stage_factors = tuple(int(f) for f in stage_factors)
        self.pad_multiple = max(self.stage_factors)
        # Index into the mask list built by repeated halving: factor 2**n reads entry n.
        self.mask_levels = tuple(f.bit_length() - 1 for f in self.stage_factors)
        self.stages = nn.ModuleList(
            nn.ModuleList(
                DLLMBlock(
                    dim, num_heads, num_kv_heads, ffn_dim, rms_norm_eps, conv_kernel_sizes[stage_idx],
                    conv_bottleneck_ratio, conv_norm, conv_dw_norm,
                )
                for _ in range(depths[stage_idx])
            )
            for stage_idx in range(num_stages)
        )
        self.taps = nn.ModuleDict(
            {
                str(stage_idx): ResampleTap(
                    dim, factor, self.mask_levels[stage_idx], conv_kernel_sizes[stage_idx],
                    conv_bottleneck_ratio, conv_norm, conv_dw_norm,
                )
                for stage_idx, factor in enumerate(self.stage_factors)
                if factor != 1
            }
        )
        self.norm = RMSNorm(dim, eps=rms_norm_eps)

    def _run_stage(
        self,
        blocks: nn.ModuleList,
        audio: torch.Tensor,
        text_part: torch.Tensor,
        stage_mask: torch.Tensor,
        stage_idx: int,
        prefix_key_mask: torch.Tensor,
        prefix_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one stage's blocks over [text prefix | audio at the stage's rate].

        Args:
            blocks: The stage's blocks.
            audio: Audio states at the stage's rate. Shape: (B, T_s, D)
            text_part: Text prefix states. Shape: (B, S, D)
            stage_mask: True on real frames at the stage's rate. Shape: (B, T_s)
            stage_idx: Stage index; picks the rotary scale.
            prefix_key_mask: True on prefix positions that may serve as keys. Shape: (B, S)
            prefix_lengths: Real prefix tokens per row. Shape: (B,)
        Returns:
            ``(audio, text_part)`` at their input shapes.
        """
        prefix_len = text_part.shape[1]
        cos, sin = self.rope(prefix_len, audio.shape[1], self.rope_scales[stage_idx], prefix_lengths)
        hidden = torch.cat([text_part, audio], dim=1)  # (B, S + T_s, D)
        key_mask = torch.cat([prefix_key_mask, stage_mask], dim=1)  # (B, S + T_s)
        for block in blocks:
            hidden = block(hidden, cos, sin, key_mask, prefix_len, stage_mask)  # (B, S + T_s, D)
        return hidden[:, prefix_len:], hidden[:, :prefix_len]  # (B, T_s, D), (B, S, D)

    def forward(
        self,
        x: torch.Tensor,
        prefix_len: int,
        prefix_key_mask: torch.Tensor,
        audio_mask: torch.Tensor,
        prefix_lengths: torch.Tensor,
        *,
        text_exit_stage: int | None = None,
        text_exit_only: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Run every stage, optionally reading the text prefix where it leaves one stage.

        Args:
            x: Embeddings, text prefix first. Shape: (B, S + T, D)
            prefix_len: Text prefix length S.
            prefix_key_mask: True on prefix positions that may serve as keys. Shape: (B, S)
            audio_mask: True on real frames. Shape: (B, T)
            prefix_lengths: Real prefix tokens per row. Shape: (B,)
            text_exit_stage: Stage whose output text states are also returned, before any norm.
            text_exit_only: Stop at ``text_exit_stage``: the later stages, the way back up of a resampled
                exit stage and the final norm do not run.
        Returns:
            ``(audio, text)``: audio states after the final norm (B, T, D), ``None`` with
            ``text_exit_only``; text states at the exit (B, S, D), ``None`` without ``text_exit_stage``.
        """
        if text_exit_only and text_exit_stage is None:
            raise ValueError("text_exit_only needs a text_exit_stage")
        batch, total_len, _ = x.shape
        audio_len = total_len - prefix_len
        text_part = x[:, :prefix_len]  # (B, S, D)
        audio = x[:, prefix_len:]  # (B, T, D)
        pad = -audio_len % self.pad_multiple
        if pad:
            audio = F.pad(audio, (0, 0, 0, pad))  # (B, Tp, D)
            audio_mask = F.pad(audio_mask, (0, pad), value=False)  # (B, Tp)
        masks = [audio_mask]  # entry n: (B, Tp / 2**n)
        for _ in range(max(self.mask_levels)):
            masks.append(masks[-1].reshape(batch, -1, 2).any(dim=2))

        exit_text: torch.Tensor | None = None
        for stage_idx, blocks in enumerate(self.stages):
            key = str(stage_idx)
            if key not in self.taps:
                audio, text_part = self._run_stage(
                    blocks, audio, text_part, masks[0], stage_idx, prefix_key_mask, prefix_lengths
                )  # (B, Tp, D), (B, S, D)
            else:
                tap = self.taps[key]
                coarse = tap.down(audio, masks[0])  # (B, Tp/f, D)
                coarse, text_part = self._run_stage(
                    blocks, coarse, text_part, masks[tap.level], stage_idx, prefix_key_mask, prefix_lengths
                )  # (B, Tp/f, D), (B, S, D)
                if not (text_exit_only and stage_idx == text_exit_stage):
                    audio = tap.bypass(audio, tap.up(coarse, masks[tap.level], masks[0]))  # (B, Tp, D)
            if stage_idx == text_exit_stage:
                if text_exit_only:
                    return None, text_part
                exit_text = text_part
        audio = self.norm(audio)  # (B, Tp, D)
        return audio[:, :audio_len], exit_text  # (B, T, D), (B, S, D) or None


class FreeCodecEmbedding(nn.Module):
    """One vector per audio frame: the sum over codec levels of a per-level token table, plus a bias.

    Each level's table has ``codebook_size + 1`` rows, the last one the mask token. The table in use is
    ``table * scale`` with a fixed per-level ``scale``.

    Args:
        num_codebooks: Codec levels Q.
        vocab_with_mask: Rows per level, mask row included.
        dim: Model width.
    """

    def __init__(self, num_codebooks: int, vocab_with_mask: int, dim: int) -> None:
        super().__init__()
        self.num_codebooks = num_codebooks
        self.vocab_with_mask = vocab_with_mask
        self.table = nn.Parameter(torch.zeros(num_codebooks, vocab_with_mask, dim))  # (Q, V+1, D)
        self.bias = nn.Parameter(torch.zeros(dim))  # (D,)
        self.scale: torch.Tensor
        self.register_buffer("scale", torch.ones(num_codebooks))  # (Q,)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """Embed every frame.

        Args:
            codes: Token per frame and level, mask id allowed. Shape: (B, T, Q)
        Returns:
            Frame embeddings. Shape: (B, T, D)
        """
        batch, frames, _ = codes.shape
        table = (self.table * self.scale[:, None, None]).reshape(-1, self.table.shape[-1])  # (Q*(V+1), D)
        offsets = torch.arange(self.num_codebooks, device=codes.device) * self.vocab_with_mask  # (Q,)
        bags = (codes + offsets).reshape(-1, self.num_codebooks)  # (B*T, Q)
        summed = F.embedding_bag(bags, table, mode="sum")  # (B*T, D)
        return summed.view(batch, frames, -1) + self.bias  # (B, T, D)


class FreeCodecHeads(nn.Module):
    """Logits over each codec level's tokens (no mask column) from one linear layer.

    Args:
        num_codebooks: Codec levels Q.
        dim: Model width.
        vocab_size: Tokens per level V.
    """

    def __init__(self, num_codebooks: int, dim: int, vocab_size: int) -> None:
        super().__init__()
        self.num_codebooks = num_codebooks
        self.vocab_size = vocab_size
        self.proj = nn.Linear(dim, num_codebooks * vocab_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project frame states to logits.

        Args:
            x: Frame states. Shape: (B, T, D)
        Returns:
            Logits. Shape: (B, T, Q, V)
        """
        bsz, frames, _ = x.shape
        return self.proj(x).view(bsz, frames, self.num_codebooks, self.vocab_size)  # (B, T, Q, V)
