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
# Portions of this file are adapted from OmniVoice (https://github.com/k2-fsa/OmniVoice),
# Copyright 2026 Xiaomi Corp. (authors: Han Zhu), licensed under the Apache License, Version 2.0: the shifted
# reveal schedule, the per-level score penalty and the guidance formula follow its generation code
# (omnivoice/models/omnivoice.py).
"""Text-to-speech decoding of HourGlass: masked infilling in two stages, with classifier-free guidance.

Each row is ``[reference frames | frames to generate]``. The reference tokens are given and never change;
every cell (frame, codec level) of the frames to generate starts at the mask id. The coarse levels
``[0, stage_split)`` are filled first while the fine levels stay masked, then the fine levels with the
coarse ones fixed.

Within a stage the cells are revealed over a fixed number of model calls, most confident first, as in
MaskGIT (Chang et al., 2022). At each call every masked cell takes its most likely token under the guided
logits (a greedy choice), and its score is that token's log-probability less ``layer_penalty`` per codec
level above the first. The best-scoring cells are kept. After call ``k`` of ``n`` the share of a stage
still masked is ``1 - s u / (1 + (s - 1) u)`` with ``u = k / n`` and ``s = t_shift``, so the early calls
reveal few cells. The shifted schedule, the per-level penalty and the guidance form
``cond + cfg_scale * (cond - uncond)`` follow the OmniVoice generation code; here the guidance acts on the
logits, before the log-softmax.

The unguided half of each call sees no transcript, marks every frame as one being generated, and with
``uncond_drop_ref`` also sees the reference frames masked. Hiding the reference audio from the unguided
branch follows the null branch of F5-TTS.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["TTS_SETTINGS", "generate_batch", "progressive_unmask", "two_stage_unmask"]

# The decoding settings `generate_batch` takes, in its keyword order; their defaults live in the
# configuration (`tts_defaults`), never in a signature here.
TTS_SETTINGS = ("num_steps_a", "num_steps_b", "cfg_scale", "layer_penalty", "t_shift", "uncond_drop_ref")
# The model attribute through which an optional runner (`hourglass_runtime.StepGraphRunner`), attached for
# one `generate_codes` call, takes over each stage of `progressive_unmask`. Absent: the loop below runs.
_RUNNER_ATTR = "_decode_runner"
# The model attribute holding the CUDA kernel operators (`hourglass_kernels_loader`) while a `generate_codes`
# call runs with them; absent, the token choice below runs in PyTorch. The layers read the same name.
_KERNELS_ATTR = "_kernel_ops"


def _revealed_share(call: int, num_calls: int, t_shift: float) -> float:
    """Share of a stage's cells revealed once ``call`` of ``num_calls`` model calls are done."""
    u = call / num_calls
    return t_shift * u / (1 + (t_shift - 1) * u)


def _reveal_counts(targets: Sequence[int], num_calls: int, t_shift: float) -> list[list[int]]:
    """Per-row reveal counts for every call of a stage, worked out on the host ahead of decoding.

    After call ``k`` a row keeps ``floor(target * (1 - share(k + 1)))`` cells masked; the last call reveals
    what is left. The counts depend only on the target sizes: a revealed cell holds a codeword id, never the
    mask id, so no logits are needed to know how many cells remain.

    Args:
        targets: Cells to generate in each row.
        num_calls: Model calls of the stage.
        t_shift: Schedule shift (1.0 is uniform).
    Returns:
        One list per call with one count per row; each row's counts sum to its target.
    """
    remaining = list(targets)
    counts_by_call: list[list[int]] = []
    for call in range(num_calls):
        counts = [0] * len(remaining)
        if any(remaining):
            masked_share = 1.0 - _revealed_share(call + 1, num_calls, t_shift)  # 0 after the last call
            for row, left in enumerate(remaining):
                if left == 0:
                    continue
                keep = int(math.floor(targets[row] * masked_share))
                counts[row] = left if call == num_calls - 1 else max(0, min(left, left - keep))
                remaining[row] -= counts[row]
        counts_by_call.append(counts)
    return counts_by_call


def _cond_and_uncond(
    model: nn.Module,
    codes: torch.Tensor,
    text_ids: torch.Tensor,
    code_lengths: torch.Tensor,
    text_lengths: torch.Tensor,
    target_frames: torch.Tensor,
    uncond_drop_frames: torch.Tensor | None,
    cfg_scale: float,
    text_wrapped: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Conditional logits and, when guidance is on, unconditional ones, from one model call.

    The two halves run as one batch of ``2B`` rows. The unconditional rows drop the transcript, mask the
    frames of ``uncond_drop_frames`` and mark every valid frame as generated.

    Args:
        model: The HourGlass model.
        codes: Token grid. Shape: (B, T, Q)
        text_ids: Transcript ids. Shape: (B, S)
        code_lengths: Real frames per row. Shape: (B,)
        text_lengths: Real transcript tokens per row. Shape: (B,)
        target_frames: True on frames being generated. Shape: (B, T)
        uncond_drop_frames: Frames the unconditional rows see masked, or ``None``. Shape: (B, T)
        cfg_scale: Guidance scale; 0.0 runs the conditional rows alone.
        text_wrapped: ``text_ids`` and ``text_lengths`` already carry the model's transcript markers
            (``model.wrap_text``), and the model is told so; otherwise it is called without the keyword.
    Returns:
        ``(cond, uncond)``, each in the model dtype, ``uncond`` ``None`` without guidance.
        Shape: (B, T, Q, V) each
    """
    wrapped = {"text_wrapped": True} if text_wrapped else {}
    if cfg_scale == 0.0:
        cond = model(
            codes, text_ids, code_lengths, text_lengths, target_frames=target_frames, **wrapped
        )["logits"]
        return cond, None
    batch, num_frames, _ = codes.shape
    device = codes.device
    codes_u = codes
    if uncond_drop_frames is not None:
        codes_u = codes.masked_fill(uncond_drop_frames[:, :, None], model.mask_token_id)  # (B, T, Q)
    valid = torch.arange(num_frames, device=device)[None, :] < code_lengths[:, None]  # (B, T)
    drop = torch.cat(
        [
            torch.zeros(batch, dtype=torch.bool, device=device),
            torch.ones(batch, dtype=torch.bool, device=device),
        ]
    )  # (2B,) conditional rows, then unconditional ones
    logits = model(
        torch.cat([codes, codes_u], dim=0),  # (2B, T, Q)
        torch.cat([text_ids, text_ids], dim=0),  # (2B, S)
        torch.cat([code_lengths, code_lengths], dim=0),  # (2B,)
        torch.cat([text_lengths, text_lengths], dim=0),  # (2B,)
        drop=drop,
        target_frames=torch.cat([target_frames, valid], dim=0),  # (2B, T)
        **wrapped,
    )["logits"]  # (2B, T, Q, V)
    return logits[:batch], logits[batch:]


def _guided(cond: torch.Tensor, uncond: torch.Tensor | None, cfg_scale: float) -> torch.Tensor:
    """``cond + cfg_scale * (cond - uncond)`` in the logits' dtype; ``cond`` alone without guidance."""
    return cond if uncond is None else cond + cfg_scale * (cond - uncond)


def _choose(
    model: nn.Module, cond: torch.Tensor, uncond: torch.Tensor | None, cfg_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each cell's greedy token under the guided logits, and that token's float32 log-probability.

    The log-softmax of the guided logits in float32, its argmax and the log-probability there; with the CUDA
    kernels attached to the model, their ``choice`` operator, which stands in for exactly these operations.

    Args:
        model: The HourGlass model.
        cond: Conditional logits. Shape: (B, T, Q, V)
        uncond: Unconditional logits, or ``None`` without guidance. Shape: (B, T, Q, V)
        cfg_scale: Guidance scale.
    Returns:
        ``(tokens, scores)``, int64 and float32. Shape: (B, T, Q) each
    """
    ops = getattr(model, _KERNELS_ATTR, None)
    if ops is not None:
        return ops.choice(cond, uncond, cond.shape[-1], cfg_scale)
    log_probs = F.log_softmax(_guided(cond, uncond, cfg_scale).float(), dim=-1)  # (B, T, Q, V)
    tokens = log_probs.argmax(dim=-1)  # (B, T, Q)
    return tokens, log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)  # (B, T, Q) each


@torch.no_grad()
def progressive_unmask(
    model: nn.Module,
    codes: torch.Tensor,
    text_ids: torch.Tensor,
    code_lengths: torch.Tensor,
    text_lengths: torch.Tensor,
    generate_mask: torch.Tensor,
    *,
    num_steps: int,
    cfg_scale: float,
    layer_penalty: float,
    t_shift: float,
    uncond_drop_frames: torch.Tensor | None,
) -> torch.Tensor:
    """Fill the cells of ``generate_mask`` by confidence over ``num_steps`` model calls.

    Cells outside ``generate_mask`` are context and are never written. Rows are independent: the counts come
    from each row's own number of cells and every row ranks only its own cells, so short and long rows end
    on the same call. With ``num_steps`` 0 the cells are filled in one guided argmax.

    Args:
        model: The HourGlass model.
        codes: Token grid; the cells to generate may hold anything. Shape: (B, T, Q)
        text_ids: Transcript ids. Shape: (B, S)
        code_lengths: Real frames per row. Shape: (B,)
        text_lengths: Real transcript tokens per row. Shape: (B,)
        generate_mask: True on cells to generate; cells past a row's length are ignored. Shape: (B, T, Q)
        num_steps: Model calls.
        cfg_scale: Guidance scale (0.0 = no guidance).
        layer_penalty: Score subtracted per codec level, so lower levels are revealed first.
        t_shift: Schedule shift, above 0 (1.0 is uniform).
        uncond_drop_frames: Frames the unguided half sees masked, or ``None``. Shape: (B, T)
    Returns:
        The grid with every cell of ``generate_mask`` filled. Shape: (B, T, Q)
    """
    if not t_shift > 0:
        raise ValueError(f"t_shift must be > 0, got {t_shift}")
    codes = codes.clone()
    batch, num_frames, num_cb = codes.shape
    mask_id = model.mask_token_id
    device = codes.device
    valid = torch.arange(num_frames, device=device)[None, :] < code_lengths[:, None]  # (B, T)
    generate_mask = generate_mask & valid[:, :, None]  # (B, T, Q)
    codes[generate_mask] = mask_id
    level = torch.arange(num_cb, device=device).view(1, 1, num_cb).float()  # (1, 1, Q)
    targets = generate_mask.reshape(batch, -1).sum(dim=1).tolist()  # cells per row
    # Which frames are being generated stays fixed for the whole stage, whatever is revealed.
    target_frames = generate_mask.any(dim=2)  # (B, T)
    counts_by_call = _reveal_counts(targets, num_steps, t_shift)
    # Stop after the last call that reveals anything.
    num_calls = max((k + 1 for k, counts in enumerate(counts_by_call) if any(counts)), default=0)

    runner = getattr(model, _RUNNER_ATTR, None)
    if runner is not None:
        # The same calls with the same counts, replayed by the attached runner instead of the loop below.
        return runner.run_stage(
            codes, text_ids, code_lengths, text_lengths, generate_mask, target_frames, uncond_drop_frames,
            counts_by_call[:num_calls], cfg_scale=cfg_scale, layer_penalty=layer_penalty,
            fill=num_steps <= 0 and any(targets),
        )

    for call in range(num_calls):
        still_masked = generate_mask & (codes == mask_id)  # (B, T, Q)
        cond, uncond = _cond_and_uncond(
            model, codes, text_ids, code_lengths, text_lengths, target_frames, uncond_drop_frames, cfg_scale
        )
        tokens, score = _choose(model, cond, uncond, cfg_scale)  # (B, T, Q) each
        del cond, uncond
        score = score - layer_penalty * level  # (B, T, Q)
        score = score.masked_fill(~still_masked, float("-inf"))
        counts = counts_by_call[call]
        if not any(counts):
            continue
        reveal = torch.zeros_like(still_masked)  # (B, T, Q)
        flat_score = score.reshape(batch, -1)  # (B, T * Q)
        for row, count in enumerate(counts):
            if count == 0:
                continue
            picked = torch.topk(flat_score[row], count).indices  # (count,)
            reveal[row].reshape(-1)[picked] = True
        codes = torch.where(reveal, tokens, codes)  # (B, T, Q)

    if num_steps <= 0 and any(targets):
        cond, uncond = _cond_and_uncond(
            model, codes, text_ids, code_lengths, text_lengths, target_frames, uncond_drop_frames, cfg_scale
        )
        fill = _guided(cond, uncond, cfg_scale).argmax(dim=-1)  # (B, T, Q)
        codes = torch.where(generate_mask & (codes == mask_id), fill, codes)
    return codes


@torch.no_grad()
def two_stage_unmask(
    model: nn.Module,
    codes: torch.Tensor,
    text_ids: torch.Tensor,
    code_lengths: torch.Tensor,
    text_lengths: torch.Tensor,
    generate_mask: torch.Tensor,
    *,
    num_steps_a: int,
    num_steps_b: int,
    cfg_scale: float,
    layer_penalty: float,
    t_shift: float,
    uncond_drop_frames: torch.Tensor | None,
) -> torch.Tensor:
    """Fill the coarse levels, then the fine levels with the coarse ones as context.

    The fine levels are all masks while the coarse levels are decoded.

    Args:
        model: The HourGlass model.
        codes: Token grid. Shape: (B, T, Q)
        text_ids: Transcript ids. Shape: (B, S)
        code_lengths: Real frames per row. Shape: (B,)
        text_lengths: Real transcript tokens per row. Shape: (B,)
        generate_mask: True on cells to generate, across both groups. Shape: (B, T, Q)
        num_steps_a: Model calls for levels ``[0, stage_split)``.
        num_steps_b: Model calls for the levels from ``stage_split``.
        cfg_scale: Guidance scale (0.0 = no guidance).
        layer_penalty: Score subtracted per codec level.
        t_shift: Schedule shift.
        uncond_drop_frames: Frames the unguided half sees masked, or ``None``. Shape: (B, T)
    Returns:
        The completed grid. Shape: (B, T, Q)
    """
    coarse = torch.arange(codes.shape[2], device=codes.device) < model.config.stage_split  # (Q,)
    codes = codes.clone()
    codes[generate_mask] = model.mask_token_id  # (B, T, Q)
    shared = {
        "cfg_scale": cfg_scale, "layer_penalty": layer_penalty, "t_shift": t_shift,
        "uncond_drop_frames": uncond_drop_frames,
    }
    codes = progressive_unmask(
        model, codes, text_ids, code_lengths, text_lengths, generate_mask & coarse[None, None, :],
        num_steps=num_steps_a, **shared,
    )  # (B, T, Q)
    return progressive_unmask(
        model, codes, text_ids, code_lengths, text_lengths, generate_mask & ~coarse[None, None, :],
        num_steps=num_steps_b, **shared,
    )  # (B, T, Q)


@torch.no_grad()
def generate_batch(
    model: nn.Module,
    ref_codes: Sequence[torch.Tensor],
    text_ids_rows: Sequence[list[int]],
    target_frames: Sequence[int],
    *,
    num_steps_a: int,
    num_steps_b: int,
    cfg_scale: float,
    layer_penalty: float,
    t_shift: float,
    uncond_drop_ref: bool,
) -> list[torch.Tensor]:
    """Generate the codec tokens of several rows in one decoding loop.

    Each row is laid out from frame 0: its ``R_i`` reference frames, its ``target_frames[i]`` frames to fill,
    then padding up to the longest row. Attention ignores the padding and nothing is generated there. The
    rows share every model call.

    Args:
        model: The HourGlass model.
        ref_codes: Reference codec tokens per row. Shape: (1, R_i, Q) or (R_i, Q)
        text_ids_rows: Token ids of each row's reference transcript and text to speak, joined by a space.
        target_frames: Frames to generate per row, at least 1.
        num_steps_a: Model calls for the coarse levels.
        num_steps_b: Model calls for the fine levels.
        cfg_scale: Guidance scale, ``cond + cfg_scale * (cond - uncond)`` (0.0 = no guidance).
        layer_penalty: Score subtracted per codec level.
        t_shift: Schedule shift, above 0.
        uncond_drop_ref: Mask each row's reference frames in the unguided half.
    Returns:
        One grid per row, in input order. Shape: (1, target_frames[i], Q)
    Raises:
        ValueError: The sequences differ in length or are empty, a reference has a batch of more than one,
            or a target is shorter than one frame.
    """
    if not len(ref_codes) == len(text_ids_rows) == len(target_frames):
        raise ValueError(
            f"ref_codes, text_ids_rows and target_frames must have the same rows, got "
            f"{len(ref_codes)}, {len(text_ids_rows)} and {len(target_frames)}"
        )
    if not ref_codes:
        raise ValueError("generate_batch needs at least one row")
    for i, frames in enumerate(target_frames):
        if frames < 1:
            raise ValueError(f"target_frames[{i}] must be >= 1, got {frames}")
    for i, grid in enumerate(ref_codes):
        if grid.dim() == 3 and grid.shape[0] != 1:
            raise ValueError(f"ref_codes[{i}] holds a batch of {grid.shape[0]}; pass one grid per row")
    grids = [c[0] if c.dim() == 3 else c for c in ref_codes]  # each (R_i, Q)
    device = grids[0].device
    num_cb = grids[0].shape[1]
    batch = len(grids)
    ref_lens = [g.shape[0] for g in grids]
    totals = [r + t for r, t in zip(ref_lens, target_frames, strict=True)]
    max_total = max(totals)
    max_text = max(len(row) for row in text_ids_rows)

    codes = grids[0].new_full((batch, max_total, num_cb), model.mask_token_id)  # (B, T, Q)
    generate_mask = torch.zeros((batch, max_total, num_cb), dtype=torch.bool, device=device)  # (B, T, Q)
    text_ids = torch.zeros((batch, max_text), dtype=torch.long, device=device)  # (B, S)
    for i, (grid, ref_len, total, row) in enumerate(zip(grids, ref_lens, totals, text_ids_rows, strict=True)):
        codes[i, :ref_len] = grid
        generate_mask[i, ref_len:total] = True
        text_ids[i, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)

    uncond_drop_frames = None
    if uncond_drop_ref:
        uncond_drop_frames = torch.zeros((batch, max_total), dtype=torch.bool, device=device)  # (B, T)
        for i, ref_len in enumerate(ref_lens):
            uncond_drop_frames[i, :ref_len] = True

    filled = two_stage_unmask(
        model,
        codes,
        text_ids,
        torch.tensor(totals, dtype=torch.long, device=device),  # (B,)
        torch.tensor([len(row) for row in text_ids_rows], dtype=torch.long, device=device),  # (B,)
        generate_mask,
        num_steps_a=num_steps_a,
        num_steps_b=num_steps_b,
        cfg_scale=cfg_scale,
        layer_penalty=layer_penalty,
        t_shift=t_shift,
        uncond_drop_frames=uncond_drop_frames,
    )  # (B, T, Q)
    return [filled[i : i + 1, ref_lens[i] : totals[i]] for i in range(batch)]
