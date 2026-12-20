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
"""The training objectives of HourGlass: masked diffusion over the codec token grid and over the transcript.

Text to speech (:func:`tts_loss`) is the objective of Stage 1, the text-to-speech pretraining. A training row
is a transcript and a grid of codec tokens (one token per codec level per 80 ms frame). Per row:

1. a decoding step is drawn. Step one, the coarse step, predicts the coarse levels ``[0, stage_split)``
   while the fine levels are hidden over the target; step two, the fine step, predicts the fine levels with
   the coarse levels given. These are the two conditionals that generation uses, one per decoding step
   (the "stage one" and "stage two" of the names below; not the training stages);
2. the text condition is dropped with ``cfg_drop_prob`` (the unguided branch of classifier-free guidance); a
   dropped row also has no reference;
3. the first frames stay clean as the reference: a ratio of the clip drawn from ``prompt_ratio_range``,
   raised to ``min_ref_frames`` where the clip leaves ``min_target_frames`` after it. A row that is
   ``[another recording of the same speaker | the clip]`` gives its own boundary (``prompt_len``), and with
   ``continuation_prob`` the reference then also takes a clean start of the clip;
4. a mask ratio t is drawn from ``mask_ratio_range``, and each cell of the predicted levels in the target
   frames is masked with probability t.

The loss is the cross-entropy over the masked cells, each weighted by its level's entry of
``codebook_loss_weights`` and by 1/t, divided by the summed weights. Zero-shot voice cloning is masked
infilling as in F5-TTS; the ratio ranges and the drop rate follow OmniVoice's training recipe, and the 1/t
weight is LLaDA's estimator of the masked-diffusion likelihood bound.

Speech recognition (:func:`asr_loss`) is the core of the recognition objective of Stage 2, the joint
training. A recognition row is a clip and its transcript; the clip's tokens stay clean at every level, and
every frame is marked as one being predicted. Per row:

1. the transcript part of the sequence becomes ``ceil(asr_slot_a * frames) + asr_slot_b`` slots: the
   transcript's tokens, then EOS up to the last slot. The markers around the slots (BOS before them, EOS and
   the audio boundary token after them) are never masked; recognition decodes the same layout with every
   slot masked;
2. a mask ratio t is drawn uniformly from 0 to 1, raised to at least 1e-4, and each slot is masked with
   probability t.

The loss is the text cross-entropy over the masked slots, EOS slots included, each weighted by 1/t, divided
by the summed weights and multiplied by ``text_loss_weight``. The text logits are read where the transcript
leaves stage ``asr_exit_stage``, as recognition reads them. Training on the EOS that fills the slots, so
that the model learns where the transcript ends, follows LLaDA's supervised fine-tuning, which pads its
responses with EOS and trains on it as on any other token.

The random numbers are drawn from torch's global generator in the order of the training code; for
recognition, the numbers that code drew first for each row's task and text-to-speech masks are drawn here too
and thrown away. Only the torch package is needed; the model is passed in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from .modeling_hourglass import HourGlassModel

__all__ = [
    "ASRLoss",
    "ASRMasking",
    "ASRObjectiveConfig",
    "TTSLoss",
    "TTSMasking",
    "TTSObjectiveConfig",
    "asr_loss",
    "sample_asr_masking",
    "sample_tts_masking",
    "tts_loss",
]

# The smallest mask ratio the 1/t weight divides by.
_MIN_MASK_RATIO = 1e-4


@dataclass(frozen=True)
class TTSObjectiveConfig:
    """Settings of the text-to-speech objective; the defaults are Stage 1's.

    Attributes:
        stage_one_prob: Probability that a row predicts the coarse levels (stage one).
        cfg_drop_prob: Probability that a row does not see its transcript; such a row has no reference either.
        prompt_ratio_range: ``(low, high)`` of the uniform draw of the reference's share of the clip.
        min_ref_frames: Fewest reference frames of a row that kept its reference; 0 turns the floor off.
        min_target_frames: Frames the floor leaves to predict; on a clip too short for both, the reference
            gives way.
        mask_ratio_range: ``(low, high)`` of the uniform draw of the mask ratio t.
        continuation_prob: Probability that a row with its own reference boundary also keeps a clean start of
            its clip as reference (0 in the first two passes over the data of Stage 1, 0.2 in the third).
        continuation_ratio_range: ``(low, high)`` of that start as a share of the clip; at least
            ``max(min_target_frames, 1)`` frames stay to predict.
        codebook_loss_weights: Weight of each codec level's cells, one entry per level.
    """

    stage_one_prob: float = 0.5
    cfg_drop_prob: float = 0.1
    prompt_ratio_range: tuple[float, float] = (0.0, 0.3)
    min_ref_frames: int = 25
    min_target_frames: int = 13
    mask_ratio_range: tuple[float, float] = (0.0, 1.0)
    continuation_prob: float = 0.0
    continuation_ratio_range: tuple[float, float] = (0.1, 0.75)
    codebook_loss_weights: tuple[float, ...] = (
        7.0, 4.0, 3.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    )


_STAGE1 = TTSObjectiveConfig()


class TTSMasking(NamedTuple):
    """One batch's draw: what the model sees and which cells the loss scores.

    Attributes:
        noisy_codes: The model's input: the mask id on masked cells, on the fine levels of the target in
            stage one, and on frames past each row's length. Shape: (B, T, Q)
        cell_mask: True on the cells the loss scores. Shape: (B, T, Q)
        drop: True on rows that do not see their transcript. Shape: (B,)
        prompt_len: Clean reference frames at the start of each row; the target is the rest. Shape: (B,)
        mask_ratio: Each row's mask ratio t. Shape: (B,)
        stage_one: True on rows that predict the coarse levels. Shape: (B,)
        target_frames: True on the frames being generated. Shape: (B, T)
    """

    noisy_codes: torch.Tensor
    cell_mask: torch.Tensor
    drop: torch.Tensor
    prompt_len: torch.Tensor
    mask_ratio: torch.Tensor
    stage_one: torch.Tensor
    target_frames: torch.Tensor


class TTSLoss(NamedTuple):
    """The objective on one batch.

    Several batches that make one optimizer step are pooled as ``sum(ce_sum) / sum(weight_sum)``.

    Attributes:
        loss: ``ce_sum / weight_sum``; an exact 0 that keeps the graph when no cell is masked. Shape: ()
        ce_sum: The weighted cross-entropy summed over the masked cells, float32. Shape: ()
        weight_sum: The summed cell weights, float32, detached; 0 when no cell is masked. Shape: ()
        masking: The draw.
    """

    loss: torch.Tensor
    ce_sum: torch.Tensor
    weight_sum: torch.Tensor
    masking: TTSMasking


def sample_tts_masking(
    codes: torch.Tensor,
    code_lengths: torch.Tensor,
    *,
    stage_split: int,
    mask_token_id: int,
    config: TTSObjectiveConfig = _STAGE1,
    prompt_len: torch.Tensor | None = None,
) -> TTSMasking:
    """Draw each row's stage, condition drop, reference length and mask (see the module docstring).

    Args:
        codes: Clean codec tokens; values past a row's length are ignored. Shape: (B, T, Q)
        code_lengths: Real frames per row. Shape: (B,)
        stage_split: Codec levels of the coarse group (``config.stage_split`` of the model).
        mask_token_id: The id of a hidden cell (``model.mask_token_id``, the codebook size).
        config: The objective's settings.
        prompt_len: Reference length of each row that brings its own, -1 on a row that does not; ``None`` when
            no row does. A row whose condition is dropped ignores it. Shape: (B,)
    Returns:
        The draw.
    """
    batch, num_frames, num_codebooks = codes.shape
    device = codes.device
    stage_one = torch.rand(batch, device=device) < config.stage_one_prob  # (B,)
    drop = torch.rand(batch, device=device) < config.cfg_drop_prob  # (B,)
    # An unused draw (a reference drop with probability 0), kept for the order of random draws.
    torch.rand(batch, device=device)
    p_lo, p_hi = config.prompt_ratio_range
    prompt_ratio = torch.rand(batch, device=device) * (p_hi - p_lo) + p_lo  # (B,)
    prompt_ratio = torch.where(drop, torch.zeros_like(prompt_ratio), prompt_ratio)  # (B,)
    keep = (code_lengths.to(prompt_ratio.dtype) * prompt_ratio).floor().long()  # (B,)
    if config.min_ref_frames > 0:
        room = (code_lengths - config.min_target_frames).clamp(min=0)  # (B,)
        floored = torch.minimum(keep.clamp(min=config.min_ref_frames), room)  # (B,)
        keep = torch.where(drop, keep, floored)  # (B,)
    if prompt_len is not None:
        given = prompt_len >= 0  # (B,)
        own = torch.minimum(prompt_len.clamp(min=0), code_lengths)  # (B,)
        keep = torch.where(given & ~drop, own, keep)  # (B,)
        if config.continuation_prob > 0:
            cont = torch.rand(batch, device=device) < config.continuation_prob  # (B,)
            cont = cont & given & ~drop  # (B,)
            c_lo, c_hi = config.continuation_ratio_range
            cont_ratio = torch.rand(batch, device=device) * (c_hi - c_lo) + c_lo  # (B,)
            tail = code_lengths - own  # (B,) the row's own clip, after the boundary
            extra = (tail.to(cont_ratio.dtype) * cont_ratio).floor().long()  # (B,)
            room = (tail - max(config.min_target_frames, 1)).clamp(min=0)  # (B,)
            keep = torch.where(cont, own + torch.minimum(extra, room), keep)  # (B,)
    m_lo, m_hi = config.mask_ratio_range
    mask_ratio = torch.rand(batch, device=device) * (m_hi - m_lo) + m_lo  # (B,)

    frames = torch.arange(num_frames, device=device)[None, :]  # (1, T)
    valid = frames < code_lengths[:, None]  # (B, T)
    target = valid & (frames >= keep[:, None])  # (B, T)
    coarse = torch.arange(num_codebooks, device=device) < stage_split  # (Q,)
    predicted = torch.where(stage_one[:, None], coarse[None, :], ~coarse[None, :])  # (B, Q)
    drawn = torch.rand(codes.shape, device=device) < mask_ratio[:, None, None]  # (B, T, Q)
    cell_mask = drawn & target[:, :, None] & predicted[:, None, :]  # (B, T, Q)
    # Stage one hides the fine levels over the whole target, unscored. Stage two hides nothing else.
    hidden = target[:, :, None] & (~predicted)[:, None, :] & stage_one[:, None, None]  # (B, T, Q)
    noisy = codes.masked_fill(cell_mask | hidden | ~valid[:, :, None], mask_token_id)  # (B, T, Q)
    return TTSMasking(noisy, cell_mask, drop, keep, mask_ratio, stage_one, target)


def tts_loss(
    model: HourGlassModel,
    codes: torch.Tensor,
    text_ids: torch.Tensor,
    code_lengths: torch.Tensor,
    text_lengths: torch.Tensor,
    *,
    config: TTSObjectiveConfig = _STAGE1,
    prompt_len: torch.Tensor | None = None,
) -> TTSLoss:
    """The text-to-speech objective on one batch: draw the masks, run the model, score the masked cells.

    The cross-entropy is computed in float32 whatever the model's dtype.

    Args:
        model: A ``HourGlassModel`` (its ``mask_token_id``, ``config.stage_split`` and ``forward`` are used).
        codes: Clean codec tokens; values past a row's length are ignored. Shape: (B, T, Q)
        text_ids: Transcript ids without the markers the model adds; for a row that brings its own reference,
            the reference's transcript followed by the clip's. Shape: (B, S)
        code_lengths: Real frames per row. Shape: (B,)
        text_lengths: Real transcript tokens per row. Shape: (B,)
        config: The objective's settings; ``codebook_loss_weights`` needs Q entries.
        prompt_len: Reference length of each row that brings its own, -1 on a row that does not. Shape: (B,)
    Returns:
        The loss, its weighted sum and summed weights, and the draw.
    Raises:
        ValueError: ``codebook_loss_weights`` does not have one entry per codec level.
    """
    num_codebooks = codes.shape[2]
    if len(config.codebook_loss_weights) != num_codebooks:
        raise ValueError(
            f"codebook_loss_weights has {len(config.codebook_loss_weights)} entries for {num_codebooks} "
            "codec levels"
        )
    masking = sample_tts_masking(
        codes, code_lengths, stage_split=model.config.stage_split, mask_token_id=model.mask_token_id,
        config=config, prompt_len=prompt_len,
    )
    logits = model(
        masking.noisy_codes, text_ids, code_lengths, text_lengths, drop=masking.drop,
        target_frames=masking.target_frames,
    )["logits"]  # (B, T, Q, V)
    targets = codes[masking.cell_mask]  # (N,)
    if targets.numel() == 0:
        # Nothing masked (t near 0 on every row): an exact zero rather than 0/0, still part of the graph.
        zero = (logits.sum() * 0.0).float()  # ()
        return TTSLoss(zero, zero, codes.new_zeros((), dtype=torch.float32), masking)
    per_cell = F.cross_entropy(logits[masking.cell_mask].float(), targets, reduction="none")  # (N,)
    level_weights = torch.tensor(config.codebook_loss_weights, dtype=torch.float32, device=codes.device)
    cell_level = torch.arange(num_codebooks, device=codes.device).expand_as(codes)[masking.cell_mask]  # (N,)
    cell_t = masking.mask_ratio.view(-1, 1, 1).expand_as(codes)[masking.cell_mask]  # (N,)
    cell_weights = level_weights[cell_level] / cell_t.clamp_min(_MIN_MASK_RATIO)  # (N,)
    weight_sum = cell_weights.sum()  # ()
    ce_sum = (per_cell * cell_weights).sum()  # ()
    return TTSLoss(ce_sum / weight_sum, ce_sum, weight_sum.detach(), masking)


# Stage 2's text-to-speech masking: Stage 1's settings with continuation on, as in Stage 1's third pass.
_STAGE2_TTS = TTSObjectiveConfig(continuation_prob=0.2)


@dataclass(frozen=True)
class ASRObjectiveConfig:
    """Settings of the speech recognition objective; the defaults are Stage 2's.

    The slot rule and the text ids are the model's configuration (``asr_slot_a``, ``asr_slot_b``,
    ``text_mask_id`` and the marker ids), the ones recognition uses.

    Attributes:
        text_loss_weight: Multiplies the text cross-entropy. Stage 2 added the text term at this weight to the
            text-to-speech term of the same micro-batch; on recognition rows alone it scales the loss and its
            gradient.
        tts_masking: Text-to-speech masking settings whose draws are made and thrown away before the text
            masks, for the order of random draws. With ``continuation_prob`` above 0 the draws take two more
            numbers per row.
    """

    text_loss_weight: float = 2.835
    tts_masking: TTSObjectiveConfig = _STAGE2_TTS


_STAGE2 = ASRObjectiveConfig()


class ASRMasking(NamedTuple):
    """One batch's draw: the transcript slots the model reads and which of them the loss scores.

    S_w is the wider of the given ``text_ids`` and the largest slot count, plus the 3 markers.

    Attributes:
        text_ids: The targets as the model reads them: BOS, the transcript followed by EOS up to the row's
            slot count, EOS and the audio boundary token; 0 after a row's end. Shape: (B, S_w)
        noisy_text: The model's text input: ``text_ids`` with the text mask id on the masked slots.
            Shape: (B, S_w)
        text_lengths: Real tokens per row of ``text_ids``, the slot count plus 3. Shape: (B,)
        cell_mask: True on the masked slots, which the loss scores. Shape: (B, S_w)
        mask_ratio: Each row's text mask ratio t. Shape: (B,)
        slots: Transcript slots per row, ``ceil(asr_slot_a * frames) + asr_slot_b``. Shape: (B,)
    """

    text_ids: torch.Tensor
    noisy_text: torch.Tensor
    text_lengths: torch.Tensor
    cell_mask: torch.Tensor
    mask_ratio: torch.Tensor
    slots: torch.Tensor


class ASRLoss(NamedTuple):
    """The recognition objective on one batch.

    Several batches that make one optimizer step are pooled as ``sum(ce_sum) / sum(weight_sum)``.

    Attributes:
        loss: ``ce_sum / weight_sum``; an exact 0 that keeps the graph when no slot is masked. Shape: ()
        ce_sum: The weighted cross-entropy summed over the masked slots, times ``text_loss_weight``, float32.
            Shape: ()
        weight_sum: The summed slot weights, float32, detached; 0 when no slot is masked. Shape: ()
        masking: The draw.
    """

    loss: torch.Tensor
    ce_sum: torch.Tensor
    weight_sum: torch.Tensor
    masking: ASRMasking


def sample_asr_masking(
    model: HourGlassModel,
    codes: torch.Tensor,
    text_ids: torch.Tensor,
    code_lengths: torch.Tensor,
    text_lengths: torch.Tensor,
    *,
    config: ASRObjectiveConfig = _STAGE2,
) -> ASRMasking:
    """Lay each transcript out in its slots and draw the slots to mask (see the module docstring).

    Args:
        model: A ``HourGlassModel`` (its ``config``, ``mask_token_id`` and ``wrap_text`` are used, not its
            forward).
        codes: Clean codec tokens; only the shape is read. Shape: (B, T, Q)
        text_ids: Transcript ids without the markers the model adds. Shape: (B, S)
        code_lengths: Real frames per row. Shape: (B,)
        text_lengths: Real transcript tokens per row. Shape: (B,)
        config: The objective's settings.
    Returns:
        The draw.
    Raises:
        ValueError: A row has no frames, an empty transcript, or a transcript longer than its slots.
    """
    batch, device = codes.shape[0], codes.device
    settings = model.config
    # The slot rule, with the product in float64 as recognition computes it.
    slots = torch.ceil(code_lengths.to(torch.float64) * settings.asr_slot_a).long()  # (B,)
    slots = slots + settings.asr_slot_b  # (B,)
    unfit = (code_lengths <= 0) | (text_lengths <= 0) | (text_lengths > slots)  # (B,)
    if bool(unfit.any()):
        rows = unfit.nonzero().flatten().tolist()
        raise ValueError(
            f"rows {rows} cannot be recognition rows: each needs at least one frame and a transcript of 1 to "
            f"ceil({settings.asr_slot_a} * frames) + {settings.asr_slot_b} tokens (frames "
            f"{code_lengths[unfit].tolist()}, tokens {text_lengths[unfit].tolist()})"
        )
    # Each row's task and text-to-speech masks are drawn first and not used, for the order of random draws.
    torch.rand(batch, device=device)
    sample_tts_masking(
        codes, code_lengths, stage_split=settings.stage_split, mask_token_id=model.mask_token_id,
        config=config.tts_masking, prompt_len=torch.full((batch,), -1, dtype=torch.long, device=device),
    )
    width = max(text_ids.shape[1], int(slots.max()))
    pos = torch.arange(width, device=device)[None, :]  # (1, S')
    padded = F.pad(text_ids, (0, width - text_ids.shape[1]))  # (B, S')
    eos = torch.full_like(padded, settings.eos_token_id)  # (B, S')
    in_slots = torch.where(pos < text_lengths[:, None], padded, eos)  # (B, S') the transcript, then EOS
    in_slots = torch.where(pos < slots[:, None], in_slots, torch.zeros_like(in_slots))  # (B, S')
    wrapped, wrapped_lengths = model.wrap_text(in_slots, slots)  # (B, S_w), (B,)
    pos_w = torch.arange(wrapped.shape[1], device=device)[None, :]  # (1, S_w)
    slot = (pos_w >= 1) & (pos_w < 1 + slots[:, None])  # (B, S_w) the slots, after BOS
    mask_ratio = torch.rand(batch, device=device).clamp_min(_MIN_MASK_RATIO)  # (B,)
    cell_mask = slot & (torch.rand(wrapped.shape, device=device) < mask_ratio[:, None])  # (B, S_w)
    noisy = wrapped.masked_fill(cell_mask, settings.text_mask_id)  # (B, S_w)
    return ASRMasking(wrapped, noisy, wrapped_lengths, cell_mask, mask_ratio, slots)


def asr_loss(
    model: HourGlassModel,
    codes: torch.Tensor,
    text_ids: torch.Tensor,
    code_lengths: torch.Tensor,
    text_lengths: torch.Tensor,
    *,
    config: ASRObjectiveConfig = _STAGE2,
) -> ASRLoss:
    """The recognition objective on one batch: lay out and mask the slots, run the model, score the slots.

    Every row is a recognition row: one clip and its transcript, with no other recording as reference. The
    model call stops at the exit stage (``text_only``), so the stages after it, the final norm and the audio
    heads take no part in this loss. The cross-entropy is computed in float32 whatever the model's dtype.

    Args:
        model: A ``HourGlassModel``.
        codes: Clean codec tokens; values past a row's length are ignored. Shape: (B, T, Q)
        text_ids: Transcript ids without the markers the model adds. Shape: (B, S)
        code_lengths: Real frames per row. Shape: (B,)
        text_lengths: Real transcript tokens per row. Shape: (B,)
        config: The objective's settings.
    Returns:
        The loss, its weighted sum and summed weights, and the draw.
    Raises:
        ValueError: A row has no frames, an empty transcript, or a transcript longer than its slots.
    """
    masking = sample_asr_masking(model, codes, text_ids, code_lengths, text_lengths, config=config)
    frames = torch.arange(codes.shape[1], device=codes.device)[None, :] < code_lengths[:, None]  # (B, T)
    logits = model(
        codes, masking.noisy_text, code_lengths, masking.text_lengths, target_frames=frames,
        predict_text=True, text_only=True, text_wrapped=True,
    )["text_logits"]  # (B, S_w, V_text)
    targets = masking.text_ids[masking.cell_mask]  # (N,)
    if targets.numel() == 0:
        # Nothing masked (t near 0 on every row): an exact zero rather than 0/0, still part of the graph.
        zero = (logits.sum() * 0.0).float()  # ()
        return ASRLoss(zero, zero, codes.new_zeros((), dtype=torch.float32), masking)
    per_slot = F.cross_entropy(logits[masking.cell_mask].float(), targets, reduction="none")  # (N,)
    slot_t = masking.mask_ratio[:, None].expand_as(masking.cell_mask)[masking.cell_mask]  # (N,)
    slot_weights = 1.0 / slot_t  # (N,)
    weight_sum = slot_weights.sum()  # ()
    ce_sum = config.text_loss_weight * (per_slot * slot_weights).sum()  # ()
    return ASRLoss(ce_sum / weight_sum, ce_sum, weight_sum.detach(), masking)
