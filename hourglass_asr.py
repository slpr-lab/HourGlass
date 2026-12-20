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
"""Speech recognition with HourGlass: masked diffusion over the transcript slots.

A clip's codec grid fills the audio part of the sequence, every frame marked as one being predicted, and the
transcript part holds ``ceil(asr_slot_a * frames) + asr_slot_b`` slots, all masked. Text logits are read
where the transcript leaves stage ``asr_exit_stage``. Every model call reveals masked slots greedily by the
position-biased, entropy-bounded rule (PBEB) of MDM-ASR (arXiv 2602.18952): a slot is ranked by its top
probability times ``exp(-pb_lambda * slot)``, and the best-ranked slots are revealed while the summed entropy
of those revealed, less the largest term, stays within ``eb_gamma`` (one slot per call when it is 0). The
hypothesis ends at the first EOS.

Near the end of a row's decode a re-masking loop, after ReMDM (arXiv 2503.00307) as adapted to samplers
that commit by confidence, revisits weak slots: once a row has revealed ``remask_loop_at`` of its slots,
each of its next ``ceil(remask_loop_steps * L)`` calls reveals one slot and masks again the least confident
other revealed slot up to the first EOS, which is then refilled with almost the whole hypothesis in view.
Because the number of slots is fixed, a word the decode spelled with one token too many cannot shrink on
its own; after the decode, a merge pass offers each doubtful pair of neighbouring tokens a single-token
replacement.

Two guards act on every decoded unit, a clip or one piece of a long clip. The collapse guard decodes again,
with audio-side classifier-free guidance, a unit whose hypothesis has too few words for its duration, and
keeps the new hypothesis if it has more words. The loop guard cuts a hypothesis that is one sentence written
several times down to its first copy.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch
from torch import nn

from .hourglass_text import FRAMES_PER_SECOND

__all__ = [
    "ASR_SETTINGS",
    "BRACKETS",
    "FRAMES_PER_SECOND",
    "asr_slots",
    "batches",
    "bracket_ids",
    "collapsed",
    "decode_text_slots",
    "decodes_alone",
    "loop_cut",
    "resolve_settings",
    "transcribe_grids",
    "words",
]

# The recognition settings, in the configuration's order; their defaults live in the configuration
# (`asr_defaults`), never in a signature here.
ASR_SETTINGS = (
    "sampler",
    "pb_lambda",
    "eb_gamma",
    "score",
    "ban_brackets",
    "remask_loop_at",
    "remask_loop_steps",
    "remask_loop_k",
    "merge_pass",
    "merge_prob",
    "merge_conf",
    "collapse_guard",
    "loop_guard",
    "asr_cfg",
    "frame_budget",
)
# The settings one `decode_text_slots` call takes, besides the banned ids.
_DECODE_SETTINGS = (
    "pb_lambda",
    "eb_gamma",
    "remask_loop_at",
    "remask_loop_steps",
    "remask_loop_k",
    "merge_pass",
    "merge_prob",
    "merge_conf",
    "asr_cfg",
)
_COLLAPSE_KEYS = ("rate", "min_seconds", "empty", "check", "fallback")
_LOOP_KEYS = ("min_words",)
# A text token whose decoded string holds one of these characters is never written when brackets are banned.
BRACKETS = "()[]{}<>"
# Matches a word that closes a sentence: a final full stop, question or exclamation mark, then any number of
# closing quotes or brackets.
_SENTENCE_END = re.compile(r"[.?!][\"'”’)\]]*$")
_WORD = re.compile(r"\S+")


def asr_slots(frames: torch.Tensor, a: float, b: int) -> torch.Tensor:
    """Number of transcript slots per clip, ``ceil(a * frames) + b``, with the product in float64.

    Args:
        frames: Frames per clip. Shape: (B,)
        a: Slots per frame.
        b: Slots added to every clip.
    Returns:
        Slots per clip, long. Shape: (B,)
    """
    return torch.ceil(frames.to(torch.float64) * a).long() + b


def _check_decode_settings(
    *,
    remask_loop_at: float,
    remask_loop_steps: float,
    remask_loop_k: int,
    merge_pass: bool,
    merge_prob: float,
    merge_conf: float,
    asr_cfg: float,
) -> None:
    """Refuse a decode the sampler does not define. A setting of a switched-off option is not read."""
    if remask_loop_at != 0 and not (0 < remask_loop_at < 1 and remask_loop_steps > 0 and remask_loop_k == 1):
        raise ValueError(
            f"remask_loop_at {remask_loop_at} must lie strictly between 0 and 1 (0 switches the loop off), "
            f"with a positive remask_loop_steps ({remask_loop_steps}) and remask_loop_k 1 ({remask_loop_k})"
        )
    if merge_pass:
        if asr_cfg != 0.0:
            raise ValueError(f"merge_pass is not defined with audio-side guidance (asr_cfg = {asr_cfg})")
        if not (0.0 <= merge_prob <= 1.0 and merge_conf >= 0.0):
            raise ValueError(
                f"for the merge pass, merge_prob ({merge_prob}) must lie in [0, 1] and merge_conf "
                f"({merge_conf}) must not be negative"
            )


def _slot_logits(
    model: nn.Module,
    codes: torch.Tensor,
    text: torch.Tensor,
    code_lengths: torch.Tensor,
    slots: torch.Tensor,
    frames: torch.Tensor,
) -> torch.Tensor:
    """float32 text logits of the transcript slots, from one model call that stops at the exit stage.

    Args:
        model: The HourGlass model.
        codes: Codec grid, the audio mask id past each row's end. Shape: (B, T, Q)
        text: Slot ids, the text mask id where hidden, 0 past each row's slots. Shape: (B, L)
        code_lengths: Real frames per row. Shape: (B,)
        slots: Slots per row. Shape: (B,)
        frames: True on each row's real frames, all of them predicted. Shape: (B, T)
    Returns:
        Logits of slot 0 onward (the wrapped transcript's BOS is left out). Shape: (B, L, V)
    """
    out = model(codes, text, code_lengths, slots, target_frames=frames, predict_text=True, text_only=True)
    return out["text_logits"][:, 1 : 1 + text.shape[1]].float()


@torch.no_grad()
def decode_text_slots(
    model: nn.Module,
    codes: torch.Tensor,
    code_lengths: torch.Tensor,
    *,
    pb_lambda: float,
    eb_gamma: float,
    banned_ids: Sequence[int],
    remask_loop_at: float,
    remask_loop_steps: float,
    remask_loop_k: int,
    merge_pass: bool,
    merge_prob: float,
    merge_conf: float,
    asr_cfg: float = 0.0,
) -> list[list[int]]:
    """Transcript token ids of each clip in one batch.

    Args:
        model: The HourGlass model.
        codes: Clean codec grids; frames past a row's length are ignored. Shape: (B, T, Q)
        code_lengths: Real frames per row. Shape: (B,)
        pb_lambda: Position penalty: slot i is ranked by its top probability times ``exp(-pb_lambda * i)``.
        eb_gamma: Entropy budget of one call (0 reveals one slot per call).
        banned_ids: Text ids never written (their logits are -inf before every choice); EOS cannot be one.
        remask_loop_at: Share of a row's slots revealed before its re-masking loop starts; 0 turns it off.
        remask_loop_steps: The loop's length as a share of the row's slots.
        remask_loop_k: Slots revealed and masked again per loop call; only 1 is defined.
        merge_pass: Run the merge pass after the decode.
        merge_prob: Probability the merged token needs.
        merge_conf: A pair is tried only if the lower confidence of its two slots is at most this.
        asr_cfg: Audio-side guidance weight w: every call also runs the model with every audio cell masked,
            and the logits become ``cond + w * (cond - uncond)``; 0 makes no second call.
    Returns:
        Per row, its ids before the first EOS (after any accepted merges).
    Raises:
        ValueError: A banned id is EOS or not a text id, or a setting is outside the defined decode.
    """
    config = model.config
    eos, text_mask = config.eos_token_id, config.text_mask_id
    if eos in banned_ids:
        raise ValueError(f"EOS ({eos}) cannot be banned: every hypothesis has to be able to end")
    if banned_ids and not 0 <= min(banned_ids) <= max(banned_ids) < config.text_vocab_size:
        raise ValueError(
            f"every banned id must index the text vocabulary [0, {config.text_vocab_size}); "
            f"got {sorted(banned_ids)}"
        )
    _check_decode_settings(
        remask_loop_at=remask_loop_at, remask_loop_steps=remask_loop_steps, remask_loop_k=remask_loop_k,
        merge_pass=merge_pass, merge_prob=merge_prob, merge_conf=merge_conf, asr_cfg=asr_cfg,
    )
    device = codes.device
    code_lengths = code_lengths.to(device)
    batch = codes.shape[0]
    slots = asr_slots(code_lengths, config.asr_slot_a, config.asr_slot_b)  # (B,)
    width = int(slots.max())
    pos = torch.arange(width, device=device)[None, :]  # (1, L)
    masked = pos < slots[:, None]  # (B, L)
    in_row = masked.clone()  # (B, L) each row's own slots
    # A row's slots start masked; the columns past them hold 0, which attention never reads.
    text = torch.full((batch, width), text_mask, dtype=torch.long, device=device).masked_fill(~masked, 0)
    frames = torch.arange(codes.shape[1], device=device)[None, :] < code_lengths[:, None]  # (B, T)
    codes = codes.masked_fill(~frames[:, :, None], model.mask_token_id)  # (B, T, Q)
    silent = torch.full_like(codes, model.mask_token_id) if asr_cfg != 0.0 else None  # (B, T, Q)
    ban = torch.tensor(sorted(set(banned_ids)), dtype=torch.long, device=device) if banned_ids else None
    lengths = [int(n) for n in slots.tolist()]
    looping = remask_loop_at != 0
    loop_left = [math.ceil(remask_loop_steps * n - 1e-9) if looping else 0 for n in lengths]
    loop_from = [remask_loop_at * n for n in lengths]  # revealed slots at which a row's loop starts
    # Call cap: one call per slot of the widest row, plus the largest remasking-loop budget of any row.
    calls_left = width + max(loop_left, default=0)
    confidence = torch.zeros((batch, width), device=device)  # (B, L) top probability when last revealed
    penalty = torch.exp(-pb_lambda * pos.float())  # (1, L)

    while calls_left > 0 and bool(masked.any()):
        calls_left -= 1
        logits = _slot_logits(model, codes, text, code_lengths, slots, frames)  # (B, L, V)
        if silent is not None:
            free = _slot_logits(model, silent, text, code_lengths, slots, frames)  # (B, L, V)
            logits = logits + asr_cfg * (logits - free)
        # Neither the mask id nor a banned id can be chosen.
        logits[..., text_mask] = -math.inf
        if ban is not None:
            logits[..., ban] = -math.inf
        probs = logits.softmax(-1)  # (B, L, V)
        conf, tok = probs.max(-1)  # (B, L)
        rank = (conf * penalty).masked_fill(~masked, -math.inf)  # (B, L)
        for r in range(batch):
            left = int(masked[r].sum())
            if left == 0:
                continue
            in_loop = loop_left[r] > 0 and lengths[r] - left >= loop_from[r]
            order = rank[r].argsort(descending=True)[:left]  # (left,) best first
            p = probs[r, order]  # (left, V)
            ent = -(p * p.clamp_min(1e-12).log()).sum(-1)  # (left,)
            n = max(1, int(((ent.cumsum(0) - ent.cummax(0).values) <= eb_gamma).sum()))
            if in_loop:
                n = min(left, remask_loop_k)
            pick = order[:n]  # (n,)
            text[r, pick] = tok[r, pick]
            masked[r, pick] = False
            confidence[r, pick] = conf[r, pick]
            if not in_loop:
                continue
            # Mask again the least confident other revealed slot, up to the first EOS (one revealed in
            # this call counts).
            revealed = ~masked[r] & in_row[r]  # (L,)
            ends = revealed & (text[r] == eos)  # (L,)
            first_eos = int(ends.long().argmax()) if bool(ends.any()) else width
            revealed[pick] = False
            others = revealed & (pos[0] <= first_eos)  # (L,)
            if bool(others.any()):
                weakest = confidence[r].masked_fill(~others, math.inf).argsort(stable=True)  # (L,)
                back = weakest[: min(remask_loop_k, int(others.sum()))]
                text[r, back] = text_mask
                masked[r, back] = True
                loop_left[r] -= 1
            else:
                loop_left[r] = 0

    hyps = []
    for r, n in enumerate(lengths):
        ids = text[r, :n].tolist()
        hyps.append(ids[: ids.index(eos)] if eos in ids else ids)
    if merge_pass:
        hyps = _merge_pass(
            model, codes, text, code_lengths, slots, frames, confidence, hyps, ban, merge_prob, merge_conf
        )
    return hyps


def _merge_pass(
    model: nn.Module,
    codes: torch.Tensor,
    text: torch.Tensor,
    code_lengths: torch.Tensor,
    slots: torch.Tensor,
    frames: torch.Tensor,
    confidence: torch.Tensor,
    hyps: Sequence[Sequence[int]],
    ban: torch.Tensor | None,
    merge_prob: float,
    merge_conf: float,
) -> list[list[int]]:
    """The merge pass over a finished batch.

    A row with n ids before its first EOS has the pairs (j, j + 1), ``0 <= j < n``; the last pairs its last
    id with the EOS slot (a row without one counts that side as fully confident). A pair is tried when the
    lower of its two slots' confidences is at most ``merge_conf``. Trying it is one model call on the row's
    finished slots with id j removed, the later ids moved left by one, EOS in the last slot and slot j
    masked; the merged token is slot j's most likely id there. Call m tries every row's m-th pair. A merge
    whose probability reaches ``merge_prob`` is kept; a row keeps its merges by probability, highest first
    (ties to the lower j), skipping any pair next to one kept, and applies them all to its original ids. A
    merged EOS ends the hypothesis there.

    Args:
        model: The HourGlass model.
        codes: The decode's codec grids. Shape: (B, T, Q)
        text: Every slot's final id, 0 past each row's slots. Shape: (B, L)
        code_lengths: Real frames per row. Shape: (B,)
        slots: Slots per row. Shape: (B,)
        frames: True on each row's real frames. Shape: (B, T)
        confidence: Each slot's top probability when it was last revealed. Shape: (B, L)
        hyps: Each row's ids before its first EOS.
        ban: Banned ids, or ``None``. Shape: (N,)
        merge_prob: Probability a merged token needs.
        merge_conf: Highest pair confidence that is tried.
    Returns:
        Each row's ids after its merges.
    """
    eos, text_mask = model.config.eos_token_id, model.config.text_mask_id
    lengths = [int(n) for n in slots.tolist()]
    sure = confidence.tolist()
    tried = []
    for r, ids in enumerate(hyps):
        row = sure[r][: lengths[r]] + [1.0]  # past the last slot: no slot, no doubt
        tried.append([j for j in range(len(ids)) if min(row[j], row[j + 1]) <= merge_conf])
    found: list[list[tuple[int, int, float]]] = [[] for _ in hyps]
    for m in range(max((len(t) for t in tried), default=0)):
        rows = [r for r, t in enumerate(tried) if m < len(t)]
        at = [tried[r][m] for r in rows]
        shifted = text.clone()  # (B, L)
        for r, j in zip(rows, at, strict=True):
            end = lengths[r]
            shifted[r, j : end - 1] = text[r, j + 1 : end]
            shifted[r, end - 1] = eos
            shifted[r, j] = text_mask
        out = model(
            codes, shifted, code_lengths, slots, target_frames=frames, predict_text=True, text_only=True
        )["text_logits"]  # (B, L + 3, V)
        index = torch.tensor(rows, dtype=torch.long, device=text.device)  # (A,)
        where = torch.tensor(at, dtype=torch.long, device=text.device) + 1  # (A,) past the wrapped BOS
        logits = out[index, where].float()  # (A, V) the tried slots only
        del out
        logits[:, text_mask] = -math.inf
        if ban is not None:
            logits[:, ban] = -math.inf
        prob, tok = logits.softmax(-1).max(-1)  # (A,)
        for r, j, t, q in zip(rows, at, tok.tolist(), prob.tolist(), strict=True):
            found[r].append((j, t, q))
    return [_apply_merges(ids, _kept_merges(found[r], merge_prob), eos) for r, ids in enumerate(hyps)]


def _kept_merges(found: Sequence[tuple[int, int, float]], merge_prob: float) -> dict[int, int]:
    """Slot j -> merged id of the merges a row keeps (rule in :func:`_merge_pass`).

    Args:
        found: ``(j, merged id, its probability)`` per tried pair.
        merge_prob: Probability a merged token needs.
    Returns:
        The kept merges.
    """
    kept: dict[int, int] = {}
    for j, token, _ in sorted((f for f in found if f[2] >= merge_prob), key=lambda f: (-f[2], f[0])):
        if all(abs(j - other) > 1 for other in kept):
            kept[j] = token
    return kept


def _apply_merges(ids: Sequence[int], kept: Mapping[int, int], eos: int) -> list[int]:
    """``ids`` with each kept pair (j, j + 1) written as its merged id; a merged EOS ends them at j."""
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i not in kept:
            out.append(int(ids[i]))
            i += 1
        elif kept[i] == eos:
            break
        else:
            out.append(kept[i])
            i += 2
    return out


def bracket_ids(decode: Callable[[list[int]], str], vocab_size: int, special_ids: Iterable[int]) -> list[int]:
    """Ids of the text vocabulary that decode, one at a time, to a string containing a bracket.

    The brackets are the characters of :data:`BRACKETS`. With special tokens skipped by ``decode``, they
    come out empty and so stay allowed.

    Args:
        decode: Token ids to text, special tokens skipped.
        vocab_size: Rows of the model's text table (ids past the tokenizer's decode to "").
        special_ids: BOS, EOS, the audio boundary and the text mask; none of them may be banned.
    Returns:
        The banned ids, ascending.
    Raises:
        ValueError: A special id decodes with a bracket (``decode`` keeps special tokens).
    """
    banned = [i for i in range(vocab_size) if any(c in decode([i]) for c in BRACKETS)]
    kept = sorted(set(special_ids) & set(banned))
    if kept:
        raise ValueError(
            f"decode keeps special tokens (ids {kept} come out with a bracket); give a decode that skips them"
        )
    return banned


def words(text: str) -> int:
    """Number of words in a hypothesis, split on whitespace."""
    return len(text.split())


def collapsed(text: str, frames: int, *, rate: float, min_seconds: float, empty: bool) -> bool:
    """The collapse guard's test: is a hypothesis too short for the duration of its unit?

    Args:
        text: The hypothesis.
        frames: The unit's codec frames.
        rate: Words per second below which a hypothesis counts as collapsed.
        min_seconds: A unit shorter than this never counts.
        empty: Whether a hypothesis with no word can count.
    Returns:
        True when the unit lasts at least ``min_seconds``, has fewer than ``rate`` words per second, and has
        a word or ``empty`` is set.
    """
    seconds = frames / FRAMES_PER_SECOND
    n = words(text)
    return seconds >= min_seconds and (n > 0 or empty) and n < rate * seconds


def loop_cut(text: str, min_words: int) -> tuple[str, int] | None:
    """The loop guard: the first copy of a hypothesis that says one sentence over and over.

    The words (whitespace-separated, compared case-folded, punctuation kept) must be k >= 2 copies of a
    sentence whose last word ends in ``.``, ``?`` or ``!`` (closing quotes or brackets may follow), then at
    most the start of one more copy, whose last word may be cut short. The shortest such sentence is taken;
    if it has fewer than ``min_words`` words the hypothesis is left alone.

    Args:
        text: The hypothesis.
        min_words: Fewest words of a repeated sentence.
    Returns:
        ``(first copy as written in text, k)``, or ``None`` when ``text`` is no such repetition.
    """
    spans = [m.span() for m in _WORD.finditer(text)]
    tokens = [text[start:end].casefold() for start, end in spans]
    for size in range(1, len(tokens) // 2 + 1):
        if not _SENTENCE_END.search(tokens[size - 1]):
            continue
        copies, extra = divmod(len(tokens), size)
        body = len(tokens) - extra
        if any(tokens[i] != tokens[i - size] for i in range(size, body)):
            continue
        rest = tokens[body:]
        if rest and (rest[:-1] != tokens[: len(rest) - 1] or not tokens[len(rest) - 1].startswith(rest[-1])):
            continue
        if size < min_words:
            return None
        return text[spans[0][0] : spans[size - 1][1]], copies
    return None


def batches(units: Sequence[int], frame_budget: int) -> list[list[int]]:
    """Indices of ``units`` grouped for decoding, so that rows x longest frames <= ``frame_budget``.

    Units are taken shortest first (equal lengths in input order) and a group is closed when the next unit
    would break the budget; a unit longer than the budget is a group of its own.

    Args:
        units: Frames of each unit.
        frame_budget: Frames one batch may hold, padding included.
    Returns:
        The groups, in decoding order.
    """
    groups: list[list[int]] = []
    group: list[int] = []
    for i in sorted(range(len(units)), key=lambda k: units[k]):
        if group and (len(group) + 1) * units[i] > frame_budget:
            groups.append(group)
            group = []
        group.append(i)
    if group:
        groups.append(group)
    return groups


def decodes_alone(frames: int, frame_budget: int) -> bool:
    """Whether ``2 * frames > frame_budget``, which makes the unit a group of its own in :func:`batches`.

    Taking such a unit out of the list leaves every other group, and their order, as they were.

    Args:
        frames: The unit's frames.
        frame_budget: Frames one batch may hold.
    Returns:
        Whether the unit always decodes alone.
    """
    return 2 * frames > frame_budget


def _check_guard(name: str, guard: Any, keys: tuple[str, ...]) -> None:
    """Refuse a guard setting that is neither ``None`` (off) nor a dict of exactly ``keys``."""
    if guard is None:
        return
    if not isinstance(guard, Mapping) or set(guard) != set(keys):
        raise ValueError(f"{name} must be None (off) or a dict of exactly {list(keys)}, got {guard!r}")


def _check_settings(settings: Mapping[str, Any]) -> None:
    """Refuse recognition settings outside the decode this module implements."""
    given = set(settings)
    if given != set(ASR_SETTINGS):
        raise ValueError(
            f"recognition settings must hold exactly {list(ASR_SETTINGS)}; missing "
            f"{sorted(set(ASR_SETTINGS) - given)}, unknown {sorted(given - set(ASR_SETTINGS))}"
        )
    if settings["sampler"] != "pbeb":
        raise ValueError(f"sampler {settings['sampler']!r} is not available; the only sampler is 'pbeb'")
    if settings["score"] != "prob":
        raise ValueError(f"score {settings['score']!r} is not available; slots are ranked by 'prob'")
    budget = settings["frame_budget"]
    if not (isinstance(budget, int) and budget >= 1):
        raise ValueError(f"frame_budget must be an integer >= 1, got {budget!r}")
    collapse, loop = settings["collapse_guard"], settings["loop_guard"]
    _check_guard("collapse_guard", collapse, _COLLAPSE_KEYS)
    _check_guard("loop_guard", loop, _LOOP_KEYS)
    if collapse is not None:
        if collapse["check"] != "none":
            raise ValueError(
                f"collapse_guard check {collapse['check']!r} is not available; it must be 'none'"
            )
        if not (collapse["rate"] > 0 and collapse["min_seconds"] >= 0):
            raise ValueError(
                f"collapse_guard needs rate > 0 and min_seconds >= 0, got {collapse['rate']} and "
                f"{collapse['min_seconds']}"
            )
        fallback = collapse["fallback"]
        if not isinstance(fallback, Mapping) or set(fallback) != {"asr_cfg"}:
            raise ValueError(
                f"collapse_guard fallback must be a dict of exactly ['asr_cfg'], got {fallback!r}"
            )
        if settings["asr_cfg"] != 0.0:
            raise ValueError(
                "the collapse guard's re-decode replaces the audio-side guidance of the first decode "
                "(asr_cfg): pass collapse_guard=None with it"
            )
    if loop is not None and not loop["min_words"] >= 1:
        raise ValueError(f"loop_guard needs min_words >= 1, got {loop['min_words']}")
    _check_decode_settings(**{k: settings[k] for k in _DECODE_SETTINGS if k not in ("pb_lambda", "eb_gamma")})


def resolve_settings(defaults: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """The recognition settings of one call: ``overrides`` over ``defaults``, checked.

    Args:
        defaults: Every setting of :data:`ASR_SETTINGS` (the configuration's ``asr_defaults``).
        overrides: Settings to replace for this call. A guard is switched off with ``None``.
    Returns:
        The settings.
    Raises:
        TypeError: An override is not a recognition setting.
        ValueError: ``defaults`` does not hold exactly the settings, or a value is outside the implemented
            decode.
    """
    unknown = sorted(set(overrides) - set(ASR_SETTINGS))
    if unknown:
        raise TypeError(f"unknown recognition settings {unknown}; the settings are {list(ASR_SETTINGS)}")
    stored = set(defaults)
    if stored != set(ASR_SETTINGS):
        raise ValueError(
            f"config.asr_defaults must hold exactly {list(ASR_SETTINGS)}; missing "
            f"{sorted(set(ASR_SETTINGS) - stored)}, unknown {sorted(stored - set(ASR_SETTINGS))}"
        )
    settings = {**defaults, **overrides}
    _check_settings(settings)
    return settings


def _as_grid(grid: torch.Tensor, levels: int) -> torch.Tensor:
    """A clip's codec grid as (T, Q) long, from (T, Q) or (1, T, Q)."""
    if grid.dim() == 3 and grid.shape[0] == 1:
        grid = grid[0]
    if grid.dim() != 2 or grid.shape[1] != levels:
        raise ValueError(
            f"a codec grid must hold {levels} codec levels, as (T, {levels}) or (1, T, {levels}); got "
            f"{tuple(grid.shape)}"
        )
    if grid.shape[0] < 1:
        raise ValueError("a codec grid needs at least one frame")
    return grid.long()


def _decode_units(
    model: nn.Module, grids: Sequence[torch.Tensor], frame_budget: int, settings: Mapping[str, Any]
) -> list[list[int]]:
    """Ids of every grid, decoded in :func:`batches` groups, each zero-padded to its longest grid."""
    device = model.device
    ids: list[list[int]] = [[] for _ in grids]
    for group in batches([g.shape[0] for g in grids], frame_budget):
        longest = max(grids[i].shape[0] for i in group)
        codes = torch.zeros((len(group), longest, grids[group[0]].shape[1]), dtype=torch.long)  # (B, T, Q)
        for row, i in enumerate(group):
            codes[row, : grids[i].shape[0]] = grids[i]
        lengths = torch.tensor([grids[i].shape[0] for i in group], device=device)  # (B,)
        decoded = decode_text_slots(model, codes.to(device), lengths, **settings)
        for i, got in zip(group, decoded, strict=True):
            ids[i] = got
    return ids


@torch.no_grad()
def transcribe_grids(
    model: nn.Module,
    grids: Sequence[torch.Tensor | int],
    *,
    pieces: Sequence[Sequence[torch.Tensor]] | None,
    decode: Callable[[list[int]], str],
    banned_ids: Sequence[int],
    settings: Mapping[str, Any],
) -> list[str]:
    """One transcript per clip: the decode in batches, then the guards on each decoded unit.

    Every clip is decoded whole, in :func:`batches` groups by length. A clip with pieces (a long clip cut at
    pauses, each piece encoded on its own) then has its pieces decoded, grouped among themselves, and its
    whole decode is dropped. That whole decode still runs, so that the pieces do not change how the other
    clips are grouped. It is skipped for a clip with pieces that :func:`decodes_alone`
    (``2 * frames > frame_budget``: more than 500 frames, 40 s, at a budget of 1000). Such a clip may be
    given as its frame count instead of its grid, so a long recording need not be encoded whole; only the
    frame count of a grid given for it is read.

    The decoded units are the clips without pieces, in order, then every piece in clip order. The collapse
    guard decodes again the units it names, grouped among themselves, with the guard's fallback guidance
    and without the merge pass, and keeps a new hypothesis only if it has more words. The loop guard then
    cuts each unit's text. A clip's transcript is its unit's text as decoded, or its pieces' texts stripped
    and joined by single spaces, empty ones left out.

    Args:
        model: The HourGlass model.
        grids: Each clip's codec grid, or its frame count for a clip with pieces that decodes alone.
            Shape: (T_i, Q) or (1, T_i, Q)
        pieces: Each clip's piece grids, empty for a clip decoded whole; ``None`` for no pieces at all.
        decode: Token ids to text, special tokens skipped.
        banned_ids: The bracket ids (:func:`bracket_ids`); read only with ``ban_brackets``.
        settings: Every recognition setting (:func:`resolve_settings`).
    Returns:
        One transcript per clip, in input order.
    Raises:
        ValueError: The settings or the grids are not valid, a frame count stands for a clip whose whole
            decode is needed, or ``ban_brackets`` is on and no id is given.
    """
    _check_settings(settings)
    levels = model.config.num_codebooks
    pieces = [[] for _ in grids] if pieces is None else pieces
    if len(pieces) != len(grids):
        raise ValueError(f"pieces must list one entry per clip, got {len(pieces)} for {len(grids)} clips")
    cut = [[_as_grid(p, levels) for p in row] for row in pieces]
    banned = list(banned_ids) if settings["ban_brackets"] else []
    if settings["ban_brackets"] and not banned:
        raise ValueError("ban_brackets needs the bracket ids in banned_ids (or pass ban_brackets=False)")
    budget = settings["frame_budget"]
    plain = {**{k: settings[k] for k in _DECODE_SETTINGS}, "banned_ids": banned}

    whole: dict[int, torch.Tensor] = {}  # the clips whose whole decode runs
    for i, (grid, row) in enumerate(zip(grids, cut, strict=True)):
        frames = grid.shape[-2] if isinstance(grid, torch.Tensor) else int(grid)
        if row and decodes_alone(frames, budget):
            continue
        if not isinstance(grid, torch.Tensor):
            raise ValueError(
                f"clip {i} is given as {frames} frames, but its whole decode is needed: only a clip with "
                f"pieces and 2 * frames > frame_budget ({budget}) may come without its grid"
            )
        whole[i] = _as_grid(grid, levels)
    whole_ids = dict(zip(whole, _decode_units(model, list(whole.values()), budget, plain), strict=True))
    owner = [i for i, row in enumerate(cut) for _ in row]
    piece_grids = [p for row in cut for p in row]
    piece_ids = _decode_units(model, piece_grids, budget, plain)
    kept = [i for i, row in enumerate(cut) if not row]
    owner = kept + owner
    unit_grids = [whole[i] for i in kept] + piece_grids
    unit_ids = [whole_ids[i] for i in kept] + piece_ids

    collapse, loop = settings["collapse_guard"], settings["loop_guard"]
    if collapse is not None:
        named = [
            u for u, ids in enumerate(unit_ids)
            if collapsed(decode(ids), unit_grids[u].shape[0], rate=collapse["rate"],
                         min_seconds=collapse["min_seconds"], empty=collapse["empty"])
        ]
        again = {**plain, **collapse["fallback"]}
        if again["asr_cfg"] != 0.0:
            again["merge_pass"] = False  # not defined under guidance
        redone = _decode_units(model, [unit_grids[u] for u in named], budget, again)
        for u, ids in zip(named, redone, strict=True):
            if words(decode(ids)) > words(decode(unit_ids[u])):
                unit_ids[u] = ids
    texts = []
    for ids in unit_ids:
        text = decode(ids)
        cut_text = loop_cut(text, loop["min_words"]) if loop is not None else None
        texts.append(text if cut_text is None else cut_text[0])

    out = []
    for i, row in enumerate(cut):
        mine = [t for t, o in zip(texts, owner, strict=True) if o == i]
        out.append(" ".join(t for t in (m.strip() for m in mine) if t) if row else mine[0])
    return out
