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
"""Fine-tune HourGlass on your own recordings with an objective of ``training_hourglass``.

A minimal example in one process on one device; see ``TRAINING.md``. Run it from a folder that holds this
file and ``training_hourglass.py``::

    python train_tts.py --data train.jsonl --output-dir hourglass-tts-finetuned

``--task asr`` trains speech recognition (``asr_loss``) on the same kind of file instead of text-to-speech
(``tts_loss``); a clip whose transcript does not fit its recognition slots is then left out, and
``--train-blocks`` counts the blocks up to the recognition exit.

``--data`` is a JSON Lines file with one clip per line, ``{"audio": path, "text": transcript}``; a relative
path is read from the file's folder, and clips longer than ``--max-seconds`` are left out. The weights and
the optimizer state are float32 by default (``--dtype``); with float32 weights on CUDA the forward pass runs
under bfloat16 autocast. At the end ``save_pretrained`` writes the weights to ``--output-dir``; the processor
is unchanged and is loaded from ``--processor`` (by default ``--model``). ``TRAINING.md`` gives the optimizer
settings and the other options.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import soundfile
import torch
from torch import nn

if __package__:
    from .training_hourglass import ASRObjectiveConfig, TTSObjectiveConfig, asr_loss, tts_loss
else:  # run as a script from this repository's folder
    from training_hourglass import ASRObjectiveConfig, TTSObjectiveConfig, asr_loss, tts_loss

__all__ = [
    "Example", "collate", "encode_examples", "fitting_transcripts", "load", "main", "parameter_groups",
    "read_examples", "select_trainable", "train",
]

# Files read and encoded per processor call.
_ENCODE_CHUNK = 32


class Example(NamedTuple):
    """One training clip.

    Attributes:
        codes: The clip's codec tokens. Shape: (T, Q)
        text_ids: Its transcript's token ids, without special tokens.
    """

    codes: torch.Tensor
    text_ids: list[int]


def read_examples(path: str | Path) -> list[dict[str, str]]:
    """The clips of a JSON Lines file: one ``{"audio": path, "text": transcript}`` object per line.

    Blank lines are skipped. A relative ``audio`` path is taken from the file's folder.

    Args:
        path: The JSON Lines file.
    Returns:
        One ``{"audio", "text"}`` dict per clip, in file order.
    Raises:
        ValueError: A line is not an object with a string ``audio`` and a string ``text``.
    """
    path = Path(path)
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not (isinstance(row, dict) and all(isinstance(row.get(key), str) for key in ("audio", "text"))):
            raise ValueError(f"{path}:{number}: expected an object with string fields 'audio' and 'text'")
        rows.append({"audio": str(path.parent / row["audio"]), "text": row["text"]})
    return rows


def encode_examples(
    processor: Any, rows: Sequence[dict[str, str]], *, max_seconds: float, log: Callable[[str], None] = print
) -> list[Example]:
    """Encode each clip's audio with the codec and tokenize its transcript.

    A clip whose file header gives more than ``max_seconds`` is left out before it is read. The audio goes
    through ``processor.prepare_asr`` with ``max_input_seconds=0``, which reads a file as the reference reader
    of ``prepare_tts`` does (soundfile, the mean of the channels, librosa's ``soxr_hq`` resampling to 24 kHz)
    and encodes it whole. The transcript goes through ``processor.encode_text``.

    Args:
        processor: A ``HourGlassProcessor``.
        rows: From :func:`read_examples`.
        max_seconds: Longest clip kept, in seconds (one line is logged for those left out).
        log: Where the line goes.
    Returns:
        The kept clips, in order.
    Raises:
        ValueError: No clip is left, or a kept clip has an empty transcript.
    """
    kept = [row for row in rows if soundfile.info(row["audio"]).duration <= max_seconds]
    if len(kept) < len(rows):
        log(f"left out {len(rows) - len(kept)} clips longer than {max_seconds} s")
    examples: list[Example] = []
    for start in range(0, len(kept), _ENCODE_CHUNK):
        chunk = kept[start : start + _ENCODE_CHUNK]
        units = processor.prepare_asr([row["audio"] for row in chunk], max_input_seconds=0)
        for row, unit in zip(chunk, units, strict=True):
            text_ids = processor.encode_text(row["text"].strip())
            if not text_ids:
                raise ValueError(f"{row['audio']}: the transcript is empty")
            examples.append(Example(codes=unit.grid, text_ids=text_ids))
    if not examples:
        raise ValueError("no clip to train on")
    return examples


def collate(
    examples: Sequence[Example], mask_token_id: int, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a batch of clips to its longest clip and transcript.

    Padded frames hold ``mask_token_id`` and padded text positions 0; the model reads neither.

    Args:
        examples: The batch.
        mask_token_id: The model's mask id.
        device: Where the tensors go.
    Returns:
        ``(codes, text_ids, code_lengths, text_lengths)`` with shapes (B, T, Q), (B, S), (B,) and (B,).
    """
    code_lengths = torch.tensor([len(e.codes) for e in examples], dtype=torch.long)  # (B,)
    text_lengths = torch.tensor([len(e.text_ids) for e in examples], dtype=torch.long)  # (B,)
    shape = (len(examples), int(code_lengths.max()), examples[0].codes.shape[1])
    codes = torch.full(shape, mask_token_id, dtype=torch.long)  # (B, T, Q)
    text_ids = torch.zeros((len(examples), int(text_lengths.max())), dtype=torch.long)  # (B, S)
    for row, example in enumerate(examples):
        codes[row, : len(example.codes)] = example.codes
        text_ids[row, : len(example.text_ids)] = torch.tensor(example.text_ids, dtype=torch.long)
    return codes.to(device), text_ids.to(device), code_lengths.to(device), text_lengths.to(device)


def select_trainable(model: nn.Module, train_blocks: int, task: str = "tts") -> list[nn.Parameter]:
    """Freeze the model except the parameters to train, and return those.

    ``train_blocks`` -1 trains every parameter but the text embedding table.
    ``train_blocks`` N >= 0 trains, for ``task`` ``"tts"``, the codebook heads, the backbone's final norm and
    the last N Transformer blocks in the order the backbone runs them, each with its convolution module; for
    ``"asr"``, the norm of the recognition read-out and the last N blocks up to the end of the exit stage
    (``config.asr_exit_stage``), since the recognition loss reaches no block after it. The resampling taps
    and gates of the lower-rate stages stay frozen. Training fewer parameters needs less memory: frozen
    parameters have no gradient and no optimizer state.

    Args:
        model: A ``HourGlassModel``.
        train_blocks: -1, or the number of last blocks to train.
        task: ``"tts"`` or ``"asr"``.
    Returns:
        The trainable parameters.
    Raises:
        ValueError: ``task`` is neither, or ``train_blocks`` is below -1 or above the number of blocks it can
            count.
    """
    if task not in ("tts", "asr"):
        raise ValueError(f"task must be 'tts' or 'asr', got {task!r}")
    stages = model.backbone.stages
    if task == "asr":
        stages = stages[: model.config.asr_exit_stage + 1]
    blocks = [block for stage in stages for block in stage]
    if not -1 <= train_blocks <= len(blocks):
        raise ValueError(f"train_blocks must be -1 or 0-{len(blocks)}, got {train_blocks}")
    model.requires_grad_(train_blocks == -1)
    if train_blocks >= 0:
        heads = (model.asr_exit_norm,) if task == "asr" else (model.codebook_heads, model.backbone.norm)
        for module in (*heads, *blocks[len(blocks) - train_blocks :]):
            module.requires_grad_(True)
    model.text_embedding.requires_grad_(False)
    return [param for param in model.parameters() if param.requires_grad]


def fitting_transcripts(
    examples: Sequence[Example], slot_a: float, slot_b: int, log: Callable[[str], None] = print
) -> list[Example]:
    """The clips whose transcript fits the recognition slots, ``ceil(slot_a * frames) + slot_b`` tokens.

    ``asr_loss`` refuses a row whose transcript does not fit. One line is logged for those left out.

    Args:
        examples: From :func:`encode_examples`.
        slot_a: The model's ``asr_slot_a``.
        slot_b: The model's ``asr_slot_b``.
        log: Where the line goes.
    Returns:
        The clips that fit, in order.
    Raises:
        ValueError: No clip fits.
    """
    kept = [e for e in examples if len(e.text_ids) <= math.ceil(slot_a * len(e.codes)) + slot_b]
    if len(kept) < len(examples):
        log(f"left out {len(examples) - len(kept)} clips whose transcript does not fit the recognition slots")
    if not kept:
        raise ValueError("no clip's transcript fits the recognition slots")
    return kept


def parameter_groups(params: Sequence[nn.Parameter], weight_decay: float) -> list[dict[str, Any]]:
    """AdamW groups as in Stage 1: decay on matrices (two or more dimensions), none on norms and biases.

    Args:
        params: The trainable parameters.
        weight_decay: Decay of the matrices.
    Returns:
        The decayed group, then the exempt one.
    """
    return [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": weight_decay},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]


def train(
    model: nn.Module,
    examples: Sequence[Example],
    *,
    steps: int,
    batch_size: int,
    lr: float,
    warmup: int,
    train_blocks: int = -1,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    seed: int = 0,
    task: str = "tts",
    objective: TTSObjectiveConfig | ASRObjectiveConfig | None = None,
    autocast_dtype: torch.dtype | None = None,
    log: Callable[[str], None] = print,
) -> list[float]:
    """Fine-tune ``model`` in place with the text-to-speech or the speech recognition objective.

    Each step takes the next ``batch_size`` clips of a shuffled order (shuffled again after each pass) and
    trains on them: for ``task`` ``"tts"`` as in-clip rows of :func:`tts_loss` (no row brings another
    recording as reference), for ``"asr"`` as recognition rows of :func:`asr_loss` (every transcript must fit
    its slots; see :func:`fitting_transcripts`). The loss is computed under ``torch.autocast`` with
    ``autocast_dtype`` when it is given. AdamW (betas 0.9 and 0.999, eps 1e-8) updates the parameters
    :func:`select_trainable` leaves trainable, in their own dtype; the gradient is clipped to norm
    ``grad_clip``; the learning rate rises linearly over ``warmup`` steps, as ``lr * (step + 1) / warmup``,
    and then holds at ``lr``. The model is in training mode while it runs and is left in eval mode.

    Args:
        model: A ``HourGlassModel``, on the device to train on.
        examples: From :func:`encode_examples`.
        steps: Optimizer steps.
        batch_size: Clips per step.
        lr: Peak learning rate.
        warmup: Warmup steps; 0 starts at ``lr``.
        train_blocks: See :func:`select_trainable`.
        weight_decay: AdamW decay of the matrices.
        grad_clip: Gradient norm limit.
        seed: Seeds the clip order and torch's global generator, which the objective draws from.
        task: ``"tts"`` or ``"asr"``; it also picks the trained blocks (see :func:`select_trainable`).
        objective: The objective's settings, a ``TTSObjectiveConfig`` for ``"tts"`` and an
            ``ASRObjectiveConfig`` for ``"asr"``; ``None`` takes Stage 1's or Stage 2's.
        autocast_dtype: The compute dtype of ``torch.autocast`` on the model's device; ``None`` computes in
            the weights' dtype.
        log: Gets one line per step.
    Returns:
        The loss of each step.
    """
    if objective is None:
        objective = ASRObjectiveConfig() if task == "asr" else TTSObjectiveConfig()
    wanted = ASRObjectiveConfig if task == "asr" else TTSObjectiveConfig
    if not isinstance(objective, wanted):
        raise TypeError(f"task {task!r} needs a {wanted.__name__}, got {type(objective).__name__}")
    params = select_trainable(model, train_blocks, task)
    optimizer = torch.optim.AdamW(
        parameter_groups(params, weight_decay), lr=lr, betas=(0.9, 0.999), eps=1e-8
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup) if warmup > 0 else 1.0
    )
    device = next(model.parameters()).device
    rng = random.Random(seed)
    torch.manual_seed(seed)
    order: list[int] = []
    losses = []
    model.train()
    try:
        for step in range(1, steps + 1):
            batch = []
            while len(batch) < batch_size:
                if not order:
                    order = list(range(len(examples)))
                    rng.shuffle(order)
                batch.append(examples[order.pop()])
            codes, text_ids, code_lengths, text_lengths = collate(batch, model.mask_token_id, device)
            with torch.autocast(
                device.type, dtype=autocast_dtype or torch.bfloat16, enabled=autocast_dtype is not None
            ):
                if isinstance(objective, ASRObjectiveConfig):
                    loss = asr_loss(model, codes, text_ids, code_lengths, text_lengths, config=objective).loss
                else:
                    loss = tts_loss(model, codes, text_ids, code_lengths, text_lengths, config=objective).loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip)
            rate = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
            log(f"step {step}/{steps} loss {losses[-1]:.4f} grad_norm {float(grad_norm):.3f} lr {rate:.3g}")
    finally:
        model.eval()
    return losses


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune HourGlass with the text-to-speech or the speech recognition objective (a "
                    "single-process example)."
    )
    parser.add_argument("--data", required=True, help='JSON Lines of {"audio": path, "text": transcript}')
    parser.add_argument(
        "--task", choices=("tts", "asr"), default="tts",
        help="tts trains text-to-speech, asr speech recognition (default tts)",
    )
    parser.add_argument("--output-dir", required=True, help="where the trained weights are saved")
    parser.add_argument("--model", default="slpr-lab/HourGlass-8B", help="Hub id or local folder")
    parser.add_argument(
        "--processor", default=None,
        help="Hub id or local folder of the processor (default: --model); give the Hub id when --model is a "
             "fine-tuned output folder, which holds no processor files",
    )
    parser.add_argument("--lr", type=float, default=1e-5, help="peak learning rate (default 1e-5)")
    parser.add_argument("--steps", type=int, default=1000, help="optimizer steps (default 1000)")
    parser.add_argument("--batch-size", type=int, default=4, help="clips per step (default 4)")
    parser.add_argument("--warmup", type=int, default=100, help="linear warmup steps (default 100)")
    parser.add_argument(
        "--train-blocks", type=int, default=4,
        help="train only the last N Transformer blocks and, for tts, the codebook heads and the final norm "
             "(for asr: blocks up to the recognition exit and the exit norm), which needs less memory; -1 "
             "trains every parameter but the text embedding (default 4)",
    )
    parser.add_argument(
        "--dtype", choices=("float32", "bfloat16"), default="float32",
        help="dtype of the weights and the optimizer state (default float32; on CUDA the forward pass of "
             "float32 weights runs under bfloat16 autocast)",
    )
    parser.add_argument("--device", default=None, help="default cuda when available, else cpu")
    parser.add_argument("--max-seconds", type=float, default=30.0, help="leave out longer clips (default 30)")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def load(model_id: str, processor_id: str, dtype: torch.dtype, device: str) -> tuple[nn.Module, Any]:
    """The model in ``dtype`` on ``device``, and the processor, its codec in exact float32 on ``device``."""
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype).to(device)
    processor = AutoProcessor.from_pretrained(
        processor_id, trust_remote_code=True, device=device, codec_tf32=False
    )
    return model, processor


def main(argv: Sequence[str] | None = None) -> None:
    """Command line entry point; ``--help`` lists the options."""
    args = _parse(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    # Stage 1's mixed precision: float32 weights and optimizer state, bfloat16 compute on the GPU.
    autocast = torch.bfloat16 if torch.device(device).type == "cuda" and dtype == torch.float32 else None
    model, processor = load(args.model, args.processor or args.model, dtype, device)
    examples = encode_examples(processor, read_examples(args.data), max_seconds=args.max_seconds)
    processor.move_codec("cpu")  # the codec is not used again; its memory goes back to training
    if args.task == "asr":
        examples = fitting_transcripts(examples, model.config.asr_slot_a, model.config.asr_slot_b)
    compute = ", bfloat16 compute" if autocast is not None else ""
    print(f"{len(examples)} clips; training {args.task} with {args.dtype} weights{compute} on {device}")
    train(
        model, examples, steps=args.steps, batch_size=args.batch_size, lr=args.lr, warmup=args.warmup,
        train_blocks=args.train_blocks, seed=args.seed, task=args.task, autocast_dtype=autocast,
    )
    model.save_pretrained(args.output_dir)
    print(f"saved to {args.output_dir}")


if __name__ == "__main__":
    main()
