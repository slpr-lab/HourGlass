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
"""Processor of HourGlass: the text tokenizer, the audio codec, and the steps before and after the model.

Speech synthesis is three steps:

1. :meth:`HourGlassProcessor.prepare_tts` reads the reference recording (with ``ref_denoise=True``, a copy
   cleaned by DeepFilterNet3; see ``hourglass_denoise``), encodes it with the codec, measures how much of it
   is speech, separates runs of a repeated word with commas, cuts a long text into segments, and works out
   how many 80 ms frames each sequence gets (a :class:`TTSPlan`);
2. the model fills those frames with codec tokens (``HourGlassModel.generate_codes``);
3. :meth:`HourGlassProcessor.finish_tts` decodes each sequence, joins the segments of a split text, trims
   the silent tail of an output over 30 seconds and appends a short stretch of digital silence.

``HourGlassModel.generate_speech`` given several requests runs the same work in finer steps: the reference
read and plan (``hourglass_reader``; on CUDA it runs in worker processes by default, ahead of the encodes,
unless the processor is in low-memory mode or the model has float32 weights), the encode, the decode of each
sequence, and the rest of ``finish_tts`` (``_SpeechSteps``). ``prepare_tts`` and ``finish_tts`` are
compositions of these steps.

Speech recognition: :meth:`HourGlassProcessor.prepare_asr` reads each recording, resamples it to 24 kHz and
encodes it; a recording longer than ``max_input_seconds`` is also cut at its pauses and each piece encoded on
its own (an :class:`AsrUnit` per recording). The model then decodes the transcripts
(``HourGlassModel.transcribe``), and :meth:`HourGlassProcessor.finish_asr` hands them back.

The defaults of these steps are in ``processor_config.json``; the model's decoding defaults are in
``config.json``. The codec is the MOSS Audio Tokenizer, loaded from the Hugging Face Hub at the revision
``config.json`` names (code and weights alike, through its own remote code) and run in float32, with TF32 for
each encode and decode unless the processor is built with ``codec_tf32=False``.
All audio libraries are imported at the top of this file and of the audio module, so a missing package is
reported when the processor is loaded.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Any

import librosa
import numpy as np
import soundfile
import torch
from transformers import AutoModel, PreTrainedTokenizerFast, ProcessorMixin
from transformers.utils import cached_file

from .hourglass_asr import FRAMES_PER_SECOND, bracket_ids, decodes_alone
from .hourglass_audio import (
    CODEC_RATE,
    SAMPLES_PER_FRAME,
    SileroVAD,
    VoicedFallback,
    assemble_segments,
    pad_tail,
    pause_cuts,
    trim_long_tail,
)
from .hourglass_codec_launches import FastPath, install
from .hourglass_denoise import Denoiser, denoise_reference, load_weights, onnx_denoiser
from .hourglass_reader import (
    ReadWorkers,
    Reference,
    WorkerStartError,
    length_options,
    read_reference,
    reference_texts,
)
from .hourglass_text import estimate_target_length, speech_frames

__all__ = ["VAD_FILE", "VAD_SHA256", "AsrUnit", "HourGlassProcessor", "TTSPlan"]

logger = logging.getLogger(__name__)

# Pauses are found, and a long recording is cut, on a 16 kHz copy of it.
ASR_CUT_RATE = 16_000
# Hub options for reading this repository's own files (tokenizer, processor_config.json, config.json, the
# Silero VAD model on the first call that needs it, and the denoiser's dfn3/ files on the first
# ref_denoise=True call). None of them reaches the codec's load.
_HUB_OPTIONS = (
    "revision", "cache_dir", "force_download", "proxies", "token", "local_files_only", "subfolder",
)
# Options AutoProcessor and transformers' pipeline() add on their own; nothing here reads them (dtype and
# device_map are the model's). pipeline() also adds _from_pipeline and _commit_hash, which from_pretrained
# reads.
_AUTO_OPTIONS = ("trust_remote_code", "_from_auto", "dtype", "device_map")
# The codec comes from config.json alone (repository and revision), so neither may be given.
_REFUSED_OPTIONS = ("codec_revision", "codec_path")
_SEGMENTER_KEYS = (
    "frame_seconds", "loudness_percentile", "min_pause_seconds", "min_piece_seconds", "pause_db",
)
_LENGTH_RULES = ("vad", "container")
_MODEL_FIELDS = (
    "codec_repo", "codec_revision", "codec_num_quantizers", "codebook_size", "text_vocab_size",
    "bos_token_id", "eos_token_id", "audio_boundary_id", "text_mask_id",
)
# Silero VAD's v6.0 model in this repository, unchanged from Silero VAD (see silero_vad/README.md), and its
# sha256. The vad length rule runs it.
VAD_FILE = "silero_vad/silero_vad_16k_op15.onnx"
VAD_SHA256 = "794ed8a51d4f37faf0555383aa34dbaeeb83e3031a1df1e0351c457e1142bd3e"


@dataclass(frozen=True)
class TTSPlan:
    """What :meth:`HourGlassProcessor.prepare_tts` decided for one text, and what ``finish_tts`` needs.

    Attributes:
        ref_codes: The reference recording's codec tokens, on the CPU. Shape: (1, R, Q)
        ref_frames: R, the reference's frames.
        speech_ratio: Share of the reference that is speech, from which the length rule reads the speaking
            rate; ``None`` under the ``container`` length rule, which reads the whole reference.
        fallback: The voiced-fallback decision, or ``None`` when the fallback is off or does not apply.
        ref_text: The reference transcript as the model reads it.
        synthesis_text: The text to say as the model reads it.
        segments: The segments a long text is cut into, or ``None`` when it is said in one sequence.
        jobs: ``(text, frames)`` of each sequence to generate, in order: the whole text, or each segment.
    """

    ref_codes: torch.Tensor
    ref_frames: int
    speech_ratio: float | None
    fallback: VoicedFallback | None
    ref_text: str
    synthesis_text: str
    segments: list[str] | None
    jobs: list[tuple[str, int]]


@dataclass(frozen=True)
class AsrUnit:
    """One recording, ready for recognition.

    Attributes:
        frames: Codec frames of the whole recording at 24 kHz, ``ceil(samples / 1920)``.
        grid: The whole recording's codec tokens, or ``None`` for a recording that is cut into pieces and too
            long to share a batch: its whole decode would be dropped unread, so it is never encoded whole.
            Shape: (T, Q)
        pieces: Each piece's codec tokens, empty for a recording decoded whole. Shape: (T_i, Q)
        spans: Each piece's ``(start, end)`` in samples of the 16 kHz copy, empty for a recording decoded
            whole.
    """

    frames: int
    grid: torch.Tensor | None
    pieces: list[torch.Tensor] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)

    @property
    def codes(self) -> torch.Tensor | int:
        """What the model's recognition takes for the whole recording: its grid, or its frame count."""
        return self.frames if self.grid is None else self.grid


def _fp32_precision_owners() -> list[Any]:
    """The objects of torch's per-operator float32 precision settings, parents first; none before torch 2.9.

    A parent's value reaches the children that have no value of their own, so a parent is set before its
    children when the values are put back.
    """
    backends: Any = torch.backends
    owners = [
        backends, backends.cudnn, backends.mkldnn, backends.cuda.matmul,
        *(getattr(backends.cudnn, op, None) for op in ("conv", "rnn")),
        *(getattr(backends.mkldnn, op, None) for op in ("matmul", "conv", "rnn")),
    ]
    return [owner for owner in owners if owner is not None and hasattr(owner, "fp32_precision")]


def _legacy_tf32() -> tuple[bool, str]:
    """``torch.backends.cudnn.allow_tf32`` and the float32 matmul precision, as last set through them.

    From torch 2.9, torch refuses to read these while its per-operator settings disagree with them (after a
    caller set ``fp32_precision`` values). The operators they are checked against are then set to values
    under which torch reads them; the caller puts those operators' values back.
    """
    try:
        return bool(torch.backends.cudnn.allow_tf32), torch.get_float32_matmul_precision()
    except RuntimeError:
        pass
    backends: Any = torch.backends
    backends.cuda.matmul.fp32_precision = backends.mkldnn.matmul.fp32_precision = "ieee"
    precision = torch.get_float32_matmul_precision()
    backends.cudnn.conv.fp32_precision = backends.cudnn.rnn.fp32_precision = "tf32"
    try:
        cudnn = bool(torch.backends.cudnn.allow_tf32)
    except RuntimeError:  # refused with both cuDNN operators on TF32: the switch is off
        cudnn = False
    return cudnn, precision


@contextmanager
def _codec_precision(tf32: bool) -> Iterator[None]:
    """TF32 on, or exact float32, for the code run inside; then the caller's settings, also after an error.

    Inside, ``torch.backends.cudnn.allow_tf32`` and ``torch.backends.cuda.matmul.allow_tf32`` are ``tf32``
    and the float32 matmul precision is ``"high"`` (``tf32``) or ``"highest"``. Afterwards these and torch's
    per-operator ``fp32_precision`` values read as they did before.
    """
    owners = _fp32_precision_owners()
    saved = [owner.fp32_precision for owner in owners]
    cudnn, precision = _legacy_tf32()
    try:
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
        if owners:  # switched off, cuDNN's operators would follow a parent value the caller may have set
            backends: Any = torch.backends
            mode = "tf32" if tf32 else "ieee"
            backends.cudnn.conv.fp32_precision = backends.cudnn.rnn.fp32_precision = mode
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn
        torch.set_float32_matmul_precision(precision)  # also the matmul switch: on unless "highest"
        for owner, value in zip(owners, saved, strict=True):
            owner.fp32_precision = value


def _resample(wave: np.ndarray, rate: int, target: int) -> np.ndarray:
    """``wave`` at ``target`` Hz: librosa with soxr's high-quality filter, float32."""
    resampled = librosa.resample(wave, orig_sr=rate, target_sr=target, res_type="soxr_hq")
    return np.asarray(resampled, dtype=np.float32)


def _read_mono(path: str | os.PathLike[str]) -> tuple[np.ndarray, int]:
    """A recording as float32 samples at its own rate: the one channel, or the mean of several."""
    data, rate = soundfile.read(path, dtype="float32", always_2d=True)  # (N, C)
    mono = data[:, 0] if data.shape[1] == 1 else data.mean(axis=1)
    if not len(mono):
        raise ValueError(f"{path}: the recording is empty")
    if not np.isfinite(mono).all():
        raise ValueError(f"{path}: the recording holds samples that are not finite")
    return mono, int(rate)


@contextmanager
def _reference_copy(path: str, denoiser: Denoiser | None) -> Iterator[str]:
    """The file every read of the reference uses: ``path`` itself, or a denoised copy of it.

    With a denoiser, the recording is read at its own rate (:func:`_read_mono`), cleaned
    (``hourglass_denoise.denoise_reference``) and written to a temporary 24 kHz wav file at soundfile's
    default subtype for ``.wav`` (16-bit PCM). The file is deleted when the block exits, also when it raises.
    """
    if denoiser is None:
        yield path
        return
    mono, rate = _read_mono(path)
    wave = denoise_reference(mono, rate, denoiser)  # (N,) at 24 kHz
    fd, copy_path = tempfile.mkstemp(prefix="hourglass-ref-", suffix=".wav")
    os.close(fd)
    try:
        soundfile.write(copy_path, wave, CODEC_RATE)
        yield copy_path
    finally:
        os.unlink(copy_path)


def _audio_paths(audio: Any) -> list[str | os.PathLike[str]]:
    """The recordings ``audio`` names, as a list of paths: one path, or a sequence of them.

    Raises:
        TypeError: ``audio`` is neither a path (``str`` or ``os.PathLike``) nor a sequence of paths; an array,
            ``bytes``, or a sequence holding anything other than a path.
    """
    if isinstance(audio, (str, os.PathLike)):
        return [audio]
    if isinstance(audio, Sequence) and not isinstance(audio, (bytes, bytearray, memoryview)):
        paths = list(audio)
        wrong = [p for p in paths if not isinstance(p, (str, os.PathLike))]
        if not wrong:
            return paths
        got = f"{type(audio).__name__} holding {type(wrong[0]).__name__}"
    else:
        got = type(audio).__name__
    raise TypeError(
        "audio must be given as file paths: a str or os.PathLike, or a sequence of them; arrays and bytes "
        f"are not accepted (got {got})"
    )


class _Codec:
    """The codec model, run on whole 80 ms frames, and its moves on and off the device.

    The codec's input tensors always go where its weights are (``self.device``). In low-memory mode the codec
    waits on the CPU and is brought to its device only for a batch of calls (:meth:`ready`). Each encode and
    decode runs with TF32 on (``tf32``) or in exact float32, and leaves the process's settings as it found
    them.

    One instance serves every thread that encodes or decodes. Each encode and each decode holds :attr:`lock`,
    a re-entrant lock of this instance, from its first device call to the host copy that ends it, the TF32
    scope included, so the encodes and decodes of one instance run one at a time. The TF32 settings they set
    and put back are process-wide. The calls that hold it run on the calling thread's current CUDA stream.

    With ``fast_path``, the first encode or decode, holding :attr:`lock`, installs the codec fast path
    (``hourglass_codec_launches.install``) on the model, once: later calls find it installed, or find that
    nothing could be installed (:attr:`fast` stays ``None``). A move drops every value the fast path keeps,
    and the next call computes them again where the codec is. :meth:`kernel_ops` attaches the codec operators
    of the kernel build to the fast path for a block.
    """

    def __init__(
        self, model: Any, *, levels: int, device: torch.device, low_memory: bool, tf32: bool, fast_path: bool
    ) -> None:
        self.model = model
        self.levels = levels
        self.home = device
        self.low_memory = low_memory
        self.tf32 = tf32
        self.fast_path = fast_path
        self.fast: FastPath | None = None  # set by the first encode or decode
        self._install_tried = False
        self._ops: Any | None = None  # the codec operators of the open kernel_ops blocks
        self._ops_blocks = 0  # kernel_ops blocks open with operators
        self.device = torch.device("cpu")
        self.lock = threading.RLock()
        self._wakes = 0  # ready() blocks open in low-memory mode; the outermost one moves the codec
        self._move(torch.device("cpu") if low_memory else device)

    def _move(self, device: torch.device) -> None:
        left = self.device
        if self.fast is not None:
            self.fast.clear_caches()
        self.model.to(device)
        self.device = device
        if device.type == "cpu" and left.type != "cpu":
            torch.cuda.empty_cache()  # give the freed memory back; does nothing where CUDA never started

    def _install(self) -> None:
        """Install the fast path at the first encode or decode, if it is on, with the codec operators of an
        open :meth:`kernel_ops` block; the caller holds :attr:`lock`."""
        if self.fast_path and not self._install_tried:
            self.fast = install(self.model)
            self._install_tried = True
            if self.fast is not None:
                self.fast.ops = self._ops

    def place(self, device: torch.device) -> None:
        """Make ``device`` the codec's device, holding :attr:`lock`: the weights move there now, or in
        low-memory mode they stay on the CPU and the next :meth:`ready` block brings them there."""
        with self.lock:
            self.home = device
            if not self.low_memory:
                self._move(device)

    @contextmanager
    def kernel_ops(self, ops: Any | None) -> Iterator[None]:
        """The codec operators of the kernel build attached to the fast path (``FastPath.ops``) for the block.

        Blocks are counted, so blocks of several threads may overlap and nest: the operators of the block that
        opens first are attached until the last open block closes, also when it raises. :attr:`lock` is held
        only while the count changes. A fast path installed while a block is open gets them at its install.
        With ``ops`` ``None``, or without a fast path, nothing is attached.

        Args:
            ops: The kernel module (``hourglass_kernels_loader.load_codec_kernel_ops``), or ``None``.
        """
        if ops is None:
            yield
            return
        with self.lock:
            if self._ops_blocks == 0:
                self._ops = ops
                if self.fast is not None:
                    self.fast.ops = ops
            self._ops_blocks += 1
        try:
            yield
        finally:
            with self.lock:
                self._ops_blocks -= 1
                if self._ops_blocks == 0:
                    self._ops = None
                    if self.fast is not None:
                        self.fast.ops = None

    @contextmanager
    def ready(self) -> Iterator[None]:
        """The codec on its device for the calls made inside; in low-memory mode, back on the CPU after.

        Blocks nest: only the outermost one moves the codec, so a caller can keep it on its device through
        several steps that each ask for it. In low-memory mode the block holds :attr:`lock`, so no other
        thread moves or uses the codec meanwhile.
        """
        if not self.low_memory:
            yield
            return
        with self.lock:
            outermost = self._wakes == 0
            if outermost:
                self._move(self.home)
            self._wakes += 1
            try:
                yield
            finally:
                self._wakes -= 1
                if outermost:
                    self._move(torch.device("cpu"))

    @torch.no_grad()
    def encode(self, wave: np.ndarray) -> np.ndarray:
        """Codec tokens of one 24 kHz mono waveform.

        The waveform is padded with zeros to a whole number of frames, so the codec reports exactly
        ``ceil(samples / 1920)`` frames, and that count is checked.

        Args:
            wave: Samples. Shape: (N,)
        Returns:
            int16 tokens. Shape: (ceil(N / 1920), Q)
        """
        frames = math.ceil(len(wave) / SAMPLES_PER_FRAME)
        padded = frames * SAMPLES_PER_FRAME
        batch = np.zeros((1, 1, padded), dtype=np.float32)  # (1, 1, N')
        batch[0, 0, : len(wave)] = wave
        with self.lock:
            self._install()
            lengths = torch.tensor([padded], dtype=torch.long, device=self.device)  # (1,)
            mask = torch.arange(padded, device=self.device)[None, :] < lengths[:, None]  # (1, N')
            with _codec_precision(self.tf32):
                out = self.model.encode(
                    torch.from_numpy(batch).to(self.device), padding_mask=mask, num_quantizers=self.levels,
                    return_dict=True,
                )
            reported = out.audio_codes_lengths.tolist()
            if reported != [frames]:
                raise RuntimeError(f"the codec reported {reported} frames for a clip of {frames}")
            # The codec returns (Q, B, F); the model reads (F, Q).
            grid = out.audio_codes.permute(1, 2, 0).to(torch.int16).cpu().numpy()  # (1, F, Q)
        return np.ascontiguousarray(grid[0, :frames])

    @torch.no_grad()
    def decode(self, grid: torch.Tensor) -> np.ndarray:
        """A 24 kHz mono waveform from one grid of codec tokens.

        Args:
            grid: Tokens. Shape: (1, T, Q) or (T, Q)
        Returns:
            float32 samples. Shape: (T * 1920,)
        """
        codes = grid if grid.dim() == 3 else grid[None]  # (1, T, Q)
        with self.lock:
            self._install()
            device = self.device
            audio_codes = codes.permute(2, 0, 1).contiguous().to(device)  # (Q, 1, T)
            frames = torch.full((codes.shape[0],), codes.shape[1], dtype=torch.long, device=device)  # (1,)
            mask = torch.arange(codes.shape[1], device=device)[None, :] < frames[:, None]  # (1, T)
            with _codec_precision(self.tf32):
                audio = self.model.decode(
                    audio_codes, padding_mask=mask, num_quantizers=self.levels, return_dict=True
                ).audio  # (1, 1, T * 1920)
            return audio[0, 0].float().cpu().numpy()  # type: ignore[no-any-return]


class HourGlassProcessor(ProcessorMixin):
    """Text tokenizer, audio codec, and the steps around the HourGlass model.

    Load it with ``AutoProcessor.from_pretrained(repo, trust_remote_code=True)`` and pass it to
    ``HourGlassModel.generate_speech`` or ``HourGlassModel.transcribe``.

    :meth:`move_codec` moves the codec to another device after the processor is built. transformers'
    ``pipeline()`` (``pipelines_hourglass``) loads the processor with its codec on the CPU, and the pipeline
    then calls :meth:`move_codec` to move the codec to the pipeline's device.

    Args:
        tokenizer: The text tokenizer.
        codec: The codec model (MOSS Audio Tokenizer, or an object with its ``encode``/``decode``).
        config: The model's ``config.json`` (its codec, codebook, vocabulary and special-id fields are read).
        tts_defaults: Speech-synthesis settings, exactly :attr:`TTS_PREPARE_KEYS` and :attr:`TTS_FINISH_KEYS`.
        asr_defaults: Recognition settings, exactly :attr:`ASR_KEYS`.
        device: Where the codec runs; the GPU when there is one, else the CPU. :meth:`move_codec` changes it.
        low_memory: Keep the codec on the CPU between calls and move it to the device only while it encodes
            or decodes, then back (emptying the CUDA cache). The model's weights stay on the device, so both
            sets are there during an encode or decode; only the codec's weights are off the device while the
            model generates.
        codec_tf32: Let the codec's float32 matrix products and convolutions use TF32 on the GPU. TF32 makes
            the codec's encode and decode faster; ``False`` runs them in exact float32, the setting the
            reported results were measured with. TF32 rounds the products the codec's quantizer compares when
            it picks a codeword, so with ``True`` the same audio can get some tokens other than in exact
            float32, and through them the generated tokens can change. Each encode and decode sets
            ``torch.backends.cudnn.allow_tf32``,
            ``torch.backends.cuda.matmul.allow_tf32`` (both ``codec_tf32``) and the float32 matmul precision
            (``"high"`` or ``"highest"``) for its own duration, and afterwards puts back the values it found,
            also when it raises. The model's own computation follows the process's settings: it runs in
            bfloat16 as loaded in the quick start, and if it is loaded in float32, whether TF32 is used is the
            caller's choice.
        codec_fast_path: Run the codec with fewer kernel launches (``hourglass_codec_launches``). Values the
            codec's own code computes again at every Transformer layer, or at every call of its quantizer,
            are computed once per call, or once per device: the rotary tables and the attention mask of each
            Transformer stack (on torch 2.11 on the CPU or a CUDA GPU, the float mask the attention function
            makes from the codec's boolean mask), and the quantizer's weight-normalised weights and
            normalised codebooks. Every other operation is the codec's own, in the same order
            (``hourglass-kernels/BUILD.md`` records the comparisons with the codec's own code). On by
            default. It is installed at the first encode or decode, and only on the MOSS Audio Tokenizer
            code it was written for (checked by the sha256 of the codec's modeling file and by its
            configuration); any other codec runs its own code, and a
            MOSS Audio Tokenizer that fails the check logs one warning. ``False`` runs the codec's own code.
            The fast path is set up on the codec object itself, so a codec object that another processor has
            already set up keeps it, also in a processor built with ``False``.

    Raises:
        TypeError: ``codec_tf32`` or ``codec_fast_path`` is not a ``bool``.
    """

    attributes = ["tokenizer"]
    # ProcessorMixin's declaration of the tokenizer's auto class. It is not what loads the tokenizer:
    # from_pretrained calls PreTrainedTokenizerFast, the class AutoTokenizer resolves these files to.
    tokenizer_class = "AutoTokenizer"

    # Settings of prepare_tts, of finish_tts, and of prepare_asr; their defaults are processor_config.json's.
    TTS_PREPARE_KEYS = (
        "length_rule", "min_chars_per_sec", "max_seq_seconds", "separate_repeats", "spelled_letter_weight",
        "spelled_letter_min_run", "voiced_fraction_fallback",
    )
    TTS_FINISH_KEYS = ("long_tail_trim", "tail_pad_ms")
    ASR_KEYS = ("max_input_seconds", "segmenter")

    def __init__(
        self,
        tokenizer: Any,
        *,
        codec: Any,
        config: Mapping[str, Any],
        tts_defaults: Mapping[str, Any],
        asr_defaults: Mapping[str, Any],
        device: str | torch.device | None = None,
        low_memory: bool = False,
        codec_tf32: bool = True,
        codec_fast_path: bool = True,
    ) -> None:
        _check_codec_tf32(codec_tf32)
        _check_codec_fast_path(codec_fast_path)
        super().__init__(tokenizer)
        missing = [k for k in _MODEL_FIELDS if k not in config]
        if missing:
            raise ValueError(f"the model configuration lacks {missing}")
        for name, given, keys in (
            ("tts_defaults", tts_defaults, self.TTS_PREPARE_KEYS + self.TTS_FINISH_KEYS),
            ("asr_defaults", asr_defaults, self.ASR_KEYS),
        ):
            if set(given) != set(keys):
                raise ValueError(
                    f"{name} must hold exactly {list(keys)}; missing {sorted(set(keys) - set(given))}, "
                    f"unknown {sorted(set(given) - set(keys))}"
                )
        self._tts = copy.deepcopy(dict(tts_defaults))
        self._asr = copy.deepcopy(dict(asr_defaults))
        self._levels = int(config["codec_num_quantizers"])
        self._vocab_size = int(config["text_vocab_size"])
        self._special_ids = tuple(
            int(config[k]) for k in ("bos_token_id", "eos_token_id", "audio_boundary_id", "text_mask_id")
        )
        self._banned: list[int] | None = None
        _check_codec(codec, levels=self._levels, codebook_size=int(config["codebook_size"]))
        codec = codec.float().eval()
        codec.requires_grad_(False)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._codec = _Codec(
            codec, levels=self._levels, device=torch.device(device), low_memory=low_memory, tf32=codec_tf32,
            fast_path=codec_fast_path,
        )
        # The repository and Hub options from_pretrained read, for the Silero VAD model (silero_vad/) and the
        # dfn3/ files ref_denoise=True needs; a processor built directly has none. The VAD is loaded on the
        # first call that needs it, the denoiser on the first ref_denoise=True call, each once (under the
        # lock, so threads asking at the same time share one build).
        self._source: tuple[str, dict[str, Any]] | None = None
        # True for a processor pipeline() loaded (set by from_pretrained) until the first move_codec: the
        # pipelines move the codec of such a processor to their device and use any other one as it is.
        self._loaded_by_pipeline = False
        self._silero: SileroVAD | None = None
        self._vad_bytes: bytes | None = None  # the checked model file the session was built from
        self._denoiser: Denoiser | None = None
        self._build_lock = threading.Lock()
        # Worker processes for the reference reads of generate_speech, started on the first call that reads
        # in them (``_SpeechSteps.worker_reads``) and kept; stopped with the processor or at the interpreter's
        # exit. Once one cannot start, the processor reads in threads from then on and starts none again.
        self._read_workers: ReadWorkers | None = None
        self._workers_failed = False
        self._denoise_warned = False  # ref_denoise=True reads in threads: said once per processor

    @classmethod
    def from_pretrained(  # type: ignore[override]
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *,
        device: str | torch.device | None = None,
        low_memory: bool = False,
        codec: Any = None,
        codec_tf32: bool = True,
        codec_fast_path: bool = True,
        **kwargs: Any,
    ) -> HourGlassProcessor:
        """Load the tokenizer and the defaults from a model repository, and the codec from the Hub.

        The Hub options choose which revision of this repository is read and how; they apply to this
        repository's own files only. The repository and these options are kept, so that the Silero VAD model
        in ``silero_vad/`` is read the same way on the first call that needs it (``prepare_tts`` with the
        ``vad`` length rule), and the DeepFilterNet3 files in
        ``dfn3/`` on the first ``prepare_tts(..., ref_denoise=True)`` call (neither before). Unless
        ``codec`` is given, the codec is ``config.json``'s ``codec_repo`` at its ``codec_revision``; the Hub
        options below are not passed to that download (where the codec is cached and whether the network is
        used follow the Hugging Face environment variables, such as ``HF_HOME`` and ``HF_HUB_OFFLINE``).

        Args:
            pretrained_model_name_or_path: A Hub repository id or a local folder of the model.
            device: Where the codec runs; the GPU when there is one, else the CPU. When transformers'
                ``pipeline()`` loads the processor, the default is the CPU, and the pipeline then moves the
                codec to its own device (:meth:`move_codec`).
            low_memory: Keep the codec on the CPU between calls.
            codec: A codec model to use instead of loading one (for tests, or one already loaded). Given
                through ``AutoProcessor`` it is deep-copied once by transformers, which copies every keyword;
                call this method directly to hand over a loaded codec without a copy.
            codec_tf32: Let the codec use TF32 (see the class); ``False`` gives exact float32, the setting of
                the reported results.
            codec_fast_path: Run the codec with fewer kernel launches (see the class); ``False`` runs the
                codec's own code, but a codec object that another processor has already set up keeps the fast
                path. Neither this option nor ``codec_tf32`` is a Hub option: no download receives them.
            **kwargs: Hub options for this repository's files: ``revision``, ``cache_dir``,
                ``force_download``, ``proxies``, ``token``, ``local_files_only``, ``subfolder``. The options
                transformers' ``pipeline()`` adds are accepted too: ``_from_pipeline`` marks the processor as
                loaded by ``pipeline()`` (see ``device``); a ``_commit_hash``, the commit ``pipeline()``
                loaded the model at (there is none for a local folder), replaces ``revision``, so these files
                (``silero_vad/`` and ``dfn3/`` among them) come from that same commit even if a branch moves;
                ``dtype`` and ``device_map`` are the model's and are ignored.
        Returns:
            The processor.
        Raises:
            ValueError: ``codec_revision`` or ``codec_path`` was given.
            TypeError: ``codec_tf32`` or ``codec_fast_path`` is not a ``bool``, or another unknown option was
                given (raised before any file is read).
        """
        _check_codec_tf32(codec_tf32)
        _check_codec_fast_path(codec_fast_path)
        refused = [k for k in _REFUSED_OPTIONS if k in kwargs]
        if refused:
            raise ValueError(
                f"{refused} cannot be given: the codec is always loaded from the repository and at the "
                "revision config.json names"
            )
        for key in _AUTO_OPTIONS:
            kwargs.pop(key, None)
        # Loaded by pipeline(): the codec waits on the CPU, using no GPU memory, until the pipeline places it.
        loaded_by_pipeline = kwargs.pop("_from_pipeline", None) is not None
        if loaded_by_pipeline and device is None:
            device = "cpu"
        # The commit pipeline() read the model at (a given revision resolved): this repository's files are
        # read at that commit too, now and later (silero_vad/, dfn3/), even if a branch moves in between.
        commit = kwargs.pop("_commit_hash", None)
        if commit is not None:
            kwargs["revision"] = commit
        unknown = sorted(set(kwargs) - set(_HUB_OPTIONS))
        if unknown:
            raise TypeError(f"HourGlassProcessor.from_pretrained() got unknown options {unknown}")
        repo = str(pretrained_model_name_or_path)
        config = _read_json(repo, "config.json", kwargs)
        defaults = _read_json(repo, "processor_config.json", kwargs)
        # The fast tokenizer class AutoTokenizer resolves these files to, called directly: AutoTokenizer would
        # first read config.json and ask to run the model's remote code.
        tokenizer = PreTrainedTokenizerFast.from_pretrained(repo, **kwargs)
        if codec is None:
            # No caller option is passed on: the pinned repository and revision decide the code and weights.
            codec = AutoModel.from_pretrained(
                config["codec_repo"], revision=config["codec_revision"], trust_remote_code=True
            )
        processor = cls(
            tokenizer, codec=codec, config=config, tts_defaults=defaults["tts_defaults"],
            asr_defaults=defaults["asr_defaults"], device=device, low_memory=low_memory,
            codec_tf32=codec_tf32, codec_fast_path=codec_fast_path,
        )
        processor._source = (repo, dict(kwargs))
        processor._loaded_by_pipeline = loaded_by_pipeline
        return processor

    def move_codec(self, device: str | torch.device) -> None:
        """Run the codec on ``device`` from now on.

        Without ``low_memory`` the codec's weights move to ``device`` now; with it they stay on the CPU
        between calls and go to ``device`` for each encode or decode. A move waits for a running encode or
        decode to finish. The pipelines of ``pipelines_hourglass`` call this once, with their own device, for
        a processor that ``pipeline()`` loaded, and leave any other processor as it is.

        Args:
            device: The device, in any form ``torch.device`` accepts, such as ``"cpu"`` or ``"cuda:1"``.
        """
        self._codec.place(torch.device(device))
        self._loaded_by_pipeline = False

    def to_dict(self) -> dict[str, Any]:
        """The processor's settings as ``processor_config.json`` holds them; the codec is not among them."""
        return {
            "asr_defaults": copy.deepcopy(self._asr),
            "auto_map": {"AutoProcessor": "processing_hourglass.HourGlassProcessor"},
            "processor_class": type(self).__name__,
            "tts_defaults": copy.deepcopy(self._tts),
        }

    # -- text ------------------------------------------------------------------------------------------------

    def encode_text(self, text: str) -> list[int]:
        """Token ids of ``text``, without special tokens (the model adds its own around a transcript)."""
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode_text(self, ids: Sequence[int]) -> str:
        """The text of token ids, special tokens left out."""
        return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))

    def banned_ids(self) -> list[int]:
        """Text ids recognition never writes: those whose text holds a bracket. Worked out once, then kept."""
        if self._banned is None:
            self._banned = bracket_ids(self.decode_text, self._vocab_size, self._special_ids)
        return self._banned

    # -- speech synthesis ------------------------------------------------------------------------------------

    def prepare_tts(
        self,
        ref_audio: str | os.PathLike[str],
        ref_text: str,
        text: str,
        *,
        ref_denoise: bool = False,
        **overrides: Any,
    ) -> TTSPlan:
        """Encode the reference and plan the sequences that will say ``text`` in its voice.

        The number of frames a sequence gets comes from the reference's speaking rate: its transcript's
        character weight per frame of speech (``length_rule`` ``vad``: the share silero VAD calls speech,
        raised for a whispered reference by the voiced fallback; ``container``: every frame), applied to the
        text, capped at ``min_chars_per_sec``. A text whose reference plus estimate would pass
        ``max_seq_seconds`` is cut into segments, each said on the same reference. The ``vad`` rule reads
        ``silero_vad/`` of the repository the processor was loaded from (on the first call, then kept).

        With ``ref_denoise=True`` the reference is first cleaned with DeepFilterNet3 (``hourglass_denoise``)
        and written to a temporary 24 kHz wav file, which the codec's encode, the silero speech share and the
        voiced fallback all read instead of the original; the file is deleted before this method returns,
        also when it raises. The reference transcript is used as given.

        Args:
            ref_audio: Path of the reference recording (any file soundfile reads); arrays are not accepted.
            ref_text: What is said in it.
            text: The text to say.
            ref_denoise: Clean the reference with DeepFilterNet3 first. Off by default. It reads ``dfn3/``
                of the repository the processor was loaded from (on the first call, then kept).
            **overrides: Any of :attr:`TTS_PREPARE_KEYS`, replacing ``processor_config.json``'s value.
        Returns:
            The plan.
        Raises:
            TypeError: ``ref_denoise`` is not a ``bool``, or an override is not one of these settings (raised
                before any audio is read).
            ValueError: A setting's value is not allowed, or the recording is empty.
            RuntimeError: A model file the call needs cannot be used: the Silero VAD model under the ``vad``
                length rule, or the DeepFilterNet3 files with ``ref_denoise=True``. The processor was not
                loaded with ``from_pretrained``, or the file is missing, cannot be fetched, or is not the
                expected file (raised before any audio is read; neither another length rule nor the
                un-denoised reference is used instead).
        """
        _check_ref_denoise(ref_denoise)
        s = self._prepare_settings(overrides, "prepare_tts")
        path = os.fspath(ref_audio)
        steps = self._steps(prepare=s, ref_denoise=ref_denoise)
        return steps.encode(steps.read(path, ref_text, text))

    def _prepare_settings(self, overrides: Mapping[str, Any], where: str) -> dict[str, Any]:
        """The settings of a call's reference reads and plans: ``overrides`` over the defaults, checked.

        Raises:
            TypeError: An override is not one of :attr:`TTS_PREPARE_KEYS`.
            ValueError: ``length_rule`` is unknown, or the voiced fallback is asked for under ``container``.
        """
        s = _settings(self._tts, self.TTS_PREPARE_KEYS, overrides, where)
        if s["length_rule"] not in _LENGTH_RULES:
            raise ValueError(f"length_rule must be one of {list(_LENGTH_RULES)}, got {s['length_rule']!r}")
        if s["length_rule"] == "container" and overrides.get("voiced_fraction_fallback", 0):
            raise ValueError(
                "voiced_fraction_fallback acts on the vad length rule only; it is off under container"
            )
        return s

    def _steps(
        self,
        *,
        prepare: dict[str, Any] | None = None,
        finish: dict[str, Any] | None = None,
        ref_denoise: bool = False,
    ) -> _SpeechSteps:
        """The steps for checked settings, with the model files they need loaded (the denoiser, then the VAD).

        Args:
            prepare: From :meth:`_prepare_settings`, or ``None`` when no reference is read.
            finish: From ``finish_tts``'s settings, or ``None`` when nothing is finished.
            ref_denoise: Clean each reference with DeepFilterNet3 first.
        Raises:
            RuntimeError: A model file the settings need cannot be used (see :meth:`prepare_tts`).
        """
        denoiser = self._reference_denoiser() if ref_denoise else None
        vad_read = prepare is not None and prepare["length_rule"] == "vad"
        return _SpeechSteps(
            self, prepare=prepare, finish=finish, denoiser=denoiser,
            vad_read=self._silero_vad() if vad_read else None,
        )

    def _speech_steps(self, *, ref_denoise: bool = False, **overrides: Any) -> _SpeechSteps:
        """The steps of ``prepare_tts`` and ``finish_tts`` for a ``generate_speech`` call over many requests.

        Every setting is checked and every model file the settings need is loaded here, before any audio is
        read, so the steps can then run in other threads.

        Args:
            ref_denoise: Clean each reference with DeepFilterNet3 first.
            **overrides: Any of :attr:`TTS_PREPARE_KEYS` and :attr:`TTS_FINISH_KEYS`.
        Returns:
            The steps.
        Raises:
            TypeError: ``ref_denoise`` is not a ``bool``, or an override is none of these settings.
            ValueError: A setting's value is not allowed.
            RuntimeError: A model file the settings need cannot be used (see :meth:`prepare_tts`).
        """
        _check_ref_denoise(ref_denoise)
        keys = self.TTS_PREPARE_KEYS + self.TTS_FINISH_KEYS
        unknown = sorted(set(overrides) - set(keys))
        if unknown:
            raise TypeError(
                f"generate_speech() got unknown settings {unknown}; the processor's settings are {list(keys)}"
            )
        prepare = self._prepare_settings(
            {k: v for k, v in overrides.items() if k in self.TTS_PREPARE_KEYS}, "generate_speech"
        )
        finish = _settings(
            self._tts, self.TTS_FINISH_KEYS,
            {k: v for k, v in overrides.items() if k in self.TTS_FINISH_KEYS}, "generate_speech",
        )
        return self._steps(prepare=prepare, finish=finish, ref_denoise=ref_denoise)

    def _silero_vad(self) -> SileroVAD:
        """Silero VAD for the ``vad`` length rule, read and checked on first use.

        Its model file is read like the repository's other files and checked against :data:`VAD_SHA256`
        (:func:`_vad_model`); the inference session is built once per processor, from the checked bytes, which
        are kept for reads in worker processes.
        """
        if self._source is None:
            raise RuntimeError(
                f"the vad length rule reads the Silero VAD model ({VAD_FILE}) of the "
                "model repository, which only a processor loaded with HourGlassProcessor.from_pretrained or "
                "AutoProcessor.from_pretrained knows; this one was built directly (length_rule='container' "
                "runs without it)"
            )
        with self._build_lock:
            if self._silero is None:
                repo, hub = self._source
                self._vad_bytes = _vad_model(repo, hub)
                self._silero = SileroVAD(self._vad_bytes)
            return self._silero

    def _reference_workers(self) -> ReadWorkers:
        """The worker processes of the reference reads (``hourglass_reader``), made on first use and kept."""
        with self._build_lock:
            if self._read_workers is None:
                self._read_workers = ReadWorkers()
            return self._read_workers

    def _workers_did_not_start(self, error: WorkerStartError) -> None:
        """Read every reference in the calling threads from now on; the first time, say why in one warning."""
        with self._build_lock:
            first = not self._workers_failed
            self._workers_failed = True
        if first:
            logger.warning(
                "generate_speech: a worker process for the reference reads could not be started, so this "
                "processor reads references in threads of this process from now on: %s", error,
            )

    def _denoise_reads_in_threads(self) -> None:
        """Say once per processor that ``ref_denoise=True`` reads the references in threads, not workers."""
        with self._build_lock:
            first = not self._denoise_warned
            self._denoise_warned = True
        if first:
            logger.warning(
                "generate_speech: with ref_denoise=True the references are read in threads of this process, "
                "not in worker processes: the denoiser runs in this process."
            )

    def _reference_denoiser(self) -> Denoiser:
        """DeepFilterNet3 for ``ref_denoise=True``: its files are read and checked once, on the first call."""
        if self._source is None:
            raise RuntimeError(
                "ref_denoise=True reads the DeepFilterNet3 files (dfn3/) of the model repository, which only "
                "a processor loaded with HourGlassProcessor.from_pretrained or AutoProcessor.from_pretrained "
                "knows; this one was built directly"
            )
        with self._build_lock:
            if self._denoiser is None:
                repo, hub = self._source
                self._denoiser = onnx_denoiser(load_weights(repo, hub))
            return self._denoiser

    def finish_tts(self, plan: TTSPlan, grids: Sequence[torch.Tensor], **overrides: Any) -> np.ndarray:
        """The waveform of a plan's generated grids.

        Each grid is decoded. The segments of a split text are joined (each one's edge silence cut, then
        100 ms crossfades); a text said in one sequence keeps its decode as it is. With ``long_tail_trim`` an
        output over 30 seconds loses its silent tail, and ``tail_pad_ms`` of digital silence is appended last.
        With both off the output is the codec's decode of the grid.

        Args:
            plan: From :meth:`prepare_tts`.
            grids: The generated tokens of each of the plan's jobs, in order. Shape: (1, T_j, Q) or (T_j, Q)
            **overrides: Any of :attr:`TTS_FINISH_KEYS`.
        Returns:
            float32 samples at 24 kHz. Shape: (N,)
        Raises:
            TypeError: An override is not one of these settings.
            ValueError: The number of grids is not the number of jobs.
        """
        s = _settings(self._tts, self.TTS_FINISH_KEYS, overrides, "finish_tts")
        if len(grids) != len(plan.jobs):
            raise ValueError(f"the plan has {len(plan.jobs)} jobs but {len(grids)} grids were given")
        steps = self._steps(finish=s)
        with self._codec.ready():  # one wake for the decodes
            waves = [steps.decode(grid) for grid in grids]
        return steps.finish(plan, grids, waves)

    # -- speech recognition ----------------------------------------------------------------------------------

    def prepare_asr(
        self,
        audio: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        *,
        frame_budget: int | None = None,
        **overrides: Any,
    ) -> list[AsrUnit]:
        """Encode recordings for recognition, cutting the long ones at their pauses.

        Each recording is read at its own rate and made mono (the mean of its channels). The whole recording
        is resampled to 24 kHz and encoded. One longer than ``max_input_seconds`` (more than that many seconds
        of 80 ms frames) is also cut inside its pauses on a 16 kHz copy (the 16 kHz source itself when it is
        one), and each piece is resampled to 24 kHz and encoded on its own. Every resampling is librosa with
        soxr's high-quality filter.

        A recording with pieces whose whole decode would run in a batch of its own (``2 * frames >
        frame_budget``, the model's batching rule) is not encoded whole: recognition drops that decode, and no
        other recording's batch depends on it.

        Args:
            audio: Path of a recording, or a sequence of paths (files soundfile reads); arrays and bytes are
                not accepted.
            frame_budget: The model's ``frame_budget``. ``None`` encodes every recording whole, so long audio
                needs the budget; ``HourGlassModel.transcribe`` always passes the model's.
            **overrides: Any of :attr:`ASR_KEYS` (``max_input_seconds`` 0 decodes every recording whole).
        Returns:
            One unit per recording, in order.
        Raises:
            TypeError: ``audio`` is not a path or a sequence of paths, or an override is not one of these
                settings (raised before any audio is read).
            ValueError: A setting's value is not allowed, or a recording is empty.
        """
        paths = _audio_paths(audio)
        s = _settings(self._asr, self.ASR_KEYS, overrides, "prepare_asr")
        limit, segmenter = float(s["max_input_seconds"]), s["segmenter"]
        if not isinstance(segmenter, Mapping) or set(segmenter) != set(_SEGMENTER_KEYS):
            raise ValueError(
                f"segmenter must be a dict of exactly {list(_SEGMENTER_KEYS)}, got {segmenter!r}"
            )
        if limit != 0 and limit < 2 * segmenter["min_piece_seconds"]:
            raise ValueError(
                f"max_input_seconds must be 0 (off) or at least {2 * segmenter['min_piece_seconds']} (two "
                f"shortest pieces), got {limit}"
            )
        sources = [_read_mono(p) for p in paths]
        units = []
        with self._codec.ready():
            for mono, rate in sources:
                units.append(self._asr_unit(mono, rate, limit, segmenter, frame_budget))
        return units

    def _asr_unit(
        self,
        mono: np.ndarray,
        rate: int,
        limit: float,
        segmenter: Mapping[str, float],
        frame_budget: int | None,
    ) -> AsrUnit:
        """One recording's unit (see :meth:`prepare_asr`); the codec is ready."""
        whole = mono if rate == CODEC_RATE else _resample(mono, rate, CODEC_RATE)  # (N24,)
        frames = math.ceil(len(whole) / SAMPLES_PER_FRAME)
        if not (limit and frames > limit * FRAMES_PER_SECOND):
            grid = torch.from_numpy(self._codec.encode(whole)).long()
            return AsrUnit(frames=frames, grid=grid)
        cut = mono if rate == ASR_CUT_RATE else _resample(mono, rate, ASR_CUT_RATE)  # (N16,)
        spans = pause_cuts(cut, ASR_CUT_RATE, limit, **segmenter)
        pieces = [
            torch.from_numpy(self._codec.encode(_resample(cut[start:end], ASR_CUT_RATE, CODEC_RATE))).long()
            for start, end in spans
        ]
        grid = None
        if frame_budget is None or not decodes_alone(frames, frame_budget):
            grid = torch.from_numpy(self._codec.encode(whole)).long()
        return AsrUnit(frames=frames, grid=grid, pieces=pieces, spans=spans)

    def finish_asr(self, units: Sequence[AsrUnit], texts: Sequence[str]) -> list[str]:
        """The transcripts, one per unit, without leading or trailing whitespace.

        Strips the leading and trailing whitespace of each transcript the recognition decoder returned.

        Args:
            units: From :meth:`prepare_asr`.
            texts: The model's transcripts, in the same order.
        Returns:
            The stripped transcripts.
        Raises:
            ValueError: The counts differ.
        """
        if len(texts) != len(units):
            raise ValueError(f"{len(units)} recordings but {len(texts)} transcripts")
        return [text.strip() for text in texts]


class _SpeechSteps:
    """The work of ``prepare_tts`` and ``finish_tts`` for one call's settings, in the steps that can overlap.

    Built by the processor once the settings are checked and the model files they need are loaded:

    - :meth:`read` (CPU only): the reference read (or its denoised copy), the speech share and the voiced
      fallback, the text rules and the plan of the sequences;
    - :meth:`encode`: the codec encode of the reference, which completes the :class:`TTSPlan`;
    - :meth:`decode`: the codec decode of one generated grid;
    - :meth:`finish` (CPU only): the join of a split text's segments, the long-tail trim and the tail pad.

    ``prepare_tts`` is ``encode(read(...))`` and ``finish_tts`` is ``finish`` over the ``decode`` of each
    grid. ``read`` may run in several threads at once; :meth:`worker_reads` gives the same read run in worker
    processes instead. The codec calls take the codec's lock and run on the calling thread's current CUDA
    stream. :meth:`estimate` gives the length requests are sorted by.

    Args:
        processor: The processor (its codec, defaults and text encoder).
        prepare: Checked settings of :meth:`read`, or ``None``.
        finish: Checked settings of :meth:`finish`, or ``None``.
        denoiser: DeepFilterNet3 for ``ref_denoise=True``, or ``None``.
        vad_read: Silero VAD for the ``vad`` length rule, or ``None``.
    """

    def __init__(
        self,
        processor: HourGlassProcessor,
        *,
        prepare: dict[str, Any] | None,
        finish: dict[str, Any] | None,
        denoiser: Denoiser | None,
        vad_read: SileroVAD | None,
    ) -> None:
        self._processor = processor
        self._codec = processor._codec
        self._prepare = prepare
        self._finish = finish
        self._denoiser = denoiser
        self._vad_read = vad_read

    @property
    def device(self) -> torch.device:
        """Where the codec encodes and decodes."""
        return self._codec.home

    @property
    def low_memory(self) -> bool:
        """Whether the codec waits on the CPU between calls."""
        return bool(self._codec.low_memory)

    def awake(self) -> AbstractContextManager[None]:
        """The codec on its device through the block: one move each way in low-memory mode, for all inside."""
        return self._codec.ready()

    def _read_settings(self) -> dict[str, Any]:
        if self._prepare is None:
            raise RuntimeError("these steps were built without the settings of a reference read")
        return self._prepare

    def estimate(self, ref_audio: str | os.PathLike[str], ref_text: str, text: str) -> tuple[int, int]:
        """How long a request's sequence will be, estimated before anything is read but the file header.

        The reference's frames come from its duration in the header (``ceil(seconds * 12.5)``); the target's
        from the length estimate on every reference frame (no speech share) for the whole text, after the text
        rules. A text that will be cut into segments therefore counts as one long sequence.

        Args:
            ref_audio: Path of the reference recording.
            ref_text: What is said in it.
            text: The text to say.
        Returns:
            ``(text_tokens, audio_frames)``: the tokens of the reference transcript and the text joined by a
            space (the model's wrap tokens not included), and reference plus target frames.
        """
        s = self._read_settings()
        info = soundfile.info(os.fspath(ref_audio))
        # A duration of whole frames is not rounded up by the float product.
        ref_frames = math.ceil(info.duration * FRAMES_PER_SECOND - 1e-9)
        ref, target = reference_texts(ref_text, text, s)
        length = length_options(s)
        target_frames = estimate_target_length(speech_frames(ref_frames, None), ref, target, **length)
        tokens = len(self._processor.encode_text(f"{ref} {target}".strip()))
        return tokens, ref_frames + target_frames

    def read(self, ref_audio: str | os.PathLike[str], ref_text: str, text: str) -> Reference:
        """Read a reference and plan the sequences that will say ``text`` in its voice (CPU only).

        ``hourglass_reader.read_reference`` in the calling thread. With a denoiser, every read of the
        reference uses its denoised copy, a temporary file deleted before this returns, also when it raises
        (see ``HourGlassProcessor.prepare_tts``).

        Raises:
            ValueError: The recording is empty.
        """
        s = self._read_settings()
        path = os.fspath(ref_audio)
        # Every read of the reference uses `source`: the recording, or its denoised copy.
        with _reference_copy(path, self._denoiser) as source:
            return read_reference(source, ref_text, text, s, vad=self._vad_read, name=path)

    @contextmanager
    def worker_reads(self) -> Iterator[Callable[[str | os.PathLike[str], str, str], Reference]]:
        """:meth:`read` run in the processor's worker processes (``hourglass_reader``), for the block.

        Yields a function with the arguments and the result of :meth:`read`. The workers are started on the
        first read that finds none idle and kept by the processor for later calls. When an exception (a
        ``KeyboardInterrupt`` included) leaves the block, every worker is stopped before it propagates, so
        none is left in an unknown state; the next block starts new ones. A read in a worker writes no file.
        An exception the read raises in the worker is raised again here; one that does not survive pickling
        arrives as a ``RuntimeError`` naming its type and message.

        The reads run in the calling threads instead (:meth:`read` itself), with a warning, in two cases:

        - with a denoiser: DeepFilterNet3 runs in this process, on torch, which the workers do not import (one
          warning per processor);
        - once a worker cannot start (``hourglass_reader.WorkerStartError``): that read and every later read
          of the processor run in the calling threads, and the processor starts no worker again; the workers
          that did start are stopped when the block ends (one warning per processor).
        """
        processor = self._processor
        if self._denoiser is not None:
            processor._denoise_reads_in_threads()
            yield self.read
            return
        if processor._workers_failed:  # said when it happened
            yield self.read
            return
        settings = self._read_settings()
        workers = processor._reference_workers()
        vad_model = None
        if self._vad_read is not None:
            vad_model = processor._vad_bytes
            if vad_model is None:
                raise RuntimeError("the Silero VAD session was built without its checked model file")

        def read(ref_audio: str | os.PathLike[str], ref_text: str, text: str) -> Reference:
            if not processor._workers_failed:
                try:
                    return workers.read(os.fspath(ref_audio), ref_text, text, settings, vad_model=vad_model)
                except WorkerStartError as error:
                    processor._workers_did_not_start(error)
            return self.read(ref_audio, ref_text, text)

        try:
            yield read
        except BaseException:
            workers.close()
            raise
        if processor._workers_failed:
            workers.close()  # none is used again

    def encode(self, reference: Reference) -> TTSPlan:
        """Encode a read reference with the codec: its plan, the reference's tokens on the CPU."""
        with self._codec.ready():
            ref_codes = torch.from_numpy(self._codec.encode(reference.wave)).long()[None]  # (1, R, Q)
        return TTSPlan(
            ref_codes=ref_codes, ref_frames=reference.ref_frames, speech_ratio=reference.speech_ratio,
            fallback=reference.fallback, ref_text=reference.ref_text, synthesis_text=reference.synthesis_text,
            segments=reference.segments, jobs=reference.jobs,
        )

    def decode(self, grid: torch.Tensor) -> np.ndarray:
        """The codec's decode of one generated grid. Shape: (1, T, Q) or (T, Q) -> (T * 1920,)"""
        with self._codec.ready():
            return self._codec.decode(grid)

    def finish(self, plan: TTSPlan, grids: Sequence[torch.Tensor], waves: Sequence[np.ndarray]) -> np.ndarray:
        """The waveform of a plan from its grids and their decodes (see ``HourGlassProcessor.finish_tts``).

        Args:
            plan: The plan.
            grids: The generated tokens of each of its jobs. Shape: (1, T_j, Q) or (T_j, Q)
            waves: :meth:`decode` of each grid. Shape: (T_j * 1920,)
        Returns:
            float32 samples at 24 kHz. Shape: (N,)
        """
        if self._finish is None:
            raise RuntimeError("these steps were built without the settings of finish_tts")
        s = self._finish
        if not len(grids) == len(waves) == len(plan.jobs):
            raise ValueError(
                f"the plan has {len(plan.jobs)} jobs but {len(grids)} grids and {len(waves)} decodes were "
                "given"
            )
        parts = list(waves)
        wav = parts[0] if len(parts) == 1 else assemble_segments(parts, CODEC_RATE)
        if s["long_tail_trim"]:
            wav = trim_long_tail(wav, CODEC_RATE)
        return pad_tail(wav, CODEC_RATE, s["tail_pad_ms"])


def _settings(
    defaults: Mapping[str, Any], keys: Sequence[str], overrides: Mapping[str, Any], where: str
) -> dict[str, Any]:
    """The settings of one call: ``overrides`` over ``defaults``, for ``keys`` only."""
    unknown = sorted(set(overrides) - set(keys))
    if unknown:
        raise TypeError(f"{where}() got unknown settings {unknown}; its settings are {list(keys)}")
    return {**{k: defaults[k] for k in keys}, **overrides}


def _vad_model(repo: str, hub: Mapping[str, Any]) -> bytes:
    """The Silero VAD model (:data:`VAD_FILE`), read like the repository's other files and checked by sha256.

    Args:
        repo: The Hub repository id or local folder the processor was loaded from.
        hub: The Hub options it was loaded with (``revision``, ``cache_dir``, ``token``, ...).
    Returns:
        The ONNX file's bytes.
    Raises:
        RuntimeError: The file is missing, cannot be fetched (for example offline, with no cached copy), or
            is not the expected file; the message names the file and the repository.
    """
    try:
        path = cached_file(repo, VAD_FILE, **hub)
    except OSError as error:
        raise RuntimeError(
            f"the vad length rule needs {VAD_FILE} from {repo}, which could not be read: {error}"
        ) from error
    if path is None:
        raise RuntimeError(f"the vad length rule needs {VAD_FILE}, which {repo} does not have")
    with open(path, "rb") as handle:
        data = handle.read()
    got = hashlib.sha256(data).hexdigest()
    if got != VAD_SHA256:
        raise RuntimeError(
            f"{VAD_FILE} of {repo} is not the expected file: sha256 {got}, expected {VAD_SHA256}"
        )
    return data


def _read_json(repo: str, name: str, hub: Mapping[str, Any]) -> dict[str, Any]:
    """A JSON file of the model repository, from the Hub cache or a local folder."""
    path = cached_file(repo, name, **hub)
    # For most missing files cached_file raises, but for a missing config.json it returns None.
    if path is None:
        raise OSError(f"{repo} has no {name}")
    with open(path, encoding="utf-8") as f:
        return dict(json.load(f))


def _check_codec_tf32(value: Any) -> None:
    """Refuse a ``codec_tf32`` that is not a ``bool``."""
    if not isinstance(value, bool):
        raise TypeError(f"codec_tf32 must be True or False, got {type(value).__name__} {value!r}")


def _check_codec_fast_path(value: Any) -> None:
    """Refuse a ``codec_fast_path`` that is not a ``bool``."""
    if not isinstance(value, bool):
        raise TypeError(f"codec_fast_path must be True or False, got {type(value).__name__} {value!r}")


def _check_ref_denoise(value: Any) -> None:
    """Refuse a ``ref_denoise`` that is not a ``bool``."""
    if not isinstance(value, bool):
        raise TypeError(f"ref_denoise must be True or False, got {type(value).__name__} {value!r}")


def _check_codec(codec: Any, *, levels: int, codebook_size: int) -> None:
    """Refuse a codec that does not run at 24 kHz or lacks the model's codec levels and codebook size."""
    config = getattr(codec, "config", None)
    rate = getattr(config, "sampling_rate", None)
    if rate != CODEC_RATE:
        raise ValueError(f"the codec must run at {CODEC_RATE} Hz, got {rate}")
    quantizer = getattr(config, "quantizer_kwargs", None) or {}
    have, size = quantizer.get("num_quantizers", 0), quantizer.get("codebook_size", 0)
    if have < levels or size != codebook_size:
        raise ValueError(
            f"the codec has {have} levels of {size} codes; the model needs {levels} levels of {codebook_size}"
        )
