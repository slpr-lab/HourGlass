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
"""HourGlass: one masked-diffusion model for text-to-speech and speech recognition.

The model reads a transcript prefix and a grid of audio codec tokens (one token per codec level per
80 ms frame) in a single sequence. For text-to-speech it predicts the masked audio tokens; for
recognition it predicts the masked transcript tokens, read where the text prefix leaves an inner stage.

``generate_speech`` and ``transcribe`` run whole requests, taking the processor (``HourGlassProcessor``)
for everything before and after the model: reading and encoding audio, the text front end, decoding audio.
``generate_speech`` given several requests generates them in length-sorted batches (``hourglass_pipeline``);
on CUDA, by default, worker processes read the references ahead of their encodes (see ``generate_speech``
for the exceptions).
"""

from __future__ import annotations

import contextlib
import functools
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import nn
from transformers import PreTrainedModel

from .configuration_hourglass import HourGlassConfig
from .hourglass_asr import resolve_settings, transcribe_grids
from .hourglass_kernels_loader import check_use_kernels, kernel_scope, load_codec_kernel_ops
from .hourglass_layers import (
    FreeCodecEmbedding,
    FreeCodecHeads,
    HourglassBackbone,
    MultiScaleRoPE,
    RMSNorm,
)
from .hourglass_pipeline import length_order, run_serial, uses_worker_reads
from .hourglass_runtime import StepGraphRunner, check_runtime
from .hourglass_sampler import TTS_SETTINGS, generate_batch

__all__ = ["HourGlassModel"]

# The tokens wrap_text adds around a transcript: BOS, EOS and the audio boundary token.
_WRAP_TOKENS = 3


class HourGlassModel(PreTrainedModel):
    """HourGlass model: embeddings, hourglass backbone and the audio and text read-outs.

    Args:
        config: The model configuration.
    """

    config_class = HourGlassConfig
    # No attribute carries this name, so checkpoint keys stay unprefixed.
    base_model_prefix = "hourglass"
    _no_split_modules = ["DLLMBlock"]

    def __init__(self, config: HourGlassConfig) -> None:
        super().__init__(config)
        if not 0 <= config.asr_exit_stage < len(config.depths):
            raise ValueError(f"asr_exit_stage {config.asr_exit_stage} is not a stage index")
        dim = config.dim
        # The mask token of every codec level is the id just past its codewords.
        self.mask_token_id = config.codebook_size
        self.text_embedding = nn.Embedding(config.text_vocab_size, dim)
        self.codebook_embedding = FreeCodecEmbedding(config.num_codebooks, config.codebook_size + 1, dim)
        self.backbone = HourglassBackbone(
            dim=dim,
            depths=config.depths,
            stage_factors=config.stage_factors,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            ffn_dim=config.ffn_dim,
            rope_scales=config.rope_scales,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            conv_kernel_sizes=config.conv_kernel_sizes,
            conv_bottleneck_ratio=config.conv_bottleneck_ratio,
            conv_norm=config.conv_norm,
            conv_dw_norm=config.conv_dw_norm,
        )
        self.codebook_heads = FreeCodecHeads(config.num_codebooks, dim, config.codebook_size)
        # Added to each frame embedding: row 0 on reference frames, row 1 on frames being generated.
        self.segment_marker = nn.Embedding(2, dim)
        # The norm of the recognition read-out, applied where the text prefix leaves `asr_exit_stage`.
        self.asr_exit_norm = RMSNorm(dim, eps=config.rms_norm_eps)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        """Rebuild the rotary frequencies; leave every parameter and stored buffer as it is.

        ``from_pretrained`` builds the model on the meta device and gives non-persistent buffers back
        uninitialised and in float32. The frequencies are recomputed in float32 on the CPU and cast to the
        parameter dtype, the values a model built in float32 and then cast with ``.to(dtype)`` holds.

        Args:
            module: A submodule; only :class:`MultiScaleRoPE` is touched.
        """
        if isinstance(module, MultiScaleRoPE):
            module.reset_frequencies(self.dtype)

    def wrap_text(
        self, text_ids: torch.Tensor, text_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Frame each transcript as ``BOS text EOS boundary``, the markers at each row's own length.

        Args:
            text_ids: Padded transcript ids. Shape: (B, S)
            text_lengths: Real tokens per row. Shape: (B,)
        Returns:
            ``(text_ids, text_lengths)``: shapes (B, S + 3) and (B,), every length 3 longer. Padding holds
            the EOS id; attention never reads it.
        """
        batch, seq = text_ids.shape
        out = text_ids.new_full((batch, seq + 3), self.config.eos_token_id)  # (B, S + 3)
        out[:, 0] = self.config.bos_token_id
        out[:, 1 : 1 + seq] = text_ids
        rows = torch.arange(batch, device=text_ids.device)  # (B,)
        end = text_lengths + 1  # (B,)
        out[rows, end] = self.config.eos_token_id
        out[rows, end + 1] = self.config.audio_boundary_id
        return out, text_lengths + 3

    def text_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Text logits from normed text states through the text embedding table, transposed.

        The product runs in the table's dtype; the logits come back as float32.

        Args:
            hidden: Normed text states. Shape: (..., D)
        Returns:
            float32 logits. Shape: (..., V_text)
        """
        weight = self.text_embedding.weight  # (V_text, D)
        return (hidden.to(weight.dtype) @ weight.t()).float()  # (..., V_text)

    def forward(
        self,
        codes: torch.Tensor,
        text_ids: torch.Tensor,
        code_lengths: torch.Tensor,
        text_lengths: torch.Tensor,
        *,
        drop: torch.Tensor | None = None,
        target_frames: torch.Tensor | None = None,
        predict_text: bool = False,
        text_only: bool = False,
        text_wrapped: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Logits for one batch of [transcript | audio token grid] rows.

        Args:
            codes: Codec tokens, the mask id where hidden; frames past a row's length are ignored.
                Shape: (B, T, Q)
            text_ids: Transcript ids, without BOS/EOS (added here unless ``text_wrapped``); the text mask id
                where hidden. Shape: (B, S)
            code_lengths: Real frames per row. Shape: (B,)
            text_lengths: Real transcript tokens per row. Shape: (B,)
            drop: True on rows that must not see the transcript (the unguided half of classifier-free
                guidance); ``None`` drops none. Shape: (B,)
            target_frames: True on frames being generated; ``None`` marks every frame as reference.
                Shape: (B, T)
            predict_text: Also return text logits, read at ``config.asr_exit_stage``.
            text_only: With ``predict_text``, return the text logits alone; the backbone stops at the exit
                stage.
            text_wrapped: ``text_ids`` and ``text_lengths`` come from :meth:`wrap_text` already and are used
                as given. The CUDA-graph decode wraps a transcript once per stage, so that the markers'
                indexed writes are not part of the recorded step.
        Returns:
            ``logits`` (B, T, Q, V) in the model dtype, unless ``text_only``; with ``predict_text``,
            ``text_logits`` (B, S + 3, V_text) in float32, over the wrapped transcript.
        """
        if text_only and not predict_text:
            raise ValueError("text_only needs predict_text")
        batch, num_frames, _ = codes.shape
        device = codes.device
        if drop is None:
            drop = torch.zeros(batch, dtype=torch.bool, device=device)  # (B,)
        if not text_wrapped:
            text_ids, text_lengths = self.wrap_text(text_ids, text_lengths)  # (B, S_w), (B,)
        text_len = text_ids.shape[1]
        text_valid = torch.arange(text_len, device=device)[None, :] < text_lengths[:, None]  # (B, S_w)
        audio_valid = torch.arange(num_frames, device=device)[None, :] < code_lengths[:, None]  # (B, T)
        # Frames past a row's end take the mask id, which keeps the table lookup in range.
        codes = codes.masked_fill(~audio_valid[:, :, None], self.mask_token_id)  # (B, T, Q)

        text_emb = self.text_embedding(text_ids)  # (B, S_w, D)
        audio_emb = self.codebook_embedding(codes)  # (B, T, D)
        if target_frames is None:
            segment = torch.zeros_like(audio_valid, dtype=torch.long)  # (B, T)
        else:
            segment = (target_frames & audio_valid).long()  # (B, T)
        audio_emb = audio_emb + self.segment_marker(segment)  # (B, T, D)
        x = torch.cat([text_emb, audio_emb], dim=1)  # (B, S_w + T, D)
        prefix_key_mask = text_valid & ~drop[:, None]  # (B, S_w)

        audio_hidden, exit_text = self.backbone(
            x,
            text_len,
            prefix_key_mask,
            audio_valid,
            text_lengths,
            text_exit_stage=self.config.asr_exit_stage if predict_text else None,
            text_exit_only=text_only,
        )
        out: dict[str, torch.Tensor] = {}
        if audio_hidden is not None:
            out["logits"] = self.codebook_heads(audio_hidden)  # (B, T, Q, V)
        if exit_text is not None:
            out["text_logits"] = self.text_logits(self.asr_exit_norm(exit_text))  # (B, S_w, V_text)
        return out

    def generate_codes(
        self,
        ref_codes: Sequence[torch.Tensor],
        ref_texts: Sequence[str],
        target_texts: Sequence[str],
        *,
        target_frames: Sequence[int],
        encode: Callable[[str], list[int]],
        runtime: str = "eager",
        use_kernels: bool = False,
        **overrides: Any,
    ) -> list[torch.Tensor]:
        """Codec tokens of each row's text, spoken in the voice of the row's reference.

        All rows are decoded together. The transcript a row is conditioned on is its reference transcript
        and its text joined by one space. The decoding settings are ``config.tts_defaults``; keyword
        arguments replace them for this call.

        Args:
            ref_codes: Reference codec tokens per row. Shape: (1, R_i, Q) or (R_i, Q)
            ref_texts: Transcript of each reference.
            target_texts: Text to speak, one per row.
            target_frames: Frames (80 ms each) to generate per row, at least 1.
            encode: Text to token ids, without special tokens.
            runtime: How the decoding calls run; a choice for this call, not a stored setting.
                ``"eager"`` runs each call in PyTorch. ``"cuda_graph"`` (the CUDA-graph decode step) records
                one whole decoding call (the guided model call, the token choice and the reveal, not the
                model call alone) as a CUDA graph and replays it for every call of both stages. It needs CUDA
                and the model on one CUDA device in eval mode, and runs one decode at a time per model object
                (the hand-off to it is not thread-safe): while it is attached to the model object for the
                call, any other decode on that object goes through it, and another ``"cuda_graph"`` call
                raises ``RuntimeError``. Among scores that tie exactly at a row's cut-off it takes the lowest
                flattened cell index (a stable sort), while the order of the eager ``topk`` is unspecified, so
                the two runtimes can reveal different cells there. See ``hourglass_runtime``.
            use_kernels: Run parts of the decoding with CUDA kernels; a choice for this call, not a stored
                setting. The kernels are compiled native code in the ``hourglass-kernels/`` folder of the
                model repository. This reads them from the model's folder, or downloads them from the Hub at
                the commit the model was loaded from, into the default Hugging Face cache (a ``cache_dir=`` or
                ``token=`` given to ``from_pretrained`` is not used for that download, and with
                ``HF_HUB_OFFLINE=1`` the files must already be in that cache), checks that their sha256 is the
                one pinned in ``config.kernels_sha256``, and runs them in this process. They need
                ``kernels>=0.19.1`` (which needs ``huggingface-hub>=1.32``), a pinned build, PyTorch 2.11
                built for CUDA 12.8, the model in eval mode on one GPU of compute capability 9.0 in float32 or
                bfloat16, and no CUDA autocast region around the call. Otherwise, or if loading them fails,
                the call runs in PyTorch with a warning; so does a model saved with ``save_pretrained``, which
                does not copy the ``hourglass-kernels/`` folder. Run one decode at a time per model object
                (not thread-safe): the kernels are attached to the model object for the call, so while one
                call has them, any other decode or transcription on that object runs them too, even with
                ``use_kernels=False``, and a second ``use_kernels=True`` call raises ``RuntimeError``. See
                ``hourglass_kernels_loader``.
            **overrides: Any of ``num_steps_a``, ``num_steps_b``, ``cfg_scale``, ``layer_penalty``,
                ``t_shift`` and ``uncond_drop_ref``.
        Returns:
            One grid of generated tokens per row, in input order. Shape: (1, target_frames[i], Q)
        Raises:
            TypeError: An override is not a decoding setting, ``runtime`` is not a string, or ``use_kernels``
                is not a bool.
            ValueError: The rows differ in number, ``config.tts_defaults`` does not hold exactly the decoding
                settings, or ``runtime`` is unknown or cannot run here (checked before any work).
            RuntimeError: ``use_kernels=True`` while another call has the kernels attached to this model, or
                ``runtime="cuda_graph"`` while another call's CUDA-graph runner is attached to it.
        """
        check_runtime(runtime, self)
        check_use_kernels(use_kernels)
        unknown = sorted(set(overrides) - set(TTS_SETTINGS))
        if unknown:
            raise TypeError(
                f"generate_codes() got unknown decoding settings {unknown}; the settings are "
                f"{list(TTS_SETTINGS)}"
            )
        stored = set(self.config.tts_defaults)
        if stored != set(TTS_SETTINGS):
            raise ValueError(
                f"config.tts_defaults must hold exactly {list(TTS_SETTINGS)}; missing "
                f"{sorted(set(TTS_SETTINGS) - stored)}, unknown {sorted(stored - set(TTS_SETTINGS))}"
            )
        if not len(ref_codes) == len(ref_texts) == len(target_texts):
            raise ValueError(
                f"ref_codes, ref_texts and target_texts must have the same rows, got "
                f"{len(ref_codes)}, {len(ref_texts)} and {len(target_texts)}"
            )
        settings = {**self.config.tts_defaults, **overrides}
        rows = [encode(f"{ref} {text}".strip()) for ref, text in zip(ref_texts, target_texts, strict=True)]
        # Kernels first: a CUDA-graph runner records its warm-ups and its capture with them attached.
        kernels = kernel_scope(self, use_kernels)
        decoder: contextlib.AbstractContextManager[Any] = (
            contextlib.nullcontext() if runtime == "eager" else StepGraphRunner(self)
        )
        with kernels, decoder:
            return generate_batch(
                self, ref_codes, rows, target_frames, **{name: settings[name] for name in TTS_SETTINGS}
            )

    def transcribe_codes(
        self,
        grids: Sequence[torch.Tensor],
        *,
        decode: Callable[[list[int]], str],
        banned_ids: Sequence[int],
        **overrides: Any,
    ) -> list[str]:
        """A transcript of each clip's codec grid.

        The clips are decoded whole, in batches by length, and the collapse and loop guards act on each
        hypothesis. The settings are ``config.asr_defaults``; keyword arguments replace them for this call,
        and ``collapse_guard=None`` or ``loop_guard=None`` switches a guard off.

        Args:
            grids: Each clip's codec tokens, every codec level. Shape: (T_i, Q) or (1, T_i, Q)
            decode: Token ids to text, special tokens skipped.
            banned_ids: Text ids never written while ``ban_brackets`` is on: the ids whose text holds a
                bracket (``hourglass_asr.bracket_ids``).
            **overrides: Any of the settings in ``config.asr_defaults``.
        Returns:
            One transcript per grid, in input order.
        Raises:
            TypeError: An override is not a recognition setting.
            ValueError: A setting is outside the implemented decode, ``config.asr_defaults`` does not hold
                exactly the settings, or a grid has the wrong shape.
        """
        settings = resolve_settings(self.config.asr_defaults, overrides)
        return transcribe_grids(
            self, grids, pieces=None, decode=decode, banned_ids=banned_ids, settings=settings
        )

    def generate_speech(
        self,
        processor: Any,
        *,
        ref_audio: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        ref_text: str | Sequence[str],
        text: str | Sequence[str],
        batch_size: int = 1,
        runtime: str = "eager",
        use_kernels: bool = False,
        ref_denoise: bool = False,
        **overrides: Any,
    ) -> Any:
        """Say ``text`` in the voice of a reference recording, or many such requests at once.

        One request: the processor encodes the reference and plans the sequences (``prepare_tts``), the model
        generates their codec tokens (:meth:`generate_codes`), and the processor decodes and finishes the
        waveform (``finish_tts``).

        Many requests (``ref_audio``, ``ref_text`` and ``text`` as three sequences of the same length, one
        entry per request): the requests are sorted by their estimated length (read from each reference's file
        header and the text, before anything is decoded) and generated ``batch_size`` requests per generation
        call, all sequences of a request in the same call, padded to the longest sequence of the call. A
        request whose text is split into several segments adds all of them to its chunk, so a call can
        generate more sequences than ``batch_size``. The steps run one after another in the calling thread
        (``hourglass_pipeline``): every reference is read (and denoised, with ``ref_denoise=True``) and
        encoded, then the generation calls run, then every output is decoded and finished. On a CUDA device,
        unless the processor is in low-memory mode or the model has float32 weights, the references are read
        in worker processes that the processor starts and keeps; with ``ref_denoise=True``, or once the
        workers cannot be started, they are read in threads of this process, with a warning. Settings,
        ``runtime``, ``use_kernels`` and ``ref_denoise`` apply to every request of the call. Run one call at a
        time per model and processor.

        A ``batch_size`` above 1 can change the generated speech: padding the sequences of a call to the
        same length changes the arithmetic of the batched products.

        Settings: each can be given as a keyword argument for this call. The value in parentheses is the
        released default, stored in ``config.json`` (decoding settings) or ``processor_config.json``
        (processor settings) under ``tts_defaults``. Decoding is greedy: there is no sampling temperature or
        seed.

        Decoding settings:
            num_steps_a (32): Model calls that fill codec levels 0-7.
            num_steps_b (16): Model calls that fill codec levels 8-15, given levels 0-7.
            cfg_scale (2.0): Classifier-free guidance scale; 0 turns guidance off.
            layer_penalty (5.0): Score subtracted per codec level, so that within a stage lower levels tend to
                be filled first.
            t_shift (0.1): Shift of the fill schedule: 1.0 is uniform; below 1, early calls fill fewer cells.
            uncond_drop_ref (True): The unguided branch, which never sees the text, also sees the reference
                audio masked.

        Processor settings:
            length_rule ("vad"): ``vad``: the reference's speaking rate counts only the part silero VAD calls
                speech; ``container``: the whole recording.
            min_chars_per_sec (8.0): Caps a sequence's length at the time its characters take at this rate; 0
                turns the cap off.
            max_seq_seconds (30.0): A text whose reference plus estimated length would pass this many seconds
                is split into segments, each said with the same reference.
            separate_repeats (3): Puts commas between the words of a run of at least this many repeats of one
                word; 0 turns it off.
            spelled_letter_weight (5.0): Length weight of a letter spelled out by its name (a plain letter
                weighs 1); 0 turns it off.
            spelled_letter_min_run (5): Shortest run of spelled-out letters that gets that weight.
            voiced_fraction_fallback (0.2): When silero VAD calls less than 0.6 of the reference speech (as
                for a whisper) and pYIN finds less than this share of its active frames voiced, the larger
                energy-active share is used instead; 0 turns it off.
            long_tail_trim (True): Trims the silent tail of an output longer than 30 seconds.
            tail_pad_ms (300): Milliseconds of digital silence appended at the end.

        ``codec_tf32`` and ``codec_fast_path`` are options of the processor, given to
        ``AutoProcessor.from_pretrained``; see ``HourGlassProcessor``.

        Args:
            processor: The ``HourGlassProcessor`` of this model.
            ref_audio: Path of the reference recording, or a sequence of paths; arrays are not accepted.
            ref_text: What is said in it, or a sequence of transcripts.
            text: The text to say, or a sequence of texts.
            batch_size: Requests per generation call, at least 1. With a single request it changes nothing.
            runtime: ``"eager"`` or ``"cuda_graph"``, as in :meth:`generate_codes`; a choice for this call.
                ``"cuda_graph"`` records one decoding call (the guided model call, the token choice and the
                reveal) as a CUDA graph and replays it for every call of both stages. It needs CUDA and the
                model on one CUDA device in eval mode, and is designed to produce the same tokens as the eager
                decode.
            use_kernels: Run the CUDA kernels where they can run, as in :meth:`generate_codes`; a choice for
                this call. They are compiled native code from the ``hourglass-kernels/`` folder of the model
                repository and need ``kernels>=0.19.1`` (which needs ``huggingface-hub>=1.32``); one decode at
                a time per model object applies (not thread-safe), as described there. When the build also has
                the audio codec's two operators, they are attached to the processor's codec for this call: on
                a float32 codec with its fast path (the processor's ``codec_fast_path``) on a GPU of compute
                capability 9.0, they run the rotation of its rotary embedding, and the residual adds of its
                layers only where the residual stream is contiguous. On any other GPU, or on the CPU, the
                codec runs without them. Where they do not run, the codec runs its own operations, with no
                warning of its own. Other encodes and decodes of that codec during the call use them too.
            ref_denoise: Clean a noisy reference with DeepFilterNet3 before it is used, a choice for this call
                (off by default). The processor reads the denoiser's files from ``dfn3/`` of its repository
                and runs them with onnxruntime; see ``HourGlassProcessor.prepare_tts``.
            **overrides: Decoding settings (``config.tts_defaults``) or processor settings
                (``processor.TTS_PREPARE_KEYS`` and ``processor.TTS_FINISH_KEYS``) for this call.
        Returns:
            The speech: float32 samples at 24 kHz (a numpy array), shape (N,); for sequences, a list of them
            in the order of the requests.
        Raises:
            TypeError: An override is none of these settings, ``runtime`` is not a string, ``use_kernels`` or
                ``ref_denoise`` is not a bool, ``batch_size`` is not an int, an argument is neither a single
                value nor a sequence of them, or single values and sequences are mixed (raised before any
                audio is read).
            ValueError: ``runtime`` is unknown or cannot run here, ``batch_size`` is below 1, or the sequences
                differ in length (raised before any audio is read).
            RuntimeError: A model file the call needs cannot be used: the Silero VAD model of the ``vad``
                length rule, or the denoiser's files with ``ref_denoise=True`` (see
                ``HourGlassProcessor.prepare_tts``).
        """
        check_runtime(runtime, self)
        check_use_kernels(use_kernels)
        if not isinstance(ref_denoise, bool):
            raise TypeError(
                f"ref_denoise must be True or False, got {type(ref_denoise).__name__} {ref_denoise!r}"
            )
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError(f"batch_size must be an int, got {type(batch_size).__name__} {batch_size!r}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        requests = _speech_requests(ref_audio, ref_text, text)
        decoding = {k: overrides.pop(k) for k in list(overrides) if k in TTS_SETTINGS}
        options = {"runtime": runtime, "use_kernels": use_kernels, "ref_denoise": ref_denoise}
        steps = None
        if requests is not None and len(requests) != 1:
            # Every setting is checked, and every model file it needs loaded, before any audio is read.
            steps = processor._speech_steps(ref_denoise=ref_denoise, **overrides)
            if not requests:
                return []
        elif use_kernels:
            # prepare_tts's settings check, made here first: an invalid setting fails before the lookup below.
            prepare = {k: v for k, v in overrides.items() if k not in processor.TTS_FINISH_KEYS}
            processor._prepare_settings(prepare, "prepare_tts")
        # The codec's operators from the kernel build, attached to the processor's codec for the whole call.
        with processor._codec.kernel_ops(load_codec_kernel_ops(self) if use_kernels else None):
            if requests is None:
                return self._speak(processor, ref_audio, ref_text, text, decoding, overrides, **options)
            if steps is None:
                return [self._speak(processor, *requests[0], decoding, overrides, **options)]
            keys = [steps.estimate(*request) for request in requests]
            order = length_order(
                [(tokens + _WRAP_TOKENS, frames) for tokens, frames in keys],
                self.config.depths, self.config.stage_factors,
            )
            generate = functools.partial(
                self._generate_plans, encode=processor.encode_text, decoding=decoding, runtime=runtime,
                use_kernels=use_kernels,
            )
            float32 = any(p.dtype == torch.float32 for p in self.parameters())
            worker_reads = uses_worker_reads(steps.device, low_memory=steps.low_memory, float32=float32)
            return run_serial(steps, requests, order, batch_size, generate, worker_reads=worker_reads)

    def _speak(
        self,
        processor: Any,
        ref_audio: str | os.PathLike[str],
        ref_text: str,
        text: str,
        decoding: Mapping[str, Any],
        overrides: Mapping[str, Any],
        *,
        runtime: str,
        use_kernels: bool,
        ref_denoise: bool,
    ) -> Any:
        """One request through ``prepare_tts``, :meth:`generate_codes` and ``finish_tts``."""
        prepare = {k: v for k, v in overrides.items() if k not in processor.TTS_FINISH_KEYS}
        finish = {k: v for k, v in overrides.items() if k in processor.TTS_FINISH_KEYS}
        plan = processor.prepare_tts(ref_audio, ref_text, text, ref_denoise=ref_denoise, **prepare)
        rows = len(plan.jobs)
        # The sampler builds its batch on the device of the reference tokens.
        ref_codes = plan.ref_codes.to(self.device)
        grids = self.generate_codes(
            [ref_codes] * rows,
            [plan.ref_text] * rows,
            [job_text for job_text, _ in plan.jobs],
            target_frames=[frames for _, frames in plan.jobs],
            encode=processor.encode_text,
            runtime=runtime,
            use_kernels=use_kernels,
            **decoding,
        )
        return processor.finish_tts(plan, grids, **finish)

    def _generate_plans(
        self,
        plans: list[Any],
        *,
        encode: Callable[[str], list[int]],
        decoding: Mapping[str, Any],
        runtime: str,
        use_kernels: bool,
    ) -> list[list[torch.Tensor]]:
        """One :meth:`generate_codes` call for every sequence of ``plans``.

        Args:
            plans: The plans of one chunk of requests (``TTSPlan``), each with its reference tokens.
            encode: Text to token ids.
            decoding: Decoding settings for the call.
            runtime: As in :meth:`generate_codes`.
            use_kernels: As in :meth:`generate_codes`.
        Returns:
            Each plan's grids, in the order of its jobs, on the CPU. Shape: (1, T_j, Q) each
        """
        refs: list[torch.Tensor] = []
        ref_texts: list[str] = []
        texts: list[str] = []
        frames: list[int] = []
        owners: list[int] = []
        for k, plan in enumerate(plans):
            # The sampler builds its batch on the device of the reference tokens.
            ref_codes = plan.ref_codes.to(self.device)
            for job_text, job_frames in plan.jobs:
                refs.append(ref_codes)
                ref_texts.append(plan.ref_text)
                texts.append(job_text)
                frames.append(job_frames)
                owners.append(k)
        grids = self.generate_codes(
            refs, ref_texts, texts, target_frames=frames, encode=encode, runtime=runtime,
            use_kernels=use_kernels, **decoding,
        )
        out: list[list[torch.Tensor]] = [[] for _ in plans]
        for k, grid in zip(owners, grids, strict=True):
            out[k].append(grid.cpu())  # host data between the stages
        return out

    def transcribe(
        self,
        processor: Any,
        audio: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        **overrides: Any,
    ) -> str | list[str]:
        """Transcribe one recording or several.

        The processor encodes each recording, cutting one longer than ``max_input_seconds`` at its pauses
        (``prepare_asr``); the model decodes them in batches by length, each piece of a cut recording on its
        own, with the collapse and loop guards, and joins a recording's pieces; the processor hands the
        transcripts back without leading or trailing whitespace (``finish_asr``).

        Settings: each can be given as a keyword argument for this call. The value in parentheses is the
        released default, stored in ``config.json`` (recognition settings) or ``processor_config.json``
        (processor settings) under ``asr_defaults``. Decoding is greedy: there is no sampling temperature or
        seed.

        Recognition settings:
            sampler ("pbeb"): Slot-choice rule: MDM-ASR's position-biased, entropy-bounded rule (the only one
                implemented).
            pb_lambda (0.02): Position penalty of that rule.
            eb_gamma (0.0): Entropy budget of one model call: the best-ranked slots are revealed while their
                summed entropy, less the largest term, stays within it (at least one slot per call).
            score ("prob"): Slots are ranked by their top probability, times the position penalty (the only
                option implemented).
            ban_brackets (True): Never writes a text token that contains a bracket.
            remask_loop_at (0.875): Share of a row's slots revealed before the re-masking loop starts; 0 turns
                it off.
            remask_loop_steps (0.25): Length of the loop, as a share of the row's slots.
            remask_loop_k (1): Slots revealed and masked again per loop call (only 1 is implemented).
            merge_pass (True): After decoding, offers each doubtful pair of neighbouring tokens a single-token
                replacement.
            merge_prob (0.8): Probability the replacement token needs.
            merge_conf (0.5): A pair is tried only if the lower confidence of its two tokens is at most this.
            collapse_guard ({"check": "none", "empty": True, "fallback": {"asr_cfg": 0.5}, "min_seconds": 2.0,
                "rate": 0.375}): Decodes again, with the audio-side guidance weight in ``fallback`` and, under
                guidance, no merge pass, a hypothesis with fewer than ``rate`` words per second on audio of at
                least ``min_seconds`` seconds, and keeps the new one if it has more words (``check`` must be
                ``"none"``); ``None`` turns it off.
            loop_guard ({"min_words": 3}): Cuts a hypothesis that is one sentence of at least ``min_words``
                words written two or more times (the last copy may be cut short) down to its first copy;
                ``None`` turns it off.
            asr_cfg (0.0): Audio-side guidance weight; 0 makes no second model call. Any other value needs
                ``collapse_guard=None`` and ``merge_pass=False``, or the call raises ``ValueError``.
            frame_budget (1000): Codec frames one decoding batch may hold, padding included.

        Processor settings:
            max_input_seconds (30.0): A recording longer than this is cut at its pauses into pieces decoded on
                their own; 0 turns cutting off.
            segmenter ({"frame_seconds": 0.02, "loudness_percentile": 95.0, "min_pause_seconds": 0.2,
                "min_piece_seconds": 3.0, "pause_db": 25.0}): Where the cuts may fall: piece and pause
                lengths, loudness threshold.

        Args:
            processor: The ``HourGlassProcessor`` of this model.
            audio: Path of a recording, or a sequence of paths; arrays and bytes are not accepted.
            **overrides: Recognition settings (``config.asr_defaults``; ``collapse_guard=None`` or
                ``loop_guard=None`` switches a guard off) or processor settings (``processor.ASR_KEYS``).
        Returns:
            The transcript, or one per recording when ``audio`` is a sequence; outer whitespace stripped.
        Raises:
            TypeError: ``audio`` is not a path or a sequence of paths, or an override is none of these
                settings (raised before any audio is read or the model is called).
            ValueError: A setting is outside the implemented decode.
        """
        single = isinstance(audio, (str, os.PathLike))
        front = {k: overrides.pop(k) for k in list(overrides) if k in processor.ASR_KEYS}
        settings = resolve_settings(self.config.asr_defaults, overrides)
        # The processor checks that ``audio`` names files before it reads any.
        units = processor.prepare_asr(audio, frame_budget=settings["frame_budget"], **front)
        texts = transcribe_grids(
            self,
            [unit.codes for unit in units],
            pieces=[list(unit.pieces) for unit in units],
            decode=processor.decode_text,
            banned_ids=processor.banned_ids() if settings["ban_brackets"] else [],
            settings=settings,
        )
        texts = processor.finish_asr(units, texts)
        return texts[0] if single else texts


def _speech_requests(
    ref_audio: Any, ref_text: Any, text: Any
) -> list[tuple[str | os.PathLike[str], str, str]] | None:
    """The requests of ``generate_speech``: ``None`` for one request given as single values, else the list.

    Raises:
        TypeError: An argument is neither a single value (a path, or a ``str`` for the texts) nor a sequence
            of them (an array or ``bytes`` is neither), or single values and sequences are mixed.
        ValueError: The sequences differ in length.
    """
    given = {"ref_audio": ref_audio, "ref_text": ref_text, "text": text}
    what = {"ref_audio": "a path (str or os.PathLike)", "ref_text": "a str", "text": "a str"}

    def single(name: str, value: Any) -> bool:
        return isinstance(value, (str, os.PathLike)) if name == "ref_audio" else isinstance(value, str)

    def many(value: Any) -> bool:
        return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview))

    kinds = {}
    for name, value in given.items():
        if single(name, value):
            kinds[name] = "single"
        elif many(value):
            kinds[name] = "many"
        else:
            raise TypeError(
                f"{name} must be {what[name]} or a sequence of them; arrays and bytes are not accepted (got "
                f"{type(value).__name__})"
            )
    if set(kinds.values()) == {"single"}:
        return None
    if set(kinds.values()) != {"many"}:
        raise TypeError(
            "ref_audio, ref_text and text must be all single values or all sequences, one entry per request "
            f"(got {', '.join(f'{name} as {kind}' for name, kind in kinds.items())})"
        )
    lengths = {name: len(value) for name, value in given.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"ref_audio, ref_text and text must have the same length, got {lengths}")
    for name, value in given.items():
        wrong = [i for i, item in enumerate(value) if not single(name, item)]
        if wrong:
            raise TypeError(f"{name}[{wrong[0]}] must be {what[name]}, got {type(value[wrong[0]]).__name__}")
    return list(zip(ref_audio, ref_text, text, strict=True))
