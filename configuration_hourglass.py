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
"""Configuration of HourGlass, a masked-diffusion model for text-to-speech and speech recognition."""

from __future__ import annotations

import copy
from typing import Any

from transformers import PretrainedConfig

__all__ = ["KERNELS_SHA256_UNPINNED", "HourGlassConfig"]

# The value of `kernels_sha256` while no CUDA kernel build is pinned: with it, `use_kernels=True` runs
# PyTorch and logs why.
KERNELS_SHA256_UNPINNED = "unpinned"

# Text-to-speech decoding: reveal steps for codebook levels below and from `stage_split`, the guidance
# scale, the coarse-first ordering penalty, the step-schedule shift, and whether the unconditional
# branch of guidance also hides the reference audio.
_TTS_DEFAULTS: dict[str, Any] = {
    "num_steps_a": 32,
    "num_steps_b": 16,
    "cfg_scale": 2.0,
    "layer_penalty": 5.0,
    "t_shift": 0.1,
    "uncond_drop_ref": True,
}
# Speech-recognition decoding: the slot sampler and its position penalty, the confidence score, banned
# bracket tokens, the late re-masking loop, the token-merge pass, the collapse and repetition guards,
# audio-side guidance (off) and the frame budget of one batch.
_ASR_DEFAULTS: dict[str, Any] = {
    "sampler": "pbeb",
    "pb_lambda": 0.02,
    "eb_gamma": 0.0,
    "score": "prob",
    "ban_brackets": True,
    "remask_loop_at": 0.875,
    "remask_loop_steps": 0.25,
    "remask_loop_k": 1,
    "merge_pass": True,
    "merge_prob": 0.8,
    "merge_conf": 0.5,
    "collapse_guard": {
        "rate": 0.375,
        "min_seconds": 2.0,
        "empty": True,
        "check": "none",
        "fallback": {"asr_cfg": 0.5},
    },
    "loop_guard": {"min_words": 3},
    "asr_cfg": 0.0,
    "frame_budget": 1000,
}


class HourGlassConfig(PretrainedConfig):
    r"""Configuration of a [`HourGlassModel`].

    The backbone is a stack of transformer blocks in five stages whose audio positions run at 80, 160,
    320, 160 and 80 ms. A transcript prefix precedes the audio frames in one sequence; each frame holds
    one token from each of `num_codebooks` codec levels. The defaults are the released model's.

    Args:
        dim (`int`): Hidden size.
        depths (`list[int]`): Blocks per stage.
        stage_factors (`list[int]`): Audio downsampling of each stage relative to the 80 ms frame grid.
        num_heads (`int`): Attention query heads.
        num_kv_heads (`int`): Attention key/value heads (grouped-query attention).
        ffn_dim (`int`): Hidden size of the gated feed-forward layer.
        rope_scales (`list[float]`): Rotary position scale of the audio positions in each stage; text
            positions are unscaled.
        rope_theta (`float`): Rotary base.
        rms_norm_eps (`float`): Epsilon of the RMS norms.
        conv_kernel_sizes (`list[int]`): Depthwise kernel of each stage's convolution module.
        conv_bottleneck_ratio (`float`): Inner width of the convolution module relative to `dim`.
        conv_norm (`str`): Pre-norm of the convolution module.
        conv_dw_norm (`str`): Norm after its depthwise convolution.
        num_codebooks (`int`): Codec levels per audio frame.
        codebook_size (`int`): Tokens per codec level, before the mask token.
        text_vocab_size (`int`): Text vocabulary size.
        stage_split (`int`): Codec levels decoded in the first of the two decoding stages.
        asr_exit_stage (`int`): Backbone stage (0-based) whose output is read for recognized text.
        asr_slot_a (`float`), asr_slot_b (`int`): Text slots for recognition,
            `ceil(asr_slot_a * frames) + asr_slot_b`.
        bos_token_id (`int`), eos_token_id (`int`): Text ids that open and close the transcript.
        audio_boundary_id (`int`): Text id between the transcript and the audio frames.
        text_mask_id (`int`): Text id of a masked text slot.
        codec_repo (`str`), codec_revision (`str`): The audio codec on the Hugging Face Hub, and the
            revision it is loaded at.
        codec_num_quantizers (`int`): Codec levels used.
        kernels_sha256 (`str`): Expected sha256 of the CUDA kernel build (the compiled file in the
            `hourglass-kernels/` folder of the model repository), checked before `use_kernels=True` loads
            it. The placeholder `"unpinned"` means no build is pinned; such calls run PyTorch.
        tts_defaults (`dict`): Default text-to-speech decoding settings.
        asr_defaults (`dict`): Default speech-recognition decoding settings.
    """

    model_type = "hourglass"

    def __init__(
        self,
        *,
        dim: int = 4096,
        depths: list[int] | None = None,
        stage_factors: list[int] | None = None,
        num_heads: int = 32,
        num_kv_heads: int = 8,
        ffn_dim: int = 14336,
        rope_scales: list[float] | None = None,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-5,
        conv_kernel_sizes: list[int] | None = None,
        conv_bottleneck_ratio: float = 0.25,
        conv_norm: str = "rms",
        conv_dw_norm: str = "layer",
        num_codebooks: int = 16,
        codebook_size: int = 1024,
        text_vocab_size: int = 155136,
        stage_split: int = 8,
        asr_exit_stage: int = 3,
        asr_slot_a: float = 0.45,
        asr_slot_b: int = 10,
        bos_token_id: int = 0,
        eos_token_id: int = 2,
        audio_boundary_id: int = 6,
        text_mask_id: int = 5,
        codec_repo: str = "OpenMOSS-Team/MOSS-Audio-Tokenizer",
        codec_revision: str = "3cd226ba2947efa357ef453bcad111b6eafba782",
        codec_num_quantizers: int = 16,
        kernels_sha256: str = KERNELS_SHA256_UNPINNED,
        tts_defaults: dict[str, Any] | None = None,
        asr_defaults: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.dim = dim
        self.depths = [4, 10, 4, 10, 4] if depths is None else list(depths)
        self.stage_factors = [1, 2, 4, 2, 1] if stage_factors is None else list(stage_factors)
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.ffn_dim = ffn_dim
        self.rope_scales = [0.25, 0.5, 1.0, 0.5, 0.25] if rope_scales is None else list(rope_scales)
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.conv_kernel_sizes = [15, 15, 9, 15, 15] if conv_kernel_sizes is None else list(conv_kernel_sizes)
        self.conv_bottleneck_ratio = conv_bottleneck_ratio
        self.conv_norm = conv_norm
        self.conv_dw_norm = conv_dw_norm
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.text_vocab_size = text_vocab_size
        self.stage_split = stage_split
        self.asr_exit_stage = asr_exit_stage
        self.asr_slot_a = asr_slot_a
        self.asr_slot_b = asr_slot_b
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.audio_boundary_id = audio_boundary_id
        self.text_mask_id = text_mask_id
        self.codec_repo = codec_repo
        self.codec_revision = codec_revision
        self.codec_num_quantizers = codec_num_quantizers
        self.kernels_sha256 = kernels_sha256
        self.tts_defaults = copy.deepcopy(_TTS_DEFAULTS if tts_defaults is None else tts_defaults)
        self.asr_defaults = copy.deepcopy(_ASR_DEFAULTS if asr_defaults is None else asr_defaults)
        # The text embedding and the audio heads are separate weights.
        if kwargs.pop("tie_word_embeddings", False):
            raise ValueError("HourGlassConfig requires tie_word_embeddings=False")
        super().__init__(tie_word_embeddings=False, **kwargs)

    def __eq__(self, other: object) -> bool:
        # Recent transformers turns each config subclass into a dataclass, whose generated __eq__ compares
        # only declared fields; this class sets its own in __init__, so compare every attribute instead.
        return isinstance(other, PretrainedConfig) and self.__dict__ == other.__dict__
