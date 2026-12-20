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
# Portions of this file are adapted from the MOSS Audio Tokenizer (modeling_moss_audio_tokenizer.py of
# https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer at revision
# 3cd226ba2947efa357ef453bcad111b6eafba782), Copyright 2026 OpenMOSS and the HuggingFace Inc. team, licensed
# under the Apache License, Version 2.0: the forward of its Transformer stacks, of their layers (the layer
# norms, the feed-forward layers, the layer scales and the residual adds) and of their attention modules (the
# in and out projections, the rotary embedding (apply_rope) and the causal window mask), and the forward and
# decode_codes of its residual LFQ quantizer and of its LFQ levels (with decode_latents, decode_code and the
# weight-normalised 1x1 convolutions, WNConv1d), are reproduced with the same operations in the same order.
# Changed here: the zero position offset, the rotary tables and the attention mask are computed once per stack
# call instead of once per layer; on torch 2.11, on the CPU and on CUDA GPUs, the attention is handed the
# float mask it would make from the boolean one; the quantizer's weight-normalised weights, normalised
# codebooks and their squared norms are computed once per device instead of once per call; and while the CUDA
# operators of the kernel build are attached, the rotation, and the residual adds after the layer scales where
# their tensors are contiguous, are computed by them with the same roundings.
"""The MOSS Audio Tokenizer with fewer kernel launches per call.

The codec runs its own code, loaded from its repository at the pinned revision. Each layer of its Transformer
stacks recomputes values that are the same for every layer of a stack: the zero position offset, the rotary
tables, the causal window mask, and the float mask that ``scaled_dot_product_attention`` makes from that
boolean mask. Its quantizer recomputes, at every call, values that depend only on its weights: the
weight-normalised weights of its 1x1 convolutions, and each level's L2-normalised codebook and the squared
norms of its entries. :func:`install` replaces the ``forward`` of each Transformer stack of a loaded codec
with one that computes the offset, the rotary tables and the window mask once per call (and, with the float
mask described below, the float mask too) and then calls every layer as the codec's own stack does, the
``forward`` of each layer's attention module with one that uses these values, and the ``forward`` of each
layer with one that runs the layer's own forward unless the codec operators below are attached. It replaces
the quantizer's ``forward`` and ``decode_codes`` with ones that compute its values once per device of its
weights and keep them (:meth:`FastPath.clear_caches` drops them). Everything else runs with the same
operations, in the same order, as the codec's code (``hourglass-kernels/BUILD.md`` records the bitwise
comparisons). The replacements
are attributes of the stack, layer, attention and quantizer objects; the codec's classes and its file are not
changed.

The kernel build of the model repository (``hourglass-kernels/``) may have two CUDA operators for the codec,
which the processor attaches to the fast path (:attr:`FastPath.ops`) for a ``generate_speech(...,
use_kernels=True)`` call. While they are attached, on float32 tensors on a GPU of compute capability 9.0 and
with no gradients recorded, each attention module rotates its queries and keys with ``rope_interleaved``, and
each layer adds its residuals with ``scale_residual``, but only where the layer's residual stream and update
are contiguous. Compute capability 9.0 is the only one the build has machine code for, and the one the loader
requires of the model's GPU (``hourglass_kernels_loader.VALIDATED_STACK``); it is read once per device. On a
GPU of any other compute capability neither operator runs, as on the CPU, whichever GPU the model is on.
Where the residual stream is not contiguous, as in a stack whose input is a transposed view (the stream keeps
that layout through every layer), the residual add runs the codec's own expression, so that every tensor
keeps the layout the codec's own code gives it. Each operator rounds every product, sum and difference on its
own, as the PyTorch operations it stands in for do.

:func:`install` replaces nothing unless every check of :func:`guard_failure` holds: the codec is a
``MossAudioTokenizerModel`` whose source file has the sha256 :data:`MOSS_SOURCE_SHA256` (the file of the
revision this module was written against), with the configuration this module reproduces. An object of
another class is left alone, with a DEBUG line; a MOSS codec that fails a check is left alone, with one
WARNING naming the check.

The attention mask is either the boolean mask the codec builds (``"bool"``) or the float mask the attention
function would make from it (``"float"``: 0.0 where attention is allowed, -inf elsewhere). By default the
float mask is used only on torch 2.11, and there only on the CPU and on CUDA GPUs, the release and the devices
on which it was checked to give the same outputs; on any other release or device the boolean mask is used,
which is the codec's own mask.

The layers, their attention modules, and the norms and linear projections inside them are called as modules,
as in the codec's own code. The fast path folds away the work of four kinds of module: the rotary embedding,
the quantizer's levels, the quantizer's 1x1 convolutions, and, where ``scale_residual`` runs the residual add,
the layer scale. Such a module is called as a module, and runs its own computation for that call, whenever
``nn.Module.__call__`` would run hooks for it (:func:`_hooked`; for a convolution, also hooks of the
parametrisation that computes its weight). Without hooks the folded work runs.

A patched stack runs the codec's own forward when the fast path is switched off (:attr:`FastPath.enabled`),
when the stack or one of its layers holds a streaming state (the codec's ``chunk_duration`` mode), or when the
call passes arguments besides the input. The conditions under which the attention modules, the layers and
the quantizer run their own code are in :class:`_AttentionForward`, :class:`_LayerForward` and
:attr:`FastPath.enabled`. An error raised on the fast path reaches the caller as raised, and the call is not
run again.
"""

from __future__ import annotations

import contextvars
import hashlib
import inspect
import logging
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules import module as _torch_module
from torch.nn.utils import parametrize

from .hourglass_kernels_loader import VALIDATED_STACK

__all__ = ["MOSS_SOURCE_SHA256", "FastPath", "guard_failure", "install"]

logger = logging.getLogger(__name__)

# sha256 of modeling_moss_audio_tokenizer.py at the codec revision 3cd226ba2947efa357ef453bcad111b6eafba782,
# the file whose computations this module reproduces.
MOSS_SOURCE_SHA256 = "65cae7744845f1b8ac65957e918cea508efe331a38e87b882b7530b6c8d7caa5"
# The attention mask: "auto" (the float mask on torch 2.11, the boolean mask on any other release), or
# "float" or "bool" to choose one. The float mask is handed to the attention only on the CPU and on CUDA GPUs
# (_float_mask_device).
_MASK_VARIANT = "auto"
_FLOAT_MASK_TORCH = ("2", "11")  # the torch release on which the float mask was checked

_MODEL = "MossAudioTokenizerModel"
_STACK = "MossAudioTokenizerTransformer"
_LAYER = "MossAudioTokenizerTransformerLayer"
_ATTENTION = "MossAudioTokenizerMultiheadAttention"
_LAYER_SCALE = "MossAudioTokenizerLayerScale"
_QUANTIZER = "MossAudioTokenizerResidualLFQ"
_LEVEL = "MossAudioTokenizerLFQ"
# Set on the codec by install: its FastPath, or None once the guard has failed.
_INSTALLED = "_hourglass_fast_path"
_CALL = "hourglass_stack_call"  # the name of each stack's context variable
# Whether each device met with the codec operators attached has the compute capability of the validated
# stack, read once per device (_on_validated_gpu).
_VALIDATED_DEVICES: dict[torch.device, bool] = {}


class FastPath:
    """The fast path installed on one codec by :func:`install`, and its switches.

    Attributes:
        enabled: Whether the patched stacks, layers, attention modules and quantizer run the fast path (the
            default). When ``False``, every patched method runs the codec's own code, so that the two can be
            compared on the same weights. ``decode_codes`` also runs the codec's own code while gradients are
            recorded: the values the fast path keeps carry no graph (the processor always decodes without
            gradients). Likewise the operators of :attr:`ops` run only while no gradients are recorded: they
            have no gradient formula.
        mask: The attention mask of the patched attention modules, fixed at install: ``"float"`` or
            ``"bool"``. With ``"float"``, the boolean mask is still handed to the attention on a device other
            than the CPU or a CUDA GPU.
        ops: The kernel module whose codec operators, ``rope_interleaved`` and ``scale_residual``, the fast
            path runs on float32 tensors on a GPU of compute capability 9.0 (:func:`_on_validated_gpu`)
            without gradients, or ``None`` (the default) for none. The
            processor attaches it for a ``generate_speech(..., use_kernels=True)`` call
            (``_Codec.kernel_ops``). While it is set, the attention modules rotate their queries and keys with
            ``rope_interleaved``, and the layers add their residuals with ``scale_residual`` only where the
            layer's residual stream and update are contiguous; elsewhere the codec's own expression runs.
    """

    def __init__(self, mask: str) -> None:
        self.enabled = True
        self.mask = mask
        self.ops: Any | None = None
        # The quantizer's values, per device of its weights, filled at its first call there:
        # ("input_proj" | "output_proj" | "in_proj" | "out_proj" | "codebook" | "codebook_norms", level).
        self._constants: dict[torch.device, dict[tuple[str, int], torch.Tensor]] = {}

    def clear_caches(self) -> None:
        """Drop the quantizer's kept values, computed from its weights at its first call on a device; the next
        call computes them again. The processor calls this whenever it moves the codec; call it too after
        changing the quantizer's weights in place."""
        self._constants.clear()


def _mask_variant() -> str:
    """The attention mask :data:`_MASK_VARIANT` asks for, on the running torch.

    Raises:
        ValueError: ``_MASK_VARIANT`` is not ``"auto"``, ``"float"`` or ``"bool"``.
    """
    if _MASK_VARIANT in ("float", "bool"):
        return _MASK_VARIANT
    if _MASK_VARIANT != "auto":
        raise ValueError(f'_MASK_VARIANT must be "auto", "float" or "bool", got {_MASK_VARIANT!r}')
    release = tuple(str(torch.__version__).split("+")[0].split(".")[:2])
    return "float" if release == _FLOAT_MASK_TORCH else "bool"


def _float_mask_device(device: torch.device) -> bool:
    """Whether the float mask may be handed to the attention on ``device``: only on the CPU and on CUDA GPUs,
    where it was checked (a ROCm build of torch also names its GPUs ``cuda``; there the boolean mask is
    used); on any other device, the boolean mask is."""
    return device.type == "cpu" or (device.type == "cuda" and torch.version.hip is None)


def _stacks(codec: Any) -> list[tuple[str, Any]]:
    """The Transformer stacks of the codec's encoder and decoder, with their names, in call order."""
    return [
        (name, module)
        for part in ("encoder", "decoder")
        for name, module in getattr(codec, part).named_modules(prefix=part)
        if type(module).__name__ == _STACK
    ]


def _stack_failure(name: str, stack: Any) -> str | None:
    """The first check a Transformer stack fails, or ``None``."""
    if "forward" in vars(stack):
        return f"the forward of {name} is already replaced"
    if stack.positional_embedding != "rope" or stack.rope is None:
        return f"{name} has positional_embedding {stack.positional_embedding!r}, not 'rope'"
    if not len(stack.layers):
        return f"{name} has no layers"
    first: Any = None
    for index, layer in enumerate(stack.layers):
        where = f"{name}.layers.{index}"
        attention = getattr(layer, "self_attn", None)
        if type(layer).__name__ != _LAYER or type(attention).__name__ != _ATTENTION:
            return f"{where} is a {type(layer).__name__}, not a {_LAYER} with a {_ATTENTION}"
        if first is None:
            first = attention
        if "forward" in vars(layer):
            return f"the forward of {where} is already replaced"
        if "forward" in vars(attention):
            return f"the forward of {where}.self_attn is already replaced"
        if attention.causal is not True or type(attention.context) is not int:
            return f"the attention of {where} is not causal with an integer context"
        projections = (len(attention.in_projs), len(attention.out_projs))
        if layer.weights_per_step or attention.weights_per_step or projections != (1, 1):
            return f"{where} has weights_per_step {attention.weights_per_step}, not 0"
        if layer.gating is not None or layer.linear1 is None or layer.linear2 is None:
            return f"{where} has a gating module in place of linear1 and linear2"
        for scale in (layer.layer_scale_1, layer.layer_scale_2):
            if type(scale).__name__ != _LAYER_SCALE or scale.channel_last is not True:
                return f"{where} has no channel-last layer scale ({_LAYER_SCALE})"
        for norm in (layer.norm1, layer.norm2):
            if type(norm) is not nn.LayerNorm:
                return f"{where} has a {type(norm).__name__} norm, not nn.LayerNorm"
        if (
            attention.rope is not stack.rope
            or attention.context != first.context
            or attention.num_heads != first.num_heads
            or attention.embed_dim != first.embed_dim
        ):
            return f"the attention of {where} differs from that of the stack's first layer"
        head = attention.embed_dim // attention.num_heads
        if head <= 0 or head % 2 or head * attention.num_heads != attention.embed_dim:
            return f"the attention of {where} has heads of width {head}, which the rotary embedding refuses"
    return None


def _weight_normed_1x1(module: Any) -> bool:
    """Whether ``module`` is a 1x1 ``nn.Conv1d`` whose weight, and nothing else, is weight-normalised."""
    if not isinstance(module, nn.Conv1d) or module.kernel_size != (1,):
        return False
    if not parametrize.is_parametrized(module) or set(module.parametrizations) != {"weight"}:
        return False
    chain = module.parametrizations["weight"]
    return len(chain) == 1 and type(chain[0]).__name__ == "_WeightNorm"


def _quantizer_failure(quantizer: Any) -> str | None:
    """The first check the codec's quantizer fails, or ``None``."""
    if type(quantizer).__name__ != _QUANTIZER:
        return f"the quantizer is a {type(quantizer).__name__}, not a {_QUANTIZER}"
    for method in ("forward", "decode_codes"):
        if method in vars(quantizer):
            return f"the {method} of the quantizer is already replaced"
    convolutions = [
        ("quantizer.input_proj", quantizer.input_proj), ("quantizer.output_proj", quantizer.output_proj)
    ]
    for index, level in enumerate(quantizer.quantizers):
        if type(level).__name__ != _LEVEL:
            return f"quantizer.quantizers.{index} is a {type(level).__name__}, not a {_LEVEL}"
        convolutions += [(f"quantizer.quantizers.{index}.in_proj", level.in_proj),
                         (f"quantizer.quantizers.{index}.out_proj", level.out_proj)]
    for name, convolution in convolutions:
        if not _weight_normed_1x1(convolution):
            return f"{name} is not a weight-normalised 1x1 convolution"
        if convolution.padding_mode != "zeros":
            return f"{name} has padding_mode {convolution.padding_mode!r}, not 'zeros'"
    return None


def guard_failure(codec: nn.Module) -> str | None:
    """Why the fast path must not be installed on ``codec``: the first check that fails, or ``None``.

    The checks, in order: the class is ``MossAudioTokenizerModel``; its source file has the sha256
    :data:`MOSS_SOURCE_SHA256`; every Transformer stack of the encoder and the decoder has the layout this
    module reproduces (:func:`_stack_failure`); so does the quantizer (:func:`_quantizer_failure`).

    Args:
        codec: The loaded codec model.
    Returns:
        A short reason naming the failed check, or ``None`` when every check holds.
    """
    if type(codec).__name__ != _MODEL:
        return f"the codec is a {type(codec).__name__}, not a {_MODEL}"
    try:
        path = inspect.getsourcefile(type(codec))
    except TypeError:
        path = None
    if path is None:
        return "the codec has no source file whose sha256 could be checked"
    try:
        with open(path, "rb") as source:
            digest = hashlib.sha256(source.read()).hexdigest()
    except OSError as error:
        return f"the codec's source file cannot be read, so its sha256 could not be checked ({error})"
    if digest != MOSS_SOURCE_SHA256:
        return f"the codec's source file has sha256 {digest}, not {MOSS_SOURCE_SHA256}"
    for name, stack in _stacks(codec):
        reason = _stack_failure(name, stack)
        if reason is not None:
            return reason
    return _quantizer_failure(codec.quantizer)


def install(codec: nn.Module) -> FastPath | None:
    """Install the fast path on a loaded codec, if every check of :func:`guard_failure` holds.

    The ``forward`` of each Transformer stack of the codec's encoder and decoder, of each of its layers and
    of their attention modules, is replaced, on that object, by the fast path, and so are the quantizer's
    ``forward`` and ``decode_codes``, on the quantizer object. Called again on the same codec, it returns what
    the first call returned and changes nothing. Call it from one thread at a time, while no other thread
    runs the codec.

    Args:
        codec: The loaded codec model, or any other object the processor accepts as a codec.
    Returns:
        The installed :class:`FastPath`, or ``None`` when nothing was installed: ``codec`` is not a
        ``MossAudioTokenizerModel`` (logged at DEBUG), or a check failed (one WARNING naming it, logged by
        the first call).
    Raises:
        ValueError: ``_MASK_VARIANT`` is not ``"auto"``, ``"float"`` or ``"bool"``.
    """
    if type(codec).__name__ != _MODEL:
        logger.debug("codec_fast_path=True: the codec is a %s; it runs its own code.", type(codec).__name__)
        return None
    if _INSTALLED in vars(codec):
        installed: FastPath | None = vars(codec)[_INSTALLED]
        return installed
    mask = _mask_variant()
    reason = guard_failure(codec)
    if reason is not None:
        logger.warning("codec_fast_path=True: running the codec's own code, because %s.", reason)
        setattr(codec, _INSTALLED, None)
        return None
    fast = FastPath(mask)
    stacks = _stacks(codec)
    for _, stack in stacks:
        owner = _StackForward(stack, fast)
        stack.forward = owner
        for layer in stack.layers:
            layer.forward = _LayerForward(layer, fast)
            layer.self_attn.forward = _AttentionForward(layer.self_attn, owner)
    quantizer: Any = codec.quantizer
    quantizer.forward = _QuantizerForward(quantizer, fast)
    quantizer.decode_codes = _QuantizerDecodeCodes(quantizer, fast)
    setattr(codec, _INSTALLED, fast)
    logger.debug(
        "codec_fast_path=True: %d Transformer stacks, their layers and attention, and the quantizer run the "
        "fast path, %s mask.",
        len(stacks), mask,
    )
    return fast


def _streaming(stack: Any) -> bool:
    """Whether the stack, one of its layers or their attention holds a streaming state."""
    if stack._streaming_state is not None:
        return True
    return any(
        layer._streaming_state is not None or layer.self_attn._streaming_state is not None
        for layer in stack.layers
    )


def _on_cuda_float32(*tensors: torch.Tensor) -> bool:
    """Whether every tensor is a float32 tensor on a CUDA device, the only tensors the codec operators of the
    kernel build take (:attr:`FastPath.ops`)."""
    return all(t.is_cuda and t.dtype == torch.float32 for t in tensors)


def _on_validated_gpu(t: torch.Tensor) -> bool:
    """Whether the GPU ``t`` is on has the compute capability of the validated stack
    (``hourglass_kernels_loader.VALIDATED_STACK``, which the loader also requires of the model's GPU), the
    only one the kernel build has machine code for. Read from the device at its first call and kept, so later
    calls only look it up."""
    ok = _VALIDATED_DEVICES.get(t.device)
    if ok is None:
        major, minor = torch.cuda.get_device_capability(t.device)
        ok = _VALIDATED_DEVICES[t.device] = f"sm_{major}{minor}" == VALIDATED_STACK["device"]
    return ok


def _hooked(module: nn.Module) -> bool:
    """Whether ``nn.Module.__call__`` would run hooks for ``module``: forward hooks, forward pre-hooks or
    backward hooks of its own, or registered for every module (the registries its ``_call_impl`` checks
    before it calls ``forward`` directly; the with-kwargs and always-called hooks are entries of these)."""
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
        or module._backward_pre_hooks or _torch_module._global_forward_hooks
        or _torch_module._global_forward_pre_hooks or _torch_module._global_backward_hooks
        or _torch_module._global_backward_pre_hooks
    )


class _StackCall:
    """The values every attention module of one stack call shares, made by :func:`_stack_values`.

    Attributes:
        shape: The batch size and the length of the call's input, (B, T).
        offset: The attention's position offset without a streaming state. Shape: (B,)
        rotr: Cosines of the rotation angles. Shape: (B, 1, T, D/2)
        roti: Sines of the rotation angles. Shape: (B, 1, T, D/2)
        bias: The causal window mask. Shape: (B, 1, T, T)
        float_mask: The float mask made from ``bias`` by the first attention that needs it, or ``None``.
    """

    def __init__(
        self, shape: tuple[int, int], offset: torch.Tensor, rotr: torch.Tensor, roti: torch.Tensor,
        bias: torch.Tensor,
    ) -> None:
        self.shape = shape
        self.offset = offset
        self.rotr = rotr
        self.roti = roti
        self.bias = bias
        self.float_mask: torch.Tensor | None = None


class _StackForward:
    """The ``forward`` installed on one Transformer stack: the fast path, or the stack's own forward.

    The fast path makes the values its layers' attention shares (:func:`_stack_values`), keeps them in
    :attr:`call` for the duration of the call, and calls every layer as a module, as the codec's own stack
    forward does. An object rather than a closure, so that a deep copy of the codec runs its own stacks; a
    copy gets a context variable of its own.
    """

    def __init__(self, stack: nn.Module, fast: FastPath) -> None:
        self.stack = stack
        self.fast = fast
        self.call: contextvars.ContextVar[_StackCall | None] = contextvars.ContextVar(_CALL, default=None)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(vars(self))
        del state["call"]  # a context variable cannot be copied
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        vars(self).update(state)
        self.call = contextvars.ContextVar(_CALL, default=None)

    def __call__(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        stack: Any = self.stack
        if args or kwargs or not self.fast.enabled or _streaming(stack):
            out: torch.Tensor = type(stack).forward(stack, x, *args, **kwargs)
            return out
        token = self.call.set(_stack_values(stack, x))
        try:
            for layer in stack.layers:
                x = layer(x)
        finally:
            self.call.reset(token)
        return x


class _AttentionForward:
    """The ``forward`` installed on the attention module of one layer: the fast path, or its own forward.

    Inside a fast-path call of its stack it reads the stack's values from :attr:`_StackForward.call`; called
    in any other way, with an input whose batch size and length differ from the stack call's, or with a
    streaming state, it runs the attention's own forward. An object rather than a closure, so that a deep copy
    of the codec runs its own attention with its own stack's values.
    """

    def __init__(self, attention: nn.Module, owner: _StackForward) -> None:
        self.attention = attention
        self.owner = owner

    def __call__(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        attention: Any = self.attention
        call = self.owner.call.get()
        if call is None or attention._streaming_state is not None or tuple(query.shape[:2]) != call.shape:
            out: torch.Tensor = type(attention).forward(attention, query, key, value)
            return out
        return _attend(attention, call, query, self.owner.fast)


class _LayerForward:
    """The ``forward`` installed on one layer: its own forward, or, with the codec operators attached, the
    same computation with its residual adds run by ``scale_residual`` where it applies (:func:`_residual`).

    The codec's layer forward without a streaming state is ``_sa_block`` then ``_ff_block``; it is repeated
    here with the layer's own modules, called as modules, in the same order. It runs only while
    :attr:`FastPath.ops` is set, the fast path is on and no gradients are recorded (the operators have no
    gradient formula), for a call that passes only a float32 input on a GPU of compute capability 9.0
    (:func:`_on_validated_gpu`) to a layer without a streaming state; otherwise the layer's own forward runs.
    An object rather than a closure, so that a deep copy of the codec runs its own layers.
    """

    def __init__(self, layer: nn.Module, fast: FastPath) -> None:
        self.layer = layer
        self.fast = fast

    def __call__(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        layer: Any = self.layer
        ops = self.fast.ops
        if (
            args or kwargs or ops is None or not self.fast.enabled or torch.is_grad_enabled()
            or layer._streaming_state is not None or not _on_cuda_float32(x) or not _on_validated_gpu(x)
        ):
            out: torch.Tensor = type(layer).forward(layer, x, *args, **kwargs)
            return out
        # _sa_block
        x_orig = x
        x = layer.norm1(x)
        update = layer.self_attn(x, x, x)
        x = _residual(ops, layer.layer_scale_1, x_orig, update)
        # _ff_block (no gating module: the guard checks it)
        x_orig = x
        x = layer.norm2(x)
        update = layer.linear2(layer.activation(layer.linear1(x)))
        return _residual(ops, layer.layer_scale_2, x_orig, update)


def _residual(ops: Any, layer_scale: Any, x_orig: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
    """A layer's residual add, ``x_orig.to(update) + layer_scale(update)``: by ``ops.scale_residual`` where it
    applies, otherwise as the codec computes it.

    The operator takes contiguous float32 CUDA tensors of one shape and returns a contiguous sum, the layout
    PyTorch gives the sum of two such tensors. It is not used when the layer scale has hooks (the layer scale
    is then called as a module). Where the residual stream is not contiguous, such as one that keeps the
    layout of a transposed input through a stack, the codec's own expression runs, and the sum keeps the
    codec's layout.

    Args:
        ops: The kernel module with ``scale_residual``.
        layer_scale: The layer's ``MossAudioTokenizerLayerScale`` (channel last).
        x_orig: The layer's residual stream. Shape: (B, T, C)
        update: The update to add. Shape: (B, T, C)
    Returns:
        The sum. Shape: (B, T, C)
    """
    scale = layer_scale.scale  # (C,)
    if (
        not _hooked(layer_scale)
        and _on_cuda_float32(x_orig, update, scale)
        and x_orig.shape == update.shape
        and scale.shape == x_orig.shape[-1:]
        and x_orig.device == update.device == scale.device
        and x_orig.is_contiguous() and update.is_contiguous() and scale.is_contiguous()
    ):
        out: torch.Tensor = ops.scale_residual(x_orig, scale, update)
        return out
    return x_orig.to(update) + layer_scale(update)


def _rotate(
    q: torch.Tensor, k: torch.Tensor, rotr: torch.Tensor, roti: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rotation of ``apply_rope`` (heads before time), with the stack's tables.

    Args:
        q: Queries. Shape: (B, H, T, D)
        k: Keys. Shape: (B, H, T, D)
        rotr: Cosines of the rotation angles. Shape: (B, 1, T, D/2)
        roti: Sines of the rotation angles. Shape: (B, 1, T, D/2)
    Returns:
        The rotated queries and keys, contiguous. Shape: (B, H, T, D) each
    """
    D = q.shape[-1]
    dims = q.shape[:-1]
    q = q.view(*dims, D // 2, 2)
    k = k.view(*dims, D // 2, 2)
    qr, qi = q[..., 0].float(), q[..., 1].float()
    kr, ki = k[..., 0].float(), k[..., 1].float()
    qor = qr * rotr - qi * roti
    qoi = qr * roti + qi * rotr
    kor = kr * rotr - ki * roti
    koi = kr * roti + ki * rotr
    dtype = q.dtype
    qo = torch.stack([qor.to(dtype), qoi.to(dtype)], dim=-1)
    ko = torch.stack([kor.to(dtype), koi.to(dtype)], dim=-1)
    return qo.view(*dims, D), ko.view(*dims, D)


def _stack_values(stack: Any, x: torch.Tensor) -> _StackCall:
    """The values every attention module of a stack call shares, as each attention would make them.

    Args:
        stack: A Transformer stack that passed the guard.
        x: The stack's input. Shape: (B, T, C)
    Returns:
        The zero offset, the rotary tables and the causal window mask of the call.
    """
    B, T, _ = x.shape
    device = x.device
    first = stack.layers[0].self_attn
    # The attention's position offset without a streaming state.
    offset = torch.zeros(B, device=device, dtype=torch.long)  # (B,)
    # The rotary tables, as apply_rope builds them.
    D = first.embed_dim // first.num_heads
    ds = torch.arange(D // 2, device=device, dtype=torch.float32)  # (D/2,)
    freqs = torch.exp(ds * (-math.log(first.rope.max_period) * 2 / D))
    ts = offset.float().view(-1, 1) + torch.arange(T, device=device, dtype=torch.float32)  # (B, T)
    ts = ts.view(B, 1, -1, 1)
    rotr = torch.cos(freqs * ts)  # (B, 1, T, D/2)
    roti = torch.sin(freqs * ts)
    # The causal window mask, from the key positions KVCacheResult.from_kv gives.
    pos_k = torch.arange(T, device=device, dtype=torch.long).expand(B, -1)[:, None]  # (B, 1, T)
    pos_q = offset.view(-1, 1, 1) + torch.arange(T, device=device, dtype=torch.long).view(-1, 1)  # (B, T, 1)
    delta = pos_q - pos_k  # (B, T, T)
    bias = (pos_k >= 0) & (delta >= 0)
    bias = bias & (delta < first.context)
    bias = bias[:, None]  # (B, 1, T, T)
    return _StackCall((B, T), offset, rotr, roti, bias)


def _attend(attention: Any, call: _StackCall, query: torch.Tensor, fast: FastPath) -> torch.Tensor:
    """The attention's forward without a streaming state, with its stack call's values.

    The rotation runs as the rotary embedding module when it has hooks, by ``rope_interleaved`` when the
    codec operators are attached, no gradients are recorded and the queries and keys are float32 tensors with
    a contiguous last dimension on a GPU of compute capability 9.0 (:func:`_on_validated_gpu`), and otherwise
    as :func:`_rotate`; all three give contiguous queries and keys.

    Args:
        attention: The attention module of a layer that passed the guard.
        call: The values of the stack call it runs in.
        query: The layer's normalised input. Shape: (B, T, C)
        fast: The codec's fast path: its mask (``"float"`` or ``"bool"``, the mask handed to
            ``scaled_dot_product_attention``; the boolean one on a device other than the CPU or a CUDA GPU)
            and its codec operators.
    Returns:
        The attention's output. Shape: (B, T, C)
    """
    B, T = query.shape[:2]
    projected = attention.in_projs[0](query)
    dim_per_head = attention.embed_dim // attention.num_heads
    projected = projected.reshape(B, T, 3, attention.num_heads, dim_per_head).permute(2, 0, 3, 1, 4)
    q, k, v = projected[0], projected[1], projected[2]  # (B, H, T, D) each
    ops = fast.ops
    if _hooked(attention.rope):
        q, k = attention.rope(q, k, call.offset, time_before_heads=False)
    elif (
        ops is not None and not torch.is_grad_enabled() and _on_cuda_float32(q, k, call.rotr, call.roti)
        and _on_validated_gpu(q) and q.stride(-1) == 1 and k.stride(-1) == 1
    ):
        q, k = ops.rope_interleaved(q, k, call.rotr, call.roti)
    else:
        q, k = _rotate(q, k, call.rotr, call.roti)
    if fast.mask == "float" and _float_mask_device(q.device):
        if call.float_mask is None or call.float_mask.dtype != q.dtype:
            float_mask = torch.zeros(call.bias.shape, dtype=q.dtype, device=q.device)
            call.float_mask = float_mask.masked_fill(~call.bias, float("-inf"))
        attn_mask = call.float_mask
    else:
        attn_mask = call.bias
    x = F.scaled_dot_product_attention(q, k, v, attn_mask, dropout_p=0.0)  # (B, H, T, D)
    x = x.transpose(1, 2).reshape(B, T, attention.embed_dim)
    x = attention.out_projs[0](x)
    return x


class _QuantizerForward:
    """The ``forward`` installed on the quantizer: the fast path, or the quantizer's own forward.

    An object rather than a closure, so that a deep copy of the codec runs its own quantizer.
    """

    def __init__(self, quantizer: nn.Module, fast: FastPath) -> None:
        self.quantizer = quantizer
        self.fast = fast

    def __call__(
        self, z: torch.Tensor, input_length: torch.Tensor, n_quantizers: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        quantizer: Any = self.quantizer
        if not self.fast.enabled:
            out: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            out = type(quantizer).forward(quantizer, z, input_length, n_quantizers)
            return out
        return _quantize(quantizer, self.fast, z, input_length, n_quantizers)


class _QuantizerDecodeCodes:
    """The ``decode_codes`` installed on the quantizer: the fast path, or the quantizer's own method.

    The quantizer's own method also runs while gradients are recorded: its values are kept without a graph.
    An object rather than a closure, so that a deep copy of the codec runs its own quantizer.
    """

    def __init__(self, quantizer: nn.Module, fast: FastPath) -> None:
        self.quantizer = quantizer
        self.fast = fast

    def __call__(self, codes: torch.Tensor) -> torch.Tensor:
        quantizer: Any = self.quantizer
        if not self.fast.enabled or torch.is_grad_enabled():
            out: torch.Tensor = type(quantizer).decode_codes(quantizer, codes)
            return out
        return _decode_codes(quantizer, self.fast, codes)


def _values(fast: FastPath, quantizer: Any) -> dict[tuple[str, int], torch.Tensor]:
    """The quantizer's values kept on the device of its weights, filled by :func:`_weight` and
    :func:`_codebook`."""
    device = quantizer.output_proj.parametrizations["weight"].original1.device
    return fast._constants.setdefault(device, {})


def _weight(values: dict[tuple[str, int], torch.Tensor], key: tuple[str, int], conv: Any) -> torch.Tensor:
    """The weight of a weight-normalised convolution, computed by its parametrisation at the first call."""
    weight = values.get(key)
    if weight is None:
        with torch.no_grad():
            weight = values[key] = conv.weight
    return weight


def _codebook(
    values: dict[tuple[str, int], torch.Tensor], index: int, level: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """A level's L2-normalised codebook and its squared norms, as ``decode_latents`` computes them, at the
    first call.

    Returns:
        The normalised codebook (K, D), and its squared norms (1, K).
    """
    if ("codebook", index) not in values:
        with torch.no_grad():
            codebook = F.normalize(level.codebook.weight.float())
            values["codebook_norms", index] = codebook.pow(2).sum(1, keepdim=True).t()
            values["codebook", index] = codebook
    return values["codebook", index], values["codebook_norms", index]


def _conv(conv: Any, weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``nn.Conv1d.forward`` of a convolution that pads with zeros, with its weight given."""
    return F.conv1d(x, weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)


def _project(
    values: dict[tuple[str, int], torch.Tensor], key: tuple[str, int], conv: Any, x: torch.Tensor
) -> torch.Tensor:
    """One of the quantizer's weight-normalised 1x1 convolutions applied to ``x``: called as a module, which
    computes its weight, when hooks would run for it or for the parametrisation of its weight; otherwise
    :func:`_conv` with the kept weight."""
    chain = conv.parametrizations["weight"]
    if _hooked(conv) or _hooked(chain) or any(_hooked(p) for p in chain):
        out: torch.Tensor = conv(x)
        return out
    return _conv(conv, _weight(values, key, conv), x)


def _level(
    level: Any, values: dict[tuple[str, int], torch.Tensor], index: int, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``MossAudioTokenizerLFQ.forward`` with ``decode_latents`` written out, with the level's kept values.

    Args:
        level: The quantizer's level ``index``.
        values: The quantizer's kept values on the device of its weights.
        index: The level's index.
        z: The masked residual. Shape: (B, D, T)
    Returns:
        The level's quantized output (B, D, T) and its codes (B, T).
    """
    z = z.float()
    z_e = _project(values, ("in_proj", index), level.in_proj, z).float()  # (B, d, T)
    # decode_latents
    encodings = z_e.transpose(1, 2).reshape(-1, z_e.shape[1]).float()  # (B * T, d)
    codebook, norms = _codebook(values, index, level)
    encodings = F.normalize(encodings)
    dist = encodings.pow(2).sum(1, keepdim=True) - 2 * encodings @ codebook.t() + norms  # (B * T, K)
    indices = (-dist).max(1)[1]
    indices = indices.reshape(z_e.size(0), -1)  # (B, T)
    z_q = F.embedding(indices, level.codebook.weight).transpose(1, 2).float()  # (B, d, T)
    # The rest of forward.
    z_q = (z_e + (z_q - z_e).detach()).float()
    z_q = _project(values, ("out_proj", index), level.out_proj, z_q).float()
    return z_q, indices


@torch.no_grad()
def _quantize(
    quantizer: Any, fast: FastPath, z: torch.Tensor, input_length: torch.Tensor, n_quantizers: int | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``MossAudioTokenizerResidualLFQ.forward``, with the quantizer's values kept per device.

    Args:
        quantizer: A quantizer that passed the guard.
        fast: The codec's fast path, which keeps the values.
        z: Encoder output. Shape: (B, C, T)
        input_length: Valid frames of each row. Shape: (B,)
        n_quantizers: Levels to use; ``None`` or 0 for all.
    Returns:
        The quantized output (B, C', T), the codes (Q, B, T), and ``input_length``.
    """
    values = _values(fast, quantizer)
    z = _project(values, ("input_proj", 0), quantizer.input_proj, z).float()
    batch_size, _, max_time = z.shape
    mask = torch.arange(max_time, device=z.device).expand(batch_size, max_time) < input_length.unsqueeze(1)

    quantized_out = torch.zeros_like(z, dtype=torch.float32)
    residual = z.clone().float()
    all_indices = []

    n_quantizers = n_quantizers or quantizer.num_quantizers
    for i, level in enumerate(quantizer.quantizers):
        if i >= n_quantizers:
            break

        masked_residual = residual * mask.unsqueeze(1)
        if _hooked(level):
            z_q_i, indices_i, _ = level(masked_residual)
        else:
            z_q_i, indices_i = _level(level, values, i, masked_residual)

        update_mask = mask.unsqueeze(1)
        quantized_out = quantized_out + z_q_i * update_mask
        residual = residual - z_q_i * update_mask
        all_indices.append(indices_i)

    codes = (
        torch.stack(all_indices)
        if all_indices
        else torch.empty(0, batch_size, max_time, device=z.device, dtype=torch.long)
    )
    quantized_out = _project(values, ("output_proj", 0), quantizer.output_proj, quantized_out)
    return quantized_out, codes, input_length


def _decode_codes(quantizer: Any, fast: FastPath, codes: torch.Tensor) -> torch.Tensor:
    """``MossAudioTokenizerResidualLFQ.decode_codes`` with each level's ``decode_code``, with the quantizer's
    values kept per device.

    Args:
        quantizer: A quantizer that passed the guard.
        fast: The codec's fast path, which keeps the values.
        codes: Codes. Shape: (Q, B, T)
    Returns:
        The quantizer's output for the decoder. Shape: (B, C', T)
    """
    values = _values(fast, quantizer)
    nq, B, T = codes.shape
    emb = torch.zeros(B, quantizer.rvq_dim, T, device=codes.device, dtype=torch.float32)
    for i, level in enumerate(quantizer.quantizers):
        if i >= nq:
            break
        z_q = F.embedding(codes[i], level.codebook.weight).transpose(1, 2).float()  # (B, d, T)
        z_q = _project(values, ("out_proj", i), level.out_proj, z_q).float()
        emb += z_q.float()
    emb = _project(values, ("output_proj", 0), quantizer.output_proj, emb)
    return emb
