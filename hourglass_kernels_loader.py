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
"""Optional CUDA kernels for text-to-speech decoding: ``generate_codes(..., use_kernels=True)``.

The kernels ship in the model repository, in the folder ``hourglass-kernels/`` (:data:`KERNEL_DIR`): a build
made ahead of time with kernel-builder, loaded with the ``kernels`` package (``kernels>=0.19.1``, which needs
``huggingface-hub>=1.32``). ``use_kernels=True`` loads that build, which is compiled native code, and runs it
in this process. For a model loaded from a local folder, the build is read from that folder. For a model
loaded from the Hub, only the build's files are downloaded, at the commit the model was loaded from, into the
default Hugging Face cache (``HF_HOME`` / ``HF_HUB_CACHE``); a ``cache_dir=`` or ``token=`` given to
``from_pretrained`` is not used for this download, and with ``HF_HUB_OFFLINE=1`` the files must already be in
that cache. The kernels stand in for the RMS norms (alone, and together with the residual add after
attention), the gated activation of the feed-forward layers, the rotary embedding and the greedy token choice
of each decoding call. Matrix products, attention, the convolution modules and the rest stay in PyTorch.
``generate_speech(..., use_kernels=True)`` also hands two operators of the same build, when it has them
(:data:`CODEC_KERNEL_OPS`, :func:`load_codec_kernel_ops`), to the processor's audio codec for the call: the
rotation of the codec's rotary embedding and its residual adds after a layer scale (see
``hourglass_codec_launches``).

The kernels are designed to return the same bits as the PyTorch operations they stand in for, but only on the
stack they were written against: PyTorch 2.11 built for CUDA 12.8, on a GPU of compute capability 9.0, with
the build compiled by nvcc 12.8.93 without fast math. The first three are checked here at run time. The
compiler is a property of the build, so the build is pinned instead: a compiled file whose sha256 is not
``config.kernels_sha256`` is not loaded. ``hourglass-kernels/BUILD.md`` records the compiler and the
comparisons with PyTorch.

So ``use_kernels=True`` runs the kernels only when all of these hold: a build is pinned; the model is in eval
mode, wholly on one CUDA device of capability 9.0, with float32 or bfloat16 tensors; no CUDA autocast region
is active around the call (the operators have no autocast rule, so inside one they would see inputs that
PyTorch's own operations would have cast); the running PyTorch is 2.11 built for CUDA 12.8; the ``kernels``
package is installed; the model's ``hourglass-kernels/`` folder holds the build for this stack, the sha256 of
its compiled file is the pinned one, and it loads and has every operator. Otherwise the call runs in PyTorch
and logs one warning saying why; when the kernels are used, one info line says so once they are attached. If
finding or loading the kernels raises an ``Exception``, the call also runs in PyTorch, with a warning naming
it.

``save_pretrained`` does not copy ``hourglass-kernels/``, so a model saved with it runs in PyTorch with
``use_kernels=True`` until the folder is copied next to its files. The same holds for a model loaded from a
Hub commit that has no such folder, and for a model loaded from the Hub whose configuration records no commit.

While a call runs with the kernels, the operators are attached to the model object and its layers, and
removed again when the call returns or fails. Run one decode at a time per model object: this is not
thread-safe. While one call has them attached, any other decode or transcription on the same model object runs
them as well, even one asked to run without them, and a second ``use_kernels=True`` call is refused.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .configuration_hourglass import KERNELS_SHA256_UNPINNED
from .hourglass_layers import DLLMBlock, RMSNorm, SelfAttention, SwiGLUMLP
from .hourglass_sampler import _KERNELS_ATTR

__all__ = [
    "CODEC_KERNEL_OPS", "KERNEL_DIR", "KERNEL_OPS", "KERNEL_SO", "KERNEL_VARIANT", "VALIDATED_STACK",
    "check_use_kernels", "kernel_scope", "load_codec_kernel_ops", "load_kernel_ops",
]

logger = logging.getLogger(__name__)

# The folder of the model repository that holds the kernels; in it, the build for the validated stack is
# build/<KERNEL_VARIANT>/, and KERNEL_SO is its compiled file, whose sha256 config.kernels_sha256 pins.
KERNEL_DIR = "hourglass-kernels"
KERNEL_VARIANT = "torch211-cu128-x86_64-linux"
KERNEL_SO = "_hourglass_kernels_cuda_40d2387.abi3.so"
# The stack the kernels were checked on, in the terms the running process can report: the PyTorch release,
# the CUDA release it was built for, and the GPU's compute capability.
VALIDATED_STACK = {"torch": "2.11.0", "torch CUDA": "12.8", "device": "sm_90"}
# The operators the kernel module provides, as the layers and the sampler call them.
KERNEL_OPS = ("rms_norm", "residual_rms_norm", "swiglu", "rotary", "choice")
# The codec's operators, which a build may lack: the processor's codec runs without them then.
CODEC_KERNEL_OPS = ("rope_interleaved", "scale_residual")
# Modules that call the operators while they are attached; the model itself holds them for the token choice.
_KERNEL_LAYERS = (RMSNorm, SwiGLUMLP, SelfAttention, DLLMBlock)
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_BUILD = f"{KERNEL_DIR}/build/{KERNEL_VARIANT}/{KERNEL_SO}"


def check_use_kernels(use_kernels: Any) -> None:
    """Refuse a ``use_kernels`` that is not a bool, before any work is done.

    Raises:
        TypeError: ``use_kernels`` is not ``True`` or ``False``.
    """
    if not isinstance(use_kernels, bool):
        raise TypeError(f"use_kernels must be True or False, got {type(use_kernels).__name__}")


def kernel_scope(model: nn.Module, use_kernels: bool) -> contextlib.AbstractContextManager[Any]:
    """The context one decoding call runs in: the kernels attached if requested and usable, otherwise nothing.

    The decision is made here (:func:`load_kernel_ops`) and logged once: a fallback at WARNING here, the use
    of the kernels at INFO when entering the context has attached them. With ``use_kernels`` False nothing is
    looked up or logged.

    Args:
        model: The HourGlass model.
        use_kernels: Whether the caller asked for the kernels.
    Returns:
        A context manager; entering it attaches the operators, leaving it removes them.
    """
    if not use_kernels:
        return contextlib.nullcontext()
    config: Any = model.config  # an HourGlassConfig
    sha256 = config.kernels_sha256
    ops = load_kernel_ops(model, sha256)
    return contextlib.nullcontext() if ops is None else _attached(model, ops, sha256)


def load_kernel_ops(model: nn.Module, sha256: Any) -> Any:
    """The kernel operators if they can run for ``model`` here, else ``None`` and one warning saying why.

    Every check that needs no network comes first; only then is the build found (downloaded, for a model
    loaded from the Hub), the sha256 of its compiled file compared with ``sha256``, and the build loaded with
    the ``kernels`` package. If this raises an ``Exception``, the call runs in PyTorch and the warning
    names it.
    Success is not logged here but when the operators are attached (:func:`kernel_scope`), so that a call
    refused at that point logs nothing.

    Args:
        model: The HourGlass model.
        sha256: The sha256 the build's compiled file must have (``config.kernels_sha256``).
    Returns:
        The kernel module, whose functions are named as in :data:`KERNEL_OPS`, or ``None``.
    """
    try:
        ops, reason = _load(model, sha256)
    except Exception as error:  # an Exception from _load: PyTorch runs, and the warning names it
        ops, reason = None, f"loading them failed: {type(error).__name__}: {error}"
    if ops is None:
        logger.warning("use_kernels=True: running PyTorch, because %s.", " ".join(reason.split()))
    return ops


def load_codec_kernel_ops(model: nn.Module) -> Any | None:
    """The kernel module for the codec, if it can run for ``model`` here and has the codec's operators.

    The build is found, checked and loaded as for the model (:func:`load_kernel_ops`, with
    ``config.kernels_sha256``), and must also have every operator of :data:`CODEC_KERNEL_OPS`. A build
    without them still serves the model, and the codec then runs without them. Nothing is logged above
    DEBUG: each decoding call of the model logs the kernel decision itself (:func:`kernel_scope`). If finding
    or loading the build raises an ``Exception``, this returns ``None``.

    Args:
        model: The HourGlass model.
    Returns:
        The kernel module, whose functions are named as in :data:`CODEC_KERNEL_OPS`, or ``None``.
    """
    config: Any = model.config  # an HourGlassConfig
    try:
        ops, reason = _load(model, config.kernels_sha256)
    except Exception as error:  # an Exception from _load: the codec runs without the operators
        ops, reason = None, f"loading them failed: {type(error).__name__}: {error}"
    if ops is not None:
        missing = [name for name in CODEC_KERNEL_OPS if not callable(getattr(ops, name, None))]
        if missing:
            ops, reason = None, f"the kernel module in {KERNEL_DIR} lacks {', '.join(missing)}"
    if ops is None:
        why = " ".join(reason.split())
        logger.debug("use_kernels=True: the codec runs without its CUDA kernels, because %s.", why)
    return ops


def _load(model: nn.Module, sha256: Any) -> tuple[Any, str]:
    """``(ops, "")`` when the kernels load, else ``(None, reason)``."""
    reason = _refusal(model, sha256)
    if reason:
        return None, reason
    kernels = _import_kernels()
    if kernels is None:
        return None, "the kernels package is not installed (pip install 'kernels>=0.19.1')"
    kernel_dir, reason = _kernel_dir(model)
    if kernel_dir is None:
        return None, reason
    found = hashlib.sha256((kernel_dir / "build" / KERNEL_VARIANT / KERNEL_SO).read_bytes()).hexdigest()
    if found != sha256:
        return None, f"{_BUILD} has sha256 {found}, but config.kernels_sha256 pins {sha256}"
    ops = kernels.get_local_kernel(kernel_dir, check_arch=True)
    missing = [name for name in KERNEL_OPS if not callable(getattr(ops, name, None))]
    if missing:
        return None, f"the kernel module in {KERNEL_DIR} lacks {', '.join(missing)}"
    return ops, ""


def _refusal(model: nn.Module, sha256: Any) -> str:
    """Why the kernels cannot run, from local checks only; an empty string when every local check passes."""
    if sha256 == KERNELS_SHA256_UNPINNED:
        return "no kernel build is pinned yet (config.kernels_sha256)"
    if not isinstance(sha256, str) or _SHA256.fullmatch(sha256) is None:
        return f"config.kernels_sha256 {sha256!r} is not a 64-hex sha256"
    if any(module.training for module in model.modules()):
        return "the model is in training mode; call model.eval() first"
    if torch.is_autocast_enabled("cuda"):
        return "CUDA autocast is enabled around this call, and the kernels have no autocast rule"
    found = _found_stack(model)
    wrong = [name for name, value in found.items() if value != VALIDATED_STACK[name]]
    if wrong:
        validated = ", ".join(f"{name} {value}" for name, value in VALIDATED_STACK.items())
        differs = ", ".join(f"{name} {found[name]}" for name in wrong)
        return f"the kernels are checked only on {validated}; found {differs}"
    tensors = itertools.chain(model.parameters(), model.buffers())
    dtypes = {str(t.dtype) for t in tensors if t.is_floating_point()}
    other = sorted(dtypes - {str(torch.float32), str(torch.bfloat16)})
    if other:
        return f"the model holds {', '.join(other)} tensors; the kernels take float32 and bfloat16"
    return ""


def _kernel_dir(model: nn.Module) -> tuple[Path | None, str]:
    """The model's :data:`KERNEL_DIR` folder holding the build for this stack, else ``(None, reason)``.

    A model loaded from a local folder (``config.name_or_path``) has it read from that folder. For a model
    loaded from the Hub, only the build's files are downloaded, at the commit the model was loaded from
    (``config._commit_hash``), never at a branch, which could have moved since.
    """
    config: Any = model.config  # an HourGlassConfig
    name = config.name_or_path
    if not name:
        return None, (
            "config.name_or_path is empty (the model was not loaded with from_pretrained), so there is no "
            f"model folder to read {KERNEL_DIR}/ from"
        )
    if Path(name).is_dir():
        root, source = Path(name), name
        why = f"save_pretrained does not copy the {KERNEL_DIR} folder"
    else:
        commit = config._commit_hash
        if not isinstance(commit, str) or _COMMIT.fullmatch(commit) is None:
            return None, (
                f"{name} was loaded without a commit hash (config._commit_hash is {commit!r}), so "
                f"{KERNEL_DIR}/ cannot be downloaded at the model's own commit"
            )
        from huggingface_hub import snapshot_download

        pattern = f"{KERNEL_DIR}/build/{KERNEL_VARIANT}/*"
        root = Path(snapshot_download(repo_id=name, revision=commit, allow_patterns=[pattern]))
        source = f"{name} at {commit}"
        # Offline, the download may return the cached snapshot of that commit without the build in it.
        why = (
            f"save_pretrained does not copy the {KERNEL_DIR} folder; or, offline, the build may not be in "
            "the Hugging Face cache"
        )
    if not (root / _BUILD).is_file():
        return None, f"{source} has no {_BUILD} ({why})"
    return root / KERNEL_DIR, ""


def _found_stack(model: nn.Module) -> dict[str, str]:
    """The running stack in :data:`VALIDATED_STACK`'s terms.

    ``device`` is the compute capability (``sm_XY``) of the model's GPU when the model is wholly on one CUDA
    device, and otherwise the devices it is on.
    """
    devices = {t.device for t in itertools.chain(model.parameters(), model.buffers())}
    if len(devices) == 1 and next(iter(devices)).type == "cuda":
        major, minor = torch.cuda.get_device_capability(next(iter(devices)))
        placement = f"sm_{major}{minor}"
    else:
        placement = " and ".join(sorted(str(d) for d in devices)) or "no tensors"
    return {
        "torch": str(torch.__version__).split("+")[0],
        "torch CUDA": str(torch.version.cuda),
        "device": placement,
    }


def _import_kernels() -> Any:
    """The ``kernels`` package, or ``None`` when it is not installed; imported only when asked for."""
    try:
        import kernels
    except ImportError:
        return None
    return kernels


@contextlib.contextmanager
def _attached(model: nn.Module, ops: Any, sha256: str) -> Iterator[None]:
    """Attach ``ops`` to the model and its kernel-calling layers for the block, and remove them afterwards.

    The use of the kernels is logged at INFO once they are attached, never for a refused attachment.

    Raises:
        RuntimeError: Kernel operators are attached to this model already (another decode is running on it).
    """
    holders = [model, *(m for m in model.modules() if isinstance(m, _KERNEL_LAYERS))]
    if any(_KERNELS_ATTR in vars(m) for m in holders):
        raise RuntimeError("CUDA kernels are already attached to this model; run one decode at a time on it")
    try:
        for module in holders:
            # Set plainly, past nn.Module's registration of submodules, parameters and buffers.
            object.__setattr__(module, _KERNELS_ATTR, ops)
        logger.info("use_kernels=True: running the CUDA kernels of %s/ (sha256 %s).", KERNEL_DIR, sha256[:12])
        yield
    finally:
        for module in holders:
            vars(module).pop(_KERNELS_ATTR, None)
