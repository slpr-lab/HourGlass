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
"""An optional CUDA-graph runtime for text-to-speech decoding: ``generate_codes(..., runtime="cuda_graph")``.

The eager decoder (``hourglass_sampler``) launches every kernel of every model call from Python and picks each
row's cells with a ``topk`` whose size is a Python integer. Here one whole decoding call (the guided model
call, the token choice, the scores and the reveal) is recorded once as a CUDA graph and replayed for every
call of both stages. Two things make one recording serve them all:

- the reveal counts are an input tensor, and :func:`select_reveal` turns them into a selection with a stable
  sort and a rank threshold instead of a ``topk`` of a host-given size;
- the transcript is wrapped (``HourGlassModel.wrap_text``) once before a stage, so its indexed writes stay
  outside the graph, and the model is called with ``text_wrapped=True``.

The runtime is designed to produce the same tokens as the eager decoder. Among scores that tie exactly at a
row's cut-off, :func:`select_reveal` takes the cell with the lowest flattened index (frame-major, then codec
level), while the order in which ``topk`` breaks such ties is unspecified.

Graphs live for one ``generate_codes`` call: both stages share one recording (their inputs have the same
shapes), a stage decoded in zero calls (its single guided argmax) gets a second one, and both are released
before the call returns. Their private memory pool is then returned to PyTorch's caching allocator (not
necessarily to the driver).

While a decode runs this way, its runner is attached to the model object and every decode on that object goes
through it, so run one decode at a time per model object: the hand-off is not thread-safe.

The capture follows the PyTorch CUDA Graphs notes: a few warm-up runs on a side stream, capture with
``torch.cuda.graph``, then ``copy_`` into the captured input buffers before each ``replay``. Captures share
one memory pool. Nothing a later replay needs is left in that pool (the grid each replay writes was allocated
before capture), so the two recordings may replay one after the other in either order, never at once. A
recording made under autocast does not use autocast's weight cache, which would hand the graph tensors that
die when the autocast region ends.

A capture runs in CUDA's ``"global"`` capture mode, in which a potentially unsafe CUDA call from any thread
fails the open capture. Inside :func:`thread_local_captures` the calling thread captures in
``"thread_local"`` mode instead, in which only its own calls are checked: the pipelined driver
(``hourglass_pipeline.run_pipelined``, which ``generate_speech`` does not run by default) uses it while other
threads encode and decode audio on CUDA streams of their own. The mode decides what the driver checks during a
capture, not what is recorded.
"""

from __future__ import annotations

import contextlib
import itertools
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any

import torch
from torch import nn

from .hourglass_sampler import _RUNNER_ATTR, _choose, _cond_and_uncond, _guided

__all__ = [
    "RUNTIMES", "StepGraphRunner", "check_runtime", "reveal_step", "select_reveal", "thread_local_captures",
]

# The values of ``generate_codes(runtime=...)``.
RUNTIMES = ("eager", "cuda_graph")
# Runs of the step on the side stream before it is captured.
_WARMUP_RUNS = 3
# The capture mode of each thread's recordings: "global" unless the thread is inside thread_local_captures().
_CAPTURE = threading.local()


@contextlib.contextmanager
def thread_local_captures() -> Iterator[None]:
    """Record this thread's CUDA graphs in ``"thread_local"`` capture mode inside the block.

    Other threads keep their own mode, and the previous mode of this thread comes back when the block exits,
    also when it raises. Other threads may then allocate and run CUDA work during a capture, on streams that
    no capture uses (never one of PyTorch's pooled streams, from which the capture stream is taken).
    """
    previous = _capture_mode()
    _CAPTURE.mode = "thread_local"
    try:
        yield
    finally:
        _CAPTURE.mode = previous


def _capture_mode() -> str:
    """The calling thread's capture mode: ``"global"``, or ``"thread_local"`` inside
    :func:`thread_local_captures`."""
    return str(getattr(_CAPTURE, "mode", "global"))


def select_reveal(scores: torch.Tensor, candidates: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Each row's ``counts[b]`` best-scoring candidate cells, chosen without reading a count on the host.

    The scores of each row are sorted once, with non-candidates at -inf, and the first ``counts[b]`` places of
    that order are kept. On scores without ties at the cut-off this is the per-row ``topk``; among tied scores
    the lowest flattened index (frame-major, then codec level) comes first.

    Args:
        scores: Scores, float. Shape: (B, T, Q)
        candidates: True on cells that may be revealed. Shape: (B, T, Q)
        counts: Cells to reveal per row, int64, from 0 to that row's number of candidates. Shape: (B,)
    Returns:
        True on the cells to reveal, a subset of ``candidates``. Shape: (B, T, Q)
    """
    flat = scores.masked_fill(~candidates, float("-inf")).flatten(1)  # (B, T*Q)
    order = torch.argsort(flat, dim=1, descending=True, stable=True)  # (B, T*Q), best first
    rank = torch.arange(flat.shape[1], device=scores.device)  # (T*Q,)
    keep = rank[None, :] < counts[:, None]  # (B, T*Q), True on the first counts[b] places
    chosen = torch.zeros_like(keep).scatter(1, order, keep)  # (B, T*Q), back to cell order
    return chosen.view_as(candidates) & candidates


def reveal_step(
    model: nn.Module,
    codes: torch.Tensor,
    text_ids: torch.Tensor,
    code_lengths: torch.Tensor,
    text_lengths: torch.Tensor,
    generate_mask: torch.Tensor,
    target_frames: torch.Tensor,
    reveal_counts: torch.Tensor,
    uncond_drop_frames: torch.Tensor | None,
    *,
    cfg_scale: float,
    layer_penalty: float,
    fill: bool,
) -> None:
    """One decoding call of a stage, written into ``codes`` in place, with no value read back to the host.

    The arithmetic is the eager decoder's: guided logits, then for a scheduled call the float32 log-softmax,
    its argmax and that token's log-probability (the decoder's token choice, ``hourglass_sampler._choose``)
    less ``layer_penalty`` per codec level, and the best
    ``reveal_counts[b]`` of each row's still-masked cells (:func:`select_reveal`); for ``fill`` the guided
    argmax written into every still-masked cell.

    Args:
        model: The HourGlass model, in eval mode, gradients off.
        codes: Token grid, changed in place. Shape: (B, T, Q)
        text_ids: Transcript ids already wrapped by ``model.wrap_text``. Shape: (B, S + 3)
        code_lengths: Real frames per row. Shape: (B,)
        text_lengths: Wrapped transcript lengths. Shape: (B,)
        generate_mask: True on the stage's cells, none past a row's length. Shape: (B, T, Q)
        target_frames: True on frames being generated. Shape: (B, T)
        reveal_counts: Cells to reveal per row at this call, int64; unused with ``fill``. Shape: (B,)
        uncond_drop_frames: Frames the unguided half sees masked, or ``None``. Shape: (B, T)
        cfg_scale: Guidance scale (0.0 = no guidance).
        layer_penalty: Score subtracted per codec level.
        fill: Reveal every still-masked cell by the guided argmax (a stage of zero calls).
    """
    candidates = generate_mask & (codes == model.mask_token_id)  # (B, T, Q)
    cond, uncond = _cond_and_uncond(
        model, codes, text_ids, code_lengths, text_lengths, target_frames, uncond_drop_frames, cfg_scale,
        text_wrapped=True,
    )  # (B, T, Q, V) each
    if fill:
        tokens = _guided(cond, uncond, cfg_scale).argmax(dim=-1)  # (B, T, Q)
        reveal = candidates
    else:
        tokens, score = _choose(model, cond, uncond, cfg_scale)  # (B, T, Q) each
        level = torch.arange(codes.shape[2], device=codes.device).view(1, 1, -1).float()  # (1, 1, Q)
        score = score - layer_penalty * level  # (B, T, Q)
        reveal = select_reveal(score, candidates, reveal_counts)  # (B, T, Q)
    codes.copy_(torch.where(reveal, tokens, codes))


def check_runtime(runtime: Any, model: nn.Module) -> None:
    """Refuse a runtime that is unknown or cannot run here, before any work is done.

    Args:
        runtime: ``"eager"`` or ``"cuda_graph"``.
        model: The HourGlass model.
    Raises:
        TypeError: ``runtime`` is not a string.
        ValueError: ``runtime`` is not one of :data:`RUNTIMES`; or it is ``"cuda_graph"`` and the model is
            in training mode, CUDA is not available, or the model is not on one CUDA device.
    """
    if not isinstance(runtime, str):
        raise TypeError(f"runtime must be one of {list(RUNTIMES)} (a string), got {type(runtime).__name__}")
    if runtime not in RUNTIMES:
        raise ValueError(f"runtime must be one of {list(RUNTIMES)}, got {runtime!r}")
    if runtime == "eager":
        return
    if any(m.training for m in model.modules()):
        raise ValueError("runtime='cuda_graph' needs an eval model; call model.eval() first")
    _CudaGraphs.check(model)


def _model_device(model: nn.Module) -> torch.device:
    """The one device holding every parameter and buffer of ``model``."""
    devices = {t.device for t in itertools.chain(model.parameters(), model.buffers())}
    if not devices:
        raise ValueError("runtime='cuda_graph' needs a model with parameters or buffers; this one has none")
    if len(devices) != 1:
        raise ValueError(
            f"runtime='cuda_graph' needs the whole model on one device; it is spread over "
            f"{sorted(str(d) for d in devices)}"
        )
    return next(iter(devices))


class _CudaGraphs:
    """The CUDA side of :class:`StepGraphRunner`: one side stream and one memory pool for its recordings.

    Args:
        device: The model's CUDA device.
    """

    def __init__(self, device: torch.device) -> None:
        if device.type != "cuda":
            raise ValueError(f"CUDA graphs need a CUDA device, got {device}")
        self.device = device
        self._stream: torch.cuda.Stream | None = None
        self._pool: Any = None  # the opaque token of torch.cuda.graph_pool_handle()

    @staticmethod
    def check(model: nn.Module) -> None:
        """Refuse a model that cannot be decoded with CUDA graphs here: no CUDA, or the model off CUDA."""
        if not torch.cuda.is_available():
            raise ValueError(
                "runtime='cuda_graph' needs CUDA, but torch.cuda.is_available() is False; use runtime='eager'"
            )
        device = _model_device(model)
        if device.type != "cuda":
            raise ValueError(
                f"runtime='cuda_graph' needs the model on a CUDA device; it is on {device}. Move it with "
                f"model.to('cuda') or use runtime='eager'"
            )

    def capture(self, run: Callable[[], None], warm: Callable[[], None]) -> torch.cuda.CUDAGraph:
        """Run ``warm`` on the side stream, then record ``run`` there, in the calling thread's capture mode.

        Args:
            run: The step on the captured buffers.
            warm: The warm-up runs of the step, leaving the captured buffers as the capture must find them.
        Returns:
            The recorded graph; replay it on the caller's stream after loading the captured inputs.
        """
        device = self.device
        autocast = torch.autocast(
            "cuda", enabled=torch.is_autocast_enabled("cuda"), dtype=torch.get_autocast_dtype("cuda"),
            cache_enabled=False,
        )
        with torch.cuda.device(device), autocast:
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=device)
            stream = self._stream
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                warm()
            torch.cuda.current_stream(device).wait_stream(stream)
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool, stream=stream, capture_error_mode=_capture_mode()):
                run()
            torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)
        return graph

    def close(self) -> None:
        """Drop the stream and the pool token; the recordings are reset by their owner first."""
        self._stream = None
        self._pool = None


@dataclass
class _Capture:
    """A recorded step and the buffers it reads and writes.

    ``inputs`` holds the arguments of :func:`reveal_step` by name (``None`` stays ``None``); ``codes`` is
    ``inputs["codes"]``, the grid each replay leaves its result in.
    """

    graph: Any
    inputs: dict[str, torch.Tensor | None]
    codes: torch.Tensor


class StepGraphRunner:
    """Decodes the stages of one ``generate_codes`` call by replaying a recorded decoding call.

    Used as a context manager around the eager sampler: entering attaches the runner to the model, and
    ``hourglass_sampler.progressive_unmask`` then hands each stage to :meth:`run_stage` with the reveal counts
    it would have used. Leaving detaches it and releases each recording, also when an error leaves the block;
    it tries each release even when an earlier one fails.

    Recordings are keyed by the shape, stride, dtype and device of every input, the guidance scale, the level
    penalty, and whether the step is the zero-call fill; a stage whose key was seen before replays that
    recording after every input has been copied into it.

    One decode at a time per model object: while the runner is attached, every decode on that model goes
    through it, and the hand-off is not thread-safe.

    Args:
        model: The HourGlass model, in eval mode, on one CUDA device.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.stats = {"captures": 0, "replays": 0}
        self._captures: dict[tuple[Any, ...], _Capture] = {}
        self._graphs: Any = None

    def __enter__(self) -> StepGraphRunner:
        if getattr(self.model, _RUNNER_ATTR, None) is not None:
            raise RuntimeError("a decode runner is already attached to this model")
        self._graphs = _CudaGraphs(_model_device(self.model))
        setattr(self.model, _RUNNER_ATTR, self)
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        cleanup = contextlib.ExitStack()
        cleanup.callback(self._release)
        for capture in reversed(list(self._captures.values())):
            cleanup.callback(capture.graph.reset)
        cleanup.callback(delattr, self.model, _RUNNER_ATTR)
        # Detach, reset each recording, then drop the CUDA side, as the exits of nested context managers
        # around the block would run: each one even when an earlier one raised, and an error raised here
        # chained to the block's own error, which is never suppressed.
        cleanup.__exit__(exc_type, exc, tb)

    def _release(self) -> None:
        """Forget the recordings and close the CUDA side (the recordings were reset first)."""
        self._captures.clear()
        graphs, self._graphs = self._graphs, None
        if graphs is not None:
            graphs.close()

    def run_stage(
        self,
        codes: torch.Tensor,
        text_ids: torch.Tensor,
        code_lengths: torch.Tensor,
        text_lengths: torch.Tensor,
        generate_mask: torch.Tensor,
        target_frames: torch.Tensor,
        uncond_drop_frames: torch.Tensor | None,
        counts_by_call: Sequence[Sequence[int]],
        *,
        cfg_scale: float,
        layer_penalty: float,
        fill: bool,
    ) -> torch.Tensor:
        """Decode one stage: replay the recorded call once per entry of ``counts_by_call``, then the fill.

        Args:
            codes: Token grid, the stage's cells at the mask id. Shape: (B, T, Q)
            text_ids: Transcript ids, not yet wrapped. Shape: (B, S)
            code_lengths: Real frames per row. Shape: (B,)
            text_lengths: Real transcript tokens per row. Shape: (B,)
            generate_mask: True on the stage's cells, none past a row's length. Shape: (B, T, Q)
            target_frames: True on frames being generated. Shape: (B, T)
            uncond_drop_frames: Frames the unguided half sees masked, or ``None``. Shape: (B, T)
            counts_by_call: Cells each row reveals at each call, one list of B counts per call.
            cfg_scale: Guidance scale.
            layer_penalty: Score subtracted per codec level.
            fill: Finish with the zero-call fill (a stage of zero calls).
        Returns:
            The stage's grid, a new tensor. Shape: (B, T, Q)
        Raises:
            RuntimeError: The runner is not entered, or gradients are on.
            ValueError: An input is not on the model's device.
        """
        if self._graphs is None:
            raise RuntimeError("StepGraphRunner.run_stage needs the runner entered as a context manager")
        if torch.is_grad_enabled():
            raise RuntimeError("the CUDA-graph decode needs gradients off (torch.no_grad or inference_mode)")
        device = self._graphs.device
        given = (codes, text_ids, code_lengths, text_lengths, generate_mask, target_frames)
        if any(x.device != device for x in given) or (
            uncond_drop_frames is not None and uncond_drop_frames.device != device
        ):
            raise ValueError(f"every decode input must be on the model's device {device}")
        if not counts_by_call and not fill:
            return codes.clone()
        batch = codes.shape[0]
        text_ids, text_lengths = self.model.wrap_text(text_ids, text_lengths)  # (B, S + 3), (B,)
        inputs: dict[str, torch.Tensor | None] = {
            "codes": codes, "text_ids": text_ids, "code_lengths": code_lengths, "text_lengths": text_lengths,
            "generate_mask": generate_mask, "target_frames": target_frames,
            "reveal_counts": torch.zeros(batch, dtype=torch.long, device=device),
            "uncond_drop_frames": uncond_drop_frames,
        }
        layout = tuple(
            (name, None if x is None else (tuple(x.shape), tuple(x.stride()), x.dtype, x.device))
            for name, x in inputs.items()
        ) + (float(cfg_scale), float(layer_penalty))
        if counts_by_call:
            # Every call's counts reach the device in one copy; each replay is preceded by a (B,) copy only.
            counts = torch.tensor(counts_by_call, dtype=torch.long, device=device).view(-1, batch)
            capture = self._capture(layout, inputs, cfg_scale, layer_penalty, fill=False)
            self._load(capture, inputs)
            static_counts = capture.inputs["reveal_counts"]
            assert static_counts is not None
            for call in range(counts.shape[0]):
                static_counts.copy_(counts[call])
                capture.graph.replay()
            self.stats["replays"] += counts.shape[0]
            codes = capture.codes.clone()
            inputs["codes"] = codes
        if fill:
            capture = self._capture(layout, inputs, cfg_scale, layer_penalty, fill=True)
            self._load(capture, inputs)
            capture.graph.replay()
            self.stats["replays"] += 1
            codes = capture.codes.clone()
        return codes

    def _capture(
        self,
        layout: tuple[Any, ...],
        inputs: dict[str, torch.Tensor | None],
        cfg_scale: float,
        layer_penalty: float,
        *,
        fill: bool,
    ) -> _Capture:
        """The recording for ``layout`` and ``fill``, made on first use from copies of ``inputs``."""
        key = (layout, fill)
        capture = self._captures.get(key)
        if capture is not None:
            return capture
        # The captured buffers are allocated here, outside the graph pool, and outlive every replay.
        static = {name: None if x is None else x.clone() for name, x in inputs.items()}
        static_codes = static["codes"]
        assert static_codes is not None
        grid = inputs["codes"]
        assert grid is not None

        def run() -> None:
            reveal_step(self.model, cfg_scale=cfg_scale, layer_penalty=layer_penalty, fill=fill, **static)

        def warm() -> None:
            # A run writes the grid, so each warm-up and the capture start again from the stage's grid.
            for _ in range(_WARMUP_RUNS):
                static_codes.copy_(grid)
                run()
            static_codes.copy_(grid)

        graph = self._graphs.capture(run, warm)
        capture = _Capture(graph, static, static_codes)
        self._captures[key] = capture
        self.stats["captures"] += 1
        return capture

    @staticmethod
    def _load(capture: _Capture, inputs: dict[str, torch.Tensor | None]) -> None:
        """Copy every given input into the recording's buffers (the first replay of a stage)."""
        for name, x in inputs.items():
            if x is not None:
                target = capture.inputs[name]
                assert target is not None
                target.copy_(x)
