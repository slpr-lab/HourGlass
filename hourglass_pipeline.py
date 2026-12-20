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
"""Speech synthesis over many requests: length-sorted batches, and two drivers that run their steps one
after another or overlapped.

``HourGlassModel.generate_speech`` given sequences of references and texts hands its requests to
:func:`run_serial`; :func:`run_pipelined` is kept, but nothing uses it by default. Both call the same steps
(the processor's reference read, encode, decode and finish, and the model's generation) with the same
arguments; they differ in when each step runs.

The requests are put in :func:`length_order` and cut into consecutive chunks of ``batch_size`` requests. All
sequences of a chunk's requests (every segment of a split text included) are generated in one call, padded
to the longest of them. The outputs come back in input order.

:func:`run_pipelined` runs four stages at once (its docstring gives the rules they keep):

- **P** (a pool of threads): each reference read and planned, the optional denoise included. Each thread
  either reads itself, or hands the read to one of the processor's worker processes and waits for it (see
  "Where the reads run" below);
- **E** (one thread): each reference encoded by the codec, in length order, as soon as P has it;
- **G** (the caller's thread): one generation call per chunk;
- **D** (a decode thread, then a finishing thread): each generated grid decoded, then each request finished
  on the CPU (the join of segments, the long-tail trim and the tail pad).

:func:`run_serial` calls the same steps one after another in the caller's thread: it reads and encodes every
request (the codec brought to its device once for all of them in low-memory mode), generates chunk by chunk,
then decodes and finishes every request (the codec brought once more).

Where the reads run is set by the module's private ``_READS``, for both drivers:

- ``"auto"`` (the default): in worker processes when :func:`run_serial` is given ``worker_reads=True``, as
  ``generate_speech`` gives it where :func:`uses_worker_reads` says so (a CUDA device, the processor not in
  low-memory mode, a model not in float32); otherwise in threads: the caller's thread in :func:`run_serial`,
  stage P's threads in :func:`run_pipelined`;
- ``"threads"``: in threads, whatever ``worker_reads`` says;
- ``"processes"``: in worker processes, in both drivers.

The worker processes are the processor's, started on first use and kept (``SpeechSteps.worker_reads``,
``hourglass_reader``). :func:`run_serial` hands its reads to them through a pool of threads that only wait for
the workers' replies, up to ``2 * workers`` requests ahead, and encodes each request in order as its read
arrives; every other step stays in the caller's thread. Stage P's threads hand each read to a worker the same
way and wait for its reply. A call with ``ref_denoise=True``, and every call once the workers cannot start,
does those reads in the same threads instead, with a warning (see ``SpeechSteps.worker_reads``). When an
exception leaves a driver, the workers are stopped before it propagates.

Threads and worker processes both call ``hourglass_reader.read_reference``.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import os
import queue
import threading
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any, Protocol

import numpy as np
import torch

from .hourglass_runtime import thread_local_captures

__all__ = [
    "SpeechSteps", "block_positions", "dedicated_streams", "length_order", "pipeline_streams",
    "run_pipelined", "run_serial", "uses_worker_reads",
]

logger = logging.getLogger(__name__)

# How long a blocked queue operation waits before it looks at the stop flag again. A put or get returns as
# soon as its queue allows; this only bounds how late a stage notices that another one failed.
_POLL_SECONDS = 0.05
_END = object()  # end-of-stream marker on every queue
_READ_WORKERS = 4  # threads of stage P (and worker processes, when the reads run in them)
_QUEUE_CHUNKS = 2  # generated chunks waiting for D
_READS = "auto"  # where both drivers read: "auto", "threads" or "processes" (see the module docstring)

# (reference path, reference transcript, text to say)
Request = tuple[Any, str, str]
# A chunk's plans -> each plan's generated grids on the CPU, in job order.
Generate = Callable[[list[Any]], list[list[torch.Tensor]]]


class SpeechSteps(Protocol):
    """The processor's steps both drivers call (``processing_hourglass._SpeechSteps``)."""

    def read(self, ref_audio: Any, ref_text: str, text: str) -> Any:
        """CPU only: read the reference and plan its sequences."""
        ...

    def worker_reads(self) -> AbstractContextManager[Callable[[Any, str, str], Any]]:
        """``read`` run in worker processes for the block; the workers stopped if an exception leaves it.

        Where the workers cannot run it (``ref_denoise=True``, or workers that cannot start), ``read`` itself,
        with a warning.
        """
        ...

    def encode(self, reference: Any) -> Any:
        """Encode a read reference; its plan, tokens on the CPU."""
        ...

    def decode(self, grid: torch.Tensor) -> np.ndarray:
        """Decode one grid to its waveform."""
        ...

    def finish(self, plan: Any, grids: Sequence[torch.Tensor], waves: Sequence[np.ndarray]) -> np.ndarray:
        """Join, trim and pad a request's decoded grids."""
        ...

    def awake(self) -> AbstractContextManager[None]:
        """The codec on its device through the block (low-memory mode)."""
        ...


# ---------------------------------------------------------------------------------------------------------
# Length order
# ---------------------------------------------------------------------------------------------------------


def block_positions(text_len: int, audio_len: int, depths: Sequence[int], factors: Sequence[int]) -> int:
    """Positions a sequence of these lengths takes, summed over every block of the backbone.

    A stage runs its blocks over ``[text prefix | audio at the stage's rate]``, the audio first padded to a
    multiple of the largest factor. The resamplers and the heads are not counted.

    Args:
        text_len: Text prefix length, the model's wrap tokens included.
        audio_len: Audio frames at the full rate (reference plus target).
        depths: Blocks per stage.
        factors: Each stage's audio decimation.
    Returns:
        ``sum(depth * (text_len + padded_audio_len // factor))`` over the stages.
    """
    pad = max(factors)
    frames = audio_len + (-audio_len % pad)
    return sum(d * (text_len + frames // f) for d, f in zip(depths, factors, strict=True))


def length_order(keys: Sequence[tuple[int, int]], depths: Sequence[int], factors: Sequence[int]) -> list[int]:
    """Request indices from the shortest to the longest by :func:`block_positions`; ties keep input order.

    Args:
        keys: ``(text_len, audio_len)`` of each request, as :func:`block_positions` takes them.
        depths: Blocks per stage.
        factors: Each stage's audio decimation.
    Returns:
        A permutation of ``range(len(keys))``.
    """
    positions = [(block_positions(text, audio, depths, factors), i) for i, (text, audio) in enumerate(keys)]
    return [i for _, i in sorted(positions)]


def _chunks(order: Sequence[int], batch_size: int) -> list[list[int]]:
    return [list(order[k : k + batch_size]) for k in range(0, len(order), batch_size)]


def _complete(outputs: list[np.ndarray | None]) -> list[np.ndarray]:
    missing = [i for i, out in enumerate(outputs) if out is None]
    if missing:
        raise RuntimeError(f"speech synthesis ended without outputs for requests {missing[:8]}")
    return [out for out in outputs if out is not None]


def uses_worker_reads(device: torch.device, *, low_memory: bool, float32: bool) -> bool:
    """Whether ``generate_speech`` reads the references in worker processes: on a CUDA device, with the
    processor not in low-memory mode and a model not in float32; everywhere else in the calling thread.

    Args:
        device: Where the codec encodes and decodes.
        low_memory: Whether the processor keeps the codec on the CPU between calls.
        float32: Whether the model has float32 weights.
    """
    return device.type == "cuda" and not low_memory and not float32


def _in_workers(worker_reads: bool) -> bool:
    """Whether a run reads in worker processes, by ``_READS`` and its driver's ``worker_reads``."""
    if _READS not in ("auto", "threads", "processes"):
        raise ValueError(f"_READS must be 'auto', 'threads' or 'processes', got {_READS!r}")
    return _READS == "processes" or (_READS == "auto" and worker_reads)


def _reads(steps: SpeechSteps, worker_reads: bool) -> AbstractContextManager[Callable[[Any, str, str], Any]]:
    """The read function of a run, where ``_READS`` and ``worker_reads`` put it (see the module docstring)."""
    return steps.worker_reads() if _in_workers(worker_reads) else nullcontext(steps.read)


def _submitted(
    pool: ThreadPoolExecutor,
    read: Callable[[Any, str, str], Any],
    requests: Sequence[Request],
    order: Sequence[int],
    ahead: int,
) -> Iterator[tuple[int, Future[Any]]]:
    """Each request's read future, in ``order``; at most ``ahead`` reads submitted and not yet taken."""
    pending: deque[tuple[int, Future[Any]]] = deque()
    submitted = 0
    for _ in range(len(order)):
        while submitted < len(order) and len(pending) < ahead:
            i = order[submitted]
            pending.append((i, pool.submit(read, *requests[i])))
            submitted += 1
        yield pending.popleft()


# ---------------------------------------------------------------------------------------------------------
# The serial driver
# ---------------------------------------------------------------------------------------------------------


def run_serial(
    steps: SpeechSteps,
    requests: Sequence[Request],
    order: Sequence[int],
    batch_size: int,
    generate: Generate,
    *,
    worker_reads: bool = False,
) -> list[np.ndarray]:
    """Read, encode, generate, decode and finish the requests one after another, in the calling thread and on
    its current stream.

    With ``worker_reads=True`` (under ``_READS = "auto"``, the default) or ``_READS = "processes"`` the reads
    run in worker processes instead, ahead of the encodes (see the module docstring).

    Args:
        steps: The processor's steps.
        requests: ``(ref_audio, ref_text, text)`` of each request.
        order: The order requests are processed and chunked in (:func:`length_order`).
        batch_size: Requests per generation call; the last chunk holds the remainder.
        generate: One generation call for a chunk's plans.
        worker_reads: Read the references in worker processes (:func:`uses_worker_reads`).
    Returns:
        One waveform per request, in input order.
    """
    plans: dict[int, Any] = {}
    outputs: list[np.ndarray | None] = [None] * len(requests)
    in_workers = _in_workers(worker_reads)
    with _reads(steps, worker_reads) as read:
        with steps.awake():
            if not in_workers:
                for i in order:
                    plans[i] = steps.encode(read(*requests[i]))
            else:
                workers = max(1, min(_READ_WORKERS, len(order)))
                pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hourglass-read")
                try:
                    for i, future in _submitted(pool, read, requests, order, 2 * workers):
                        plans[i] = steps.encode(future.result())
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)
        grids: dict[int, list[torch.Tensor]] = {}
        for chunk in _chunks(order, batch_size):
            for i, chunk_grids in zip(chunk, generate([plans[i] for i in chunk]), strict=True):
                grids[i] = chunk_grids
        with steps.awake():
            for i in order:
                outputs[i] = steps.finish(plans[i], grids[i], [steps.decode(grid) for grid in grids[i]])
    return _complete(outputs)


# ---------------------------------------------------------------------------------------------------------
# The pipelined driver
# ---------------------------------------------------------------------------------------------------------


class _Stopped(Exception):
    """Raised inside a stage when another stage failed; never leaves the driver."""


class _Run:
    """One pipelined run's shared state: the stop flag, the first error, and queue operations that stop."""

    def __init__(self) -> None:
        self.stop = threading.Event()
        self.error: BaseException | None = None
        self._guard = threading.Lock()

    def fail(self, error: BaseException) -> None:
        """Keep the first real error and stop every stage."""
        with self._guard:
            if self.error is None and not isinstance(error, _Stopped):
                self.error = error
        self.stop.set()

    def put(self, channel: queue.Queue[Any], item: Any) -> None:
        """Block until ``channel`` takes ``item``; raise :class:`_Stopped` once the run is stopping."""
        while True:
            if self.stop.is_set():
                raise _Stopped
            try:
                channel.put(item, timeout=_POLL_SECONDS)
                return
            except queue.Full:
                continue

    def get(self, channel: queue.Queue[Any]) -> Any:
        """Block until ``channel`` has an item; raise :class:`_Stopped` once the run is stopping."""
        while True:
            if self.stop.is_set():
                raise _Stopped
            try:
                return channel.get(timeout=_POLL_SECONDS)
            except queue.Empty:
                continue

    def result(self, future: Future[Any]) -> Any:
        """A read's value (its exception re-raised); :class:`_Stopped` once the run is stopping.

        It waits with ``concurrent.futures.wait``, not ``future.result(timeout)``: the latter signals a
        timeout with the built-in ``TimeoutError``, so a read that itself raised ``TimeoutError`` would look
        unfinished.
        """
        while True:
            if self.stop.is_set():
                raise _Stopped
            done, _ = wait({future}, timeout=_POLL_SECONDS)
            if done:
                return future.result()

    def thread(self, role: str, body: Callable[[], None]) -> threading.Thread:
        """Start a stage thread that hands its exception to the run instead of dying silently."""

        def main() -> None:
            try:
                body()
            except BaseException as error:  # noqa: BLE001 -- recorded here, raised by the driver
                self.fail(error)

        thread = threading.Thread(target=main, name=f"hourglass-{role}", daemon=True)
        thread.start()
        return thread


@contextmanager
def _on_stream(stream: Any) -> Iterator[None]:
    """The calling thread's CUDA work on ``stream`` inside the block; nothing changes for ``None``.

    The thread's current device is set to the stream's device first. A new thread starts on device 0, and
    entering a stream reads the current device's stream before it switches, which for a codec on another
    device would touch device 0.
    """
    if stream is None:
        yield
        return
    with torch.cuda.device(stream.device), torch.cuda.stream(stream):
        yield


def run_pipelined(
    steps: SpeechSteps,
    requests: Sequence[Request],
    order: Sequence[int],
    batch_size: int,
    generate: Generate,
    *,
    streams: tuple[Any, Any],
) -> list[np.ndarray]:
    """Run the four stages over the requests at once and return the waveforms in input order.

    G runs in the calling thread on its current stream; the other stages get threads of their own (see the
    module docstring).

    Rules the stages keep:

    - Every hand-off between stages is host data. E passes the reference's tokens on the CPU; G copies its
      grids to the CPU before passing them on; each stage moves what it reads to its own device. No device
      tensor crosses from one stream to another, so there are no events to record.
    - One codec serves E and D. Each codec call holds the codec's re-entrant lock from its first device call
      to the host copy that ends it, its TF32 scope inside (``processing_hourglass``): an encode and a decode
      never run at once, and the process-wide TF32 settings are set and put back by one call at a time. No
      thread waits on a queue while it holds the lock.
    - On CUDA, E works on one stream and D's decode thread on another, made for these stages through the
      CUDA runtime (:func:`dedicated_streams`) and never taken from PyTorch's pool of streams, from which the
      CUDA-graph decode (``runtime="cuda_graph"``) takes its capture stream; D's finishing thread works on
      the CPU and enters no stream. Each of the two sets its current device to its stream's device before it
      enters the stream and makes any CUDA call. E and D make no device-wide synchronisation: their copies to
      the host wait for their own stream only. G records its graphs in ``"thread_local"`` capture mode for
      the run (``hourglass_runtime.thread_local_captures``), so the work of E and D does not fail an open
      capture.
    - Bounded queues give backpressure: P is at most ``2 * workers`` references ahead of E; at most
      ``2 * batch_size`` encoded requests wait for G, and as many decoded ones for the finishing thread; at
      most two generated chunks wait for D.

    Args:
        steps: The processor's steps.
        requests: ``(ref_audio, ref_text, text)`` of each request.
        order: The order requests are processed and chunked in (:func:`length_order`).
        batch_size: Requests per generation call; the last chunk holds the remainder.
        generate: One generation call for a chunk's plans.
        streams: E's and D's CUDA streams (:func:`pipeline_streams`), or ``(None, None)`` on the CPU.
    Returns:
        One waveform per request, in input order.
    Raises:
        BaseException: The first exception any stage raised. It stops every stage at its next queue
            operation; the driver joins every thread, lets the reads already running finish (each deletes its
            temporary file) and cancels the others, then raises it.
    """
    encode_stream, decode_stream = streams
    n = len(order)
    workers = max(1, min(_READ_WORKERS, n))
    ahead = 2 * workers
    depth = 2 * batch_size
    run = _Run()
    to_generate: queue.Queue[Any] = queue.Queue(maxsize=depth)
    to_decode: queue.Queue[Any] = queue.Queue(maxsize=_QUEUE_CHUNKS)
    to_finish: queue.Queue[Any] = queue.Queue(maxsize=depth)
    outputs: list[np.ndarray | None] = [None] * len(requests)

    def encode_loop() -> None:
        with _on_stream(encode_stream):
            for i, future in _submitted(pool, read, requests, order, ahead):
                plan = steps.encode(run.result(future))
                run.put(to_generate, (i, plan))
        run.put(to_generate, _END)

    def decode_loop() -> None:
        with _on_stream(decode_stream):
            while True:
                item = run.get(to_decode)
                if item is _END:
                    break
                for i, plan, grids in item:
                    waves = [steps.decode(grid) for grid in grids]
                    run.put(to_finish, (i, plan, grids, waves))
        run.put(to_finish, _END)

    def finish_loop() -> None:
        while True:
            item = run.get(to_finish)
            if item is _END:
                break
            i, plan, grids, waves = item
            outputs[i] = steps.finish(plan, grids, waves)

    def generate_loop() -> None:
        finished = False
        while not finished:
            chunk: list[tuple[int, Any]] = []
            while len(chunk) < batch_size:
                item = run.get(to_generate)
                if item is _END:
                    finished = True
                    break
                chunk.append(item)
            if not chunk:
                break
            grids = generate([plan for _, plan in chunk])
            run.put(to_decode, [(i, plan, g) for (i, plan), g in zip(chunk, grids, strict=True)])
        run.put(to_decode, _END)

    with _reads(steps, False) as read:  # threads under "auto"
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hourglass-read")
        try:
            with thread_local_captures():
                threads = [
                    run.thread("encode", encode_loop),
                    run.thread("decode", decode_loop),
                    run.thread("finish", finish_loop),
                ]
                try:
                    generate_loop()
                except BaseException as error:  # noqa: BLE001 -- recorded here, raised below after the joins
                    run.fail(error)
                for thread in threads:
                    thread.join()
        finally:
            # Every stage has returned on the normal path; after an interrupted join this stops the rest.
            run.stop.set()
            pool.shutdown(wait=True, cancel_futures=True)
        if run.error is not None:
            raise run.error
    return _complete(outputs)


# ---------------------------------------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------------------------------------


def pipeline_streams(device: torch.device) -> tuple[Any, Any] | None:
    """E's and D's streams for a pipelined run with the codec on ``device``, or ``None`` to run serially.

    On the CPU there are no streams: ``(None, None)``. On CUDA, :func:`dedicated_streams`, ``None`` when they
    cannot be made. On any other device ``None``: its steps run one after another.
    """
    if device.type == "cpu":
        return None, None
    if device.type == "cuda":
        return dedicated_streams(device)
    return None


_Streams = tuple[torch.cuda.ExternalStream, torch.cuda.ExternalStream]


def dedicated_streams(device: torch.device) -> _Streams | None:
    """Two CUDA streams on ``device`` for E and D, made once per device and kept for the process.

    Where they cannot be made (see :func:`_streams_on`) it returns ``None`` and logs one warning line each
    time it is asked, so once per ``generate_speech`` call over many requests: the steps of that call run one
    after another.
    """
    made = _streams_on(torch.cuda.current_device() if device.index is None else device.index)
    if isinstance(made, str):
        logger.warning(
            "generate_speech: no CUDA streams of their own could be made for the codec's encode and decode "
            "(%s), so the steps of the requests run one after another.", made,
        )
        return None
    return made


@functools.cache
def _streams_on(index: int) -> _Streams | str:
    """Two new streams on CUDA device ``index``, or why they cannot be made; either is kept for the process.

    ``torch.cuda.Stream()`` hands out PyTorch's pooled streams, given out in turn and reused, so one of them
    would sooner or later be the stream a graph capture runs on. These two are made with
    ``cudaStreamCreateWithFlags(cudaStreamNonBlocking)``, the flags and default priority of PyTorch's own
    streams, through the CUDA runtime library PyTorch loaded (looked up by its file name, never loaded a
    second time). A build without that library loaded (another platform, or a CUDA runtime linked into
    PyTorch) gets the reason instead.
    """
    try:
        version = torch.version.cuda
        if version is None:
            raise OSError("PyTorch was built without CUDA")
        library = f"libcudart.so.{version.split('.')[0]}"
        cudart = ctypes.CDLL(library, mode=os.RTLD_NOLOAD | os.RTLD_NOW)  # the copy PyTorch loaded, or none
        with torch.cuda.device(index):
            handles = (_new_stream(cudart), _new_stream(cudart))
    except (OSError, AttributeError, RuntimeError) as error:
        return str(error) or type(error).__name__
    device = torch.device("cuda", index)
    return (
        torch.cuda.ExternalStream(handles[0], device=device),
        torch.cuda.ExternalStream(handles[1], device=device),
    )


def _new_stream(cudart: Any) -> int:
    """A new non-blocking CUDA stream of default priority on the current device, as a ``cudaStream_t``."""
    create = cudart.cudaStreamCreateWithFlags
    create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    create.restype = ctypes.c_int
    handle = ctypes.c_void_p()
    code = create(ctypes.byref(handle), 1)  # cudaStreamNonBlocking
    if code != 0 or not handle.value:
        raise RuntimeError(f"cudaStreamCreateWithFlags failed (CUDA error {code})")
    return int(handle.value)
