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
"""The reference read of speech synthesis, and worker processes that run it.

:func:`read_reference` reads a reference recording and plans the sequences that will say a text in its voice:
the 24 kHz samples the codec encodes, the share silero VAD calls speech (with the voiced fallback), the text
rules, the cut of a long text into segments and the frames of each sequence. It runs on the CPU only. The
processor's ``_SpeechSteps.read`` calls it in the calling thread, after the optional denoise.

:class:`ReadWorkers` runs it in separate Python processes instead, kept between calls. A worker is started as
``sys.executable -I -c <bootstrap>``, not through ``multiprocessing``, so the caller's main script is not run
again in it. The bootstrap reads the caller's ``sys.path`` and the folders of this module's packages from its
standard input, makes the same packages from the same folders, imports this module under the caller's name
for it (for a model loaded with ``trust_remote_code=True``, the copy in the Hugging Face modules cache) and
serves requests (:func:`serve`):

- requests and replies are pickled, one at a time per worker; a reply is the :class:`Reference`, or the
  exception the read raised (one that does not pickle is sent as a ``RuntimeError`` naming its type and
  message);
- the replies go to a copy of the worker's standard output made at start, and the standard output itself is
  pointed at the standard error;
- the worker ignores SIGINT (the caller decides when it stops) and exits when its standard input closes.

A worker that cannot start, for example because ``sys.executable`` is not a Python interpreter (as in some
embedded runtimes), or that does not answer its start message within :data:`START_TIMEOUT_SECONDS` (it is
then killed), makes the read raise :class:`WorkerStartError`.

This module imports numpy and the standard library, besides this package's audio and text modules; a worker
imports neither torch nor transformers.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import pickle
import reprlib
import subprocess
import sys
import threading
import traceback
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from typing import IO, Any

import numpy as np

from .hourglass_audio import (
    SAMPLES_PER_FRAME,
    SileroVAD,
    VoicedFallback,
    load_wav_16k,
    load_wav_24k,
    speech_ratio,
    voiced_fraction_fallback,
)
from .hourglass_text import (
    FRAMES_PER_SECOND,
    estimate_target_length,
    normalize_text,
    plan_row_segments,
    separate_repeats,
    speech_frames,
)

__all__ = [
    "Reference",
    "ReadWorkers",
    "WorkerStartError",
    "length_options",
    "read_reference",
    "reference_texts",
    "serve",
]

# Run by a new worker process (see the module docstring); its first message names what to import.
_BOOTSTRAP = """\
import os, pickle, signal, sys
signal.signal(signal.SIGINT, signal.SIG_IGN)
replies = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
requests = sys.stdin.buffer
path, name, packages = pickle.load(requests)
sys.path[:] = path
import importlib, importlib.machinery, importlib.util
for package, folders in packages:
    spec = importlib.machinery.ModuleSpec(package, None, is_package=True)
    spec.submodule_search_locations = folders
    sys.modules[package] = importlib.util.module_from_spec(spec)
importlib.import_module(name).serve(requests, replies)
"""
_STOP_SECONDS = 1.0  # how long a worker whose input was closed may take to exit before it is killed
START_TIMEOUT_SECONDS = 60.0  # how long a new worker may take to answer its start message before it is killed


@dataclass(frozen=True)
class Reference:
    """A reference read and planned for one text: its ``TTSPlan`` but for the codec tokens.

    Attributes:
        wave: The reference at 24 kHz, as the codec encodes it. Shape: (N,)
        ref_frames: ``ceil(N / 1920)``, the frames the codec gives it (its encode checks that count).
        speech_ratio: Share of the reference that is speech, from which the length rule reads the speaking
            rate; ``None`` under the ``container`` length rule.
        fallback: The voiced-fallback decision, or ``None`` when the fallback is off or does not apply.
        ref_text: The reference transcript as the model reads it.
        synthesis_text: The text to say as the model reads it.
        segments: The segments a long text is cut into, or ``None`` when it is said in one sequence.
        jobs: ``(text, frames)`` of each sequence to generate, in order: the whole text, or each segment.
    """

    wave: np.ndarray
    ref_frames: int
    speech_ratio: float | None
    fallback: VoicedFallback | None
    ref_text: str
    synthesis_text: str
    segments: list[str] | None
    jobs: list[tuple[str, int]]


def reference_texts(ref_text: str, text: str, settings: Mapping[str, Any]) -> tuple[str, str]:
    """The reference transcript and the text to say as the model reads them (the text rules)."""
    target = normalize_text(text)
    if settings["separate_repeats"]:
        target = separate_repeats(target, settings["separate_repeats"])
    return normalize_text(ref_text), target


def length_options(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The keyword arguments of the length estimate and the segment plan."""
    return {
        "min_chars_per_second": settings["min_chars_per_sec"],
        "spelled_letter_weight": settings["spelled_letter_weight"],
        "spelled_letter_min_run": settings["spelled_letter_min_run"],
        "frames_per_second": FRAMES_PER_SECOND,
    }


def read_reference(
    source: str,
    ref_text: str,
    text: str,
    settings: Mapping[str, Any],
    *,
    vad: SileroVAD | None,
    name: str,
) -> Reference:
    """Read a reference and plan the sequences that will say ``text`` in its voice (CPU only).

    The plan is made with ``ceil(N / 1920)`` frames of the 24 kHz reference, the count the codec's encode
    gives and checks.

    Args:
        source: The file every read of the reference uses: the recording, or its denoised copy.
        ref_text: What is said in it.
        text: The text to say.
        settings: The processor's checked reference settings (``TTS_PREPARE_KEYS``).
        vad: Silero VAD for the ``vad`` length rule, or ``None`` under ``container``.
        name: The recording's path, as error messages name it.
    Returns:
        The reference and its plan.
    Raises:
        ValueError: The recording is empty.
    """
    wave = load_wav_24k(source)  # (N,)
    if not len(wave):
        raise ValueError(f"{name}: the recording is empty")
    ratio: float | None = None
    fallback = None
    if vad is not None:  # the vad length rule
        ratio = speech_ratio(source, vad)
        if settings["voiced_fraction_fallback"]:
            load_16k = functools.partial(load_wav_16k, source)
            threshold = settings["voiced_fraction_fallback"]
            fallback = voiced_fraction_fallback(ratio, load_16k, threshold=threshold)
            ratio = fallback.ratio
    ref_frames = math.ceil(len(wave) / SAMPLES_PER_FRAME)
    ref, target = reference_texts(ref_text, text, settings)
    length = length_options(settings)
    segments = plan_row_segments(
        target, ref_text=ref, ref_frames=ref_frames, ref_speech_ratio=ratio,
        max_seq_seconds=settings["max_seq_seconds"], **length,
    )
    speech = speech_frames(ref_frames, ratio)
    jobs = [
        (piece, estimate_target_length(speech, ref, piece, **length))
        for piece in ([target] if segments is None else segments)
    ]
    return Reference(
        wave=wave, ref_frames=ref_frames, speech_ratio=ratio, fallback=fallback, ref_text=ref,
        synthesis_text=target, segments=segments, jobs=jobs,
    )


# ---------------------------------------------------------------------------------------------------------
# Worker processes
# ---------------------------------------------------------------------------------------------------------


def serve(requests: IO[bytes], replies: IO[bytes]) -> None:
    """A worker's loop: announce this module's file, then answer read requests until the input closes.

    A request is ``(path, ref_text, text, settings, use_vad, vad_model)``: ``vad_model`` (the checked bytes of
    the Silero VAD model) comes with each request that needs the VAD until one of them is answered with a
    reference, and the session built from it is kept for the next ones. A session that fails to build is
    that request's error.
    """
    _send(replies, ("ready", os.path.realpath(__file__)))
    silero: SileroVAD | None = None
    while True:
        try:
            request = pickle.load(requests)
        except EOFError:
            return
        path, ref_text, text, settings, use_vad, vad_model = request
        try:
            if vad_model is not None:
                silero = SileroVAD(vad_model)
            if use_vad and silero is None:
                raise RuntimeError("a read asked for the Silero VAD model, which this worker was never sent")
            vad = silero if use_vad else None
            reference = read_reference(path, ref_text, text, settings, vad=vad, name=path)
            reply: tuple[str, Any] = ("done", reference)
        except Exception as error:  # noqa: BLE001 -- handed to the caller, which raises it
            reply = ("error", _portable(error))
        _send(replies, reply)


def _send(stream: IO[bytes], message: Any) -> None:
    pickle.dump(message, stream, protocol=pickle.HIGHEST_PROTOCOL)
    stream.flush()


def _portable(error: Exception) -> Exception:
    """``error`` with the worker's traceback as a note, if it survives pickling; else a ``RuntimeError``."""
    where = "".join(traceback.format_exception(error))
    note = f"raised in a reference-read worker process:\n{where}"
    try:
        if hasattr(error, "add_note"):
            error.add_note(note)
        back = pickle.loads(pickle.dumps(error, protocol=pickle.HIGHEST_PROTOCOL))
        if type(back) is type(error):
            return error
    except Exception:  # noqa: BLE001 -- any failure to round-trip falls back to the text
        pass
    return RuntimeError(f"{type(error).__qualname__}: {error}\n{note}")


def _packages() -> list[tuple[str, list[str]]]:
    """Each package enclosing this module, outermost first, with the folders it imports from."""
    parts = __name__.split(".")[:-1]
    names = [".".join(parts[: k + 1]) for k in range(len(parts))]
    return [(package, list(sys.modules[package].__path__)) for package in names]


class WorkerStartError(RuntimeError):
    """A reference-read worker process did not start.

    Raised by :meth:`ReadWorkers.read` when a new worker's process cannot be started, or when the worker
    does not answer its start message with this module's file (it ended, answered something else, imported
    another file, or did not answer within :data:`START_TIMEOUT_SECONDS` and was killed); never for an error
    of the read itself.
    """


class _Undelivered(Exception):
    """A request could not be written to a worker, which had ended without receiving it."""


class _Watchdog:
    """Kills a process unless :meth:`settle` is called within ``seconds``.

    A timer kills the process, which ends a wait on its pipes on every platform (a wait on a pipe with a
    timeout does not work on Windows), provided no other process holds the pipe the worker replies on. A
    program the worker starts does not get that pipe, but a process forked from the worker keeps it open:
    while such a process runs, the wait lasts past ``seconds``, until that process exits too.
    """

    def __init__(self, process: subprocess.Popen[bytes], seconds: float) -> None:
        self._process = process
        self._lock = threading.Lock()
        self._settled = False
        self._fired = False
        self._timer = threading.Timer(seconds, self._fire)
        self._timer.daemon = True
        self._timer.start()

    def _fire(self) -> None:
        with self._lock:
            if self._settled:
                return
            self._fired = True
        self._process.kill()

    def settle(self) -> bool:
        """Stop the timer; whether it fired first (the process is then killed, or about to be)."""
        self._timer.cancel()
        with self._lock:
            self._settled = True
            return self._fired


class _Worker:
    """One worker process and its pipes; used by one thread at a time.

    Raises:
        WorkerStartError: The process could not be started.
    """

    def __init__(self) -> None:
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-I", "-c", _BOOTSTRAP], stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
        except Exception as error:  # noqa: BLE001 -- e.g. OSError, or TypeError when sys.executable is None
            raise WorkerStartError(
                f"could not start a reference-read worker process with {sys.executable!r}: {error}"
            ) from error
        self.requests: IO[bytes] = self.process.stdin  # type: ignore[assignment]
        self.replies: IO[bytes] = self.process.stdout  # type: ignore[assignment]
        self.ready = False
        self.has_vad = False

    def start(self) -> None:
        """Tell the worker what to import, and check that it announces this module's file.

        A worker that has not answered within :data:`START_TIMEOUT_SECONDS` is killed, which ends the wait
        unless a process forked from the worker still holds its pipe (see :class:`_Watchdog`).

        Raises:
            WorkerStartError: The worker ended, its pipes broke, it answered something else, it imported
                another file, or it did not answer in time; it has been stopped.
        """
        here = os.path.realpath(__file__)
        seconds = START_TIMEOUT_SECONDS
        watchdog = _Watchdog(self.process, seconds)
        failure: Exception | None = None
        try:
            _send(self.requests, (list(sys.path), __name__, _packages()))
            reply = pickle.load(self.replies)
            announced = type(reply) is tuple and len(reply) == 2 and reply[0] == "ready"
            started = announced and reply[1] == here
        except Exception as error:  # noqa: BLE001 -- whatever fails here, the worker did not start
            failure = error
        finally:
            late = watchdog.settle()
        if late:  # also when the answer came as the timer fired: the worker is being killed
            raise self._start_error(f"it did not answer its start message within {seconds:g} s") from failure
        if failure is not None:
            raise self._start_error(f"{type(failure).__name__}: {failure}") from failure
        if started:
            self.ready = True
            return
        if announced:
            raise self._start_error(f"it imported {reply[1]!r}, not {here!r}")
        raise self._start_error(f"it answered {reprlib.repr(reply)} to its start message")

    def _start_error(self, problem: str) -> WorkerStartError:
        """Stop the worker, and say why it did not start."""
        self.stop()
        return WorkerStartError(
            f"a reference-read worker process run as {sys.executable!r} did not start (exit code "
            f"{self.process.returncode}): {problem}"
        )

    def ask(self, request: tuple[Any, ...]) -> tuple[str, Any]:
        """Send one request to the started worker (:meth:`start`) and wait for its reply.

        Raises:
            _Undelivered: The request could not be written: the worker had ended without receiving it.
            EOFError, OSError, pickle.UnpicklingError: The worker ended or its pipes broke after the request
                was written.
        """
        try:
            _send(self.requests, request)
        except OSError as error:
            raise _Undelivered(f"{type(error).__name__}: {error}") from error
        kind, value = pickle.load(self.replies)
        return kind, value

    def stop(self) -> None:
        """Close its input, give it :data:`_STOP_SECONDS` to exit, kill it if it has not, and reap it.

        Its output is closed last, once the process has exited: a thread waiting for a reply holds the output
        until then, so closing it first would wait as long as the worker does. Stopping again does nothing.
        """
        with contextlib.suppress(OSError):
            self.requests.close()
        try:
            self.process.wait(_STOP_SECONDS)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        with contextlib.suppress(OSError):
            self.replies.close()


def _stop_all(workers: list[_Worker]) -> None:
    """Stop every worker in the list and empty it."""
    while workers:
        workers.pop().stop()


class ReadWorkers:
    """Worker processes that run :func:`read_reference`, kept between calls.

    A read takes an idle worker, or starts one when none is idle, so as many workers run as reads are asked
    for at once; the caller bounds that. A worker whose read raised stays for the next read. If the request
    cannot be written to a worker that served an earlier read, that worker is stopped and the read is
    retried once on a new worker. A worker that ends or whose pipes break after the request was written is
    stopped, and the read raises. :meth:`close` stops them all; so does the garbage collection of this
    object, and the interpreter's exit. A read that finishes after :meth:`close` stops its worker instead of
    keeping it.

    Safe to use from several threads at once.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._idle: list[_Worker] = []
        self._workers: list[_Worker] = []  # every live worker, idle or busy
        weakref.finalize(self, _stop_all, self._workers)

    def read(
        self,
        path: str,
        ref_text: str,
        text: str,
        settings: Mapping[str, Any],
        *,
        vad_model: bytes | None,
    ) -> Reference:
        """:func:`read_reference` of ``path`` (no denoised copy) in a worker process.

        Args:
            path: The reference recording.
            ref_text: What is said in it.
            text: The text to say.
            settings: The processor's checked reference settings.
            vad_model: The checked bytes of the Silero VAD model for the ``vad`` length rule, or ``None``.
        Returns:
            What :func:`read_reference` returns in the calling process for the same arguments.
        Raises:
            Exception: What the read raised in the worker, re-raised here (see :func:`serve`).
            WorkerStartError: A new worker did not start.
            RuntimeError: The worker process ended, or its pipes broke, after the request reached it.
        """
        request = (path, ref_text, text, dict(settings), vad_model is not None)
        worker = self._take()
        idle = worker.ready  # a worker that served an earlier read
        try:
            try:
                kind, value = self._ask(worker, request, vad_model)
            except _Undelivered:
                if not idle:
                    raise
                self._drop(worker)
                worker = self._new()
                kind, value = self._ask(worker, request, vad_model)
        except BaseException as error:
            self._drop(worker)
            if isinstance(error, (_Undelivered, EOFError, OSError, pickle.UnpicklingError)):
                code = worker.process.returncode
                raise RuntimeError(f"a reference-read worker process ended (exit code {code})") from error
            raise
        self._give_back(worker)
        if kind == "error":
            raise value
        return value  # type: ignore[no-any-return]

    def close(self) -> None:
        """Stop every worker; a later read starts new ones."""
        with self._lock:
            self._idle.clear()
            workers = list(self._workers)
            self._workers.clear()
        _stop_all(workers)

    @staticmethod
    def _ask(worker: _Worker, request: tuple[Any, ...], vad_model: bytes | None) -> tuple[str, Any]:
        """Start ``worker`` if new; send it ``request``, with the VAD model's bytes unless it holds them."""
        if not worker.ready:
            worker.start()
        send_vad = vad_model if vad_model is not None and not worker.has_vad else None
        kind, value = worker.ask((*request, send_vad))
        if kind == "done" and send_vad is not None:
            worker.has_vad = True  # it read with a session built from the bytes
        return kind, value

    def _take(self) -> _Worker:
        """An idle worker whose process still runs, else a new one; ended idle workers are stopped."""
        worker = None
        ended: list[_Worker] = []
        with self._lock:
            while worker is None and self._idle:
                candidate = self._idle.pop()
                if candidate.process.poll() is None:
                    worker = candidate
                else:
                    self._workers.remove(candidate)
                    ended.append(candidate)
        _stop_all(ended)
        return worker if worker is not None else self._new()

    def _new(self) -> _Worker:
        """A new worker, not yet started (:meth:`_Worker.start`)."""
        with self._lock:
            worker = _Worker()
            self._workers.append(worker)
            return worker

    def _give_back(self, worker: _Worker) -> None:
        """Make ``worker`` idle again, or stop it if :meth:`close` let it go during its read."""
        with self._lock:
            if worker in self._workers:
                self._idle.append(worker)
                return
        worker.stop()

    def _drop(self, worker: _Worker) -> None:
        with self._lock:
            if worker in self._workers:
                self._workers.remove(worker)
        worker.stop()
