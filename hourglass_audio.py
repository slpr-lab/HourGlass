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
# Three parts of this file are adapted from other projects and remain under their licences:
#
# 1. decode_audio_16k is adapted from faster_whisper.audio.decode_audio and its helpers, from faster-whisper
#    (https://github.com/SYSTRAN/faster-whisper), under this licence:
#
#    MIT License
#
#    Copyright (c) 2023 SYSTRAN
#
#    Permission is hereby granted, free of charge, to any person obtaining a copy
#    of this software and associated documentation files (the "Software"), to deal
#    in the Software without restriction, including without limitation the rights
#    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#    copies of the Software, and to permit persons to whom the Software is
#    furnished to do so, subject to the following conditions:
#
#    The above copyright notice and this permission notice shall be included in all
#    copies or substantial portions of the Software.
#
#    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#    SOFTWARE.
#
# 2. compact_silence follows the edge trim of OmniVoice's prompt preprocessing (omnivoice/utils/audio.py and
#    omnivoice/models/omnivoice.py of https://github.com/k2-fsa/OmniVoice), Copyright 2026 Xiaomi Corp.
#    (authors: Han Zhu), licensed under the Apache License, Version 2.0.
#
# 3. SileroVAD and timestamps_from_probs are adapted from Silero VAD
#    (https://github.com/snakers4/silero-vad) at commit fba061dc5559f696e62171e9a0741782b0fdc23c (tag v6.0):
#    the state handling of OnnxWrapper and get_speech_timestamps in src/silero_vad/utils_vad.py, under this
#    licence:
#
#    MIT License
#
#    Copyright (c) 2020-present Silero Team
#
#    Permission is hereby granted, free of charge, to any person obtaining a copy
#    of this software and associated documentation files (the "Software"), to deal
#    in the Software without restriction, including without limitation the rights
#    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#    copies of the Software, and to permit persons to whom the Software is
#    furnished to do so, subject to the following conditions:
#
#    The above copyright notice and this permission notice shall be included in all
#    copies or substantial portions of the Software.
#
#    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#    SOFTWARE.
"""Audio front and back end of HourGlass: reading references, and finishing generated speech.

Front end (speech synthesis). A reference recording is read three ways, each with the reader whose
samples its consumer expects:

- :func:`load_wav_24k` (soundfile, channel mean, librosa resampling) gives the 24 kHz samples the codec
  encodes;
- :func:`decode_audio_16k` (PyAV) gives the 16 kHz samples silero VAD reads in :func:`speech_ratio`, the
  share of the reference that is speech, from which the length rule reads the speaking rate;
- :func:`load_wav_16k` (``librosa.load``) gives the 16 kHz samples pYIN reads in
  :func:`voiced_fraction_fallback`, which raises the speech share of a whispered reference that silero
  hears little of.

Silero VAD (:class:`SileroVAD`) runs Silero VAD's v6.0 model, ``silero_vad/silero_vad_16k_op15.onnx`` of the
model repository, with onnxruntime. The processor reads that file, checks it and passes the loaded model to
:func:`speech_ratio`.

Back end (speech synthesis). Each generated sequence is decoded; the segments of a split text are joined
(:func:`assemble_segments`); an output over 30 seconds loses its silent tail (:func:`trim_long_tail`); and a
short stretch of digital silence is appended (:func:`pad_tail`).

Front end (speech recognition). A recording longer than the longest input is cut inside its pauses
(:func:`pause_cuts`).

Every waveform here is a 1-D float32 numpy array. All imports are at the top, so a missing audio package
fails when the processor is loaded rather than halfway through a call.
"""

from __future__ import annotations

import io
import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import av
import librosa
import numpy as np
import onnxruntime
import soundfile
from pydub import AudioSegment
from pydub.silence import detect_leading_silence

__all__ = [
    "SileroVAD",
    "VadOptions",
    "VoicedFallback",
    "assemble_segments",
    "compact_silence",
    "decode_audio_16k",
    "get_speech_timestamps",
    "load_wav_16k",
    "load_wav_24k",
    "pad_tail",
    "pause_cuts",
    "speech_ratio",
    "timestamps_from_probs",
    "trim_long_tail",
    "voiced_fraction_fallback",
]

CODEC_RATE = 24_000  # the codec's sample rate
SAMPLES_PER_FRAME = 1920  # one 80 ms codec frame at 24 kHz
VAD_RATE = 16_000  # silero's sample rate


# ---------------------------------------------------------------------------------------------------------
# Reading a reference
# ---------------------------------------------------------------------------------------------------------


def load_wav_24k(path: str) -> np.ndarray:
    """Read an audio file as 24 kHz mono float32: soundfile, the mean of the channels, librosa resampling.

    Args:
        path: An audio file soundfile can read (wav, flac, ogg, ...).
    Returns:
        The samples. Shape: (T,)
    """
    data, rate = soundfile.read(path, dtype="float32", always_2d=True)  # (T, C)
    mono = data.mean(axis=1)
    if rate != CODEC_RATE:
        mono = librosa.resample(mono, orig_sr=rate, target_sr=CODEC_RATE)
    return mono


def load_wav_16k(path: str) -> np.ndarray:
    """Read an audio file as ``librosa.load(path, sr=16000)`` reads it: mono float32 at 16 kHz.

    Args:
        path: An audio file librosa can read.
    Returns:
        The samples. Shape: (T,)
    """
    audio, _ = librosa.load(path, sr=VAD_RATE)
    return np.asarray(audio, dtype=np.float32)


def decode_audio_16k(path: str) -> np.ndarray:
    """Decode an audio file to 16 kHz mono float32 with PyAV, as faster-whisper's ``decode_audio`` does.

    The decode, the frame grouping and the int16 resampling follow ``faster_whisper.audio.decode_audio``
    (MIT licence); the garbage collection that function runs after every call is left out, as it only
    costs time. These are the samples silero VAD reads in :func:`speech_ratio`.

    Args:
        path: An audio file PyAV can open.
    Returns:
        The samples, in [-1, 1). Shape: (T,)
    """

    def skip_invalid(frames: Iterable[Any]) -> Iterator[Any]:
        iterator = iter(frames)
        while True:
            try:
                yield next(iterator)
            except StopIteration:
                break
            except av.error.InvalidDataError:
                continue

    def grouped(frames: Iterable[Any], num_samples: int) -> Iterator[Any]:
        fifo = av.audio.fifo.AudioFifo()
        for frame in frames:
            frame.pts = None  # the FIFO would otherwise check timestamps
            fifo.write(frame)
            if fifo.samples >= num_samples:
                yield fifo.read()
        if fifo.samples > 0:
            yield fifo.read()

    def resampled(frames: Iterable[Any], resampler: Any) -> Iterator[Any]:
        for frame in itertools.chain(frames, [None]):  # None flushes the resampler
            yield from resampler.resample(frame)

    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=VAD_RATE)
    buffer = io.BytesIO()
    dtype = None  # stays None for a file without audio frames, which gives an empty array
    with av.open(path, mode="r", metadata_errors="ignore") as container:
        frames = resampled(grouped(skip_invalid(container.decode(audio=0)), 500_000), resampler)
        for frame in frames:
            array = frame.to_ndarray()
            dtype = array.dtype
            buffer.write(array)
    del resampler
    audio = np.frombuffer(buffer.getbuffer(), dtype=dtype)  # (T,) int16
    return audio.astype(np.float32) / 32768.0


def speech_ratio(path: str, silero: SileroVAD) -> float:
    """The share of a reference recording that silero VAD calls speech.

    The length rule reads the reference's speaking rate from its speech frames only; a reference padded
    with silence would otherwise read slow and over-allot the target. silero runs with the default
    :class:`VadOptions` on :func:`decode_audio_16k`'s samples.

    Args:
        path: The reference audio file.
        silero: The loaded Silero VAD model.
    Returns:
        Speech seconds over total seconds, in (0, 1]; 1.0 for an empty file or when no speech is found, so
        an unreadable reference keeps the whole length.
    """
    audio = decode_audio_16k(path)
    if len(audio) == 0:
        return 1.0
    segments = get_speech_timestamps(silero, audio, VadOptions())
    speech = sum(s["end"] - s["start"] for s in segments)
    return speech / len(audio) if speech else 1.0


# ---------------------------------------------------------------------------------------------------------
# Silero VAD
# ---------------------------------------------------------------------------------------------------------

_WINDOW = 512  # samples per speech probability at 16 kHz
_CONTEXT = 64  # samples of the window before that the model reads in front of each window


@dataclass(frozen=True)
class VadOptions:
    """Options of :func:`get_speech_timestamps`; the defaults are those of ``faster_whisper.vad``.

    Attributes:
        threshold: A window is speech when its probability is at least this.
        neg_threshold: Inside a segment, a window below this starts a silence; ``None`` means
            ``max(threshold - 0.15, 0.01)``.
        min_speech_duration_ms: Segments this long or shorter are dropped.
        min_silence_duration_ms: A silence ends its segment once it has lasted this long.
        speech_pad_ms: Each segment is widened by this much on both sides; two segments closer than twice
            this each take half the gap between them.
    """

    threshold: float = 0.5
    neg_threshold: float | None = None
    min_speech_duration_ms: int = 0
    min_silence_duration_ms: int = 2000
    speech_pad_ms: int = 400


class SileroVAD:
    """Silero VAD's v6.0 model, run with onnxruntime on the CPU with one inter-op and one intra-op thread.

    Args:
        model: The ONNX model, as bytes or a file path (the processor passes the checked bytes of
            ``silero_vad/silero_vad_16k_op15.onnx``).
    """

    def __init__(self, model: bytes | str) -> None:
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 4  # fatal errors only
        self.session = onnxruntime.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def speech_probs(self, audio: np.ndarray) -> np.ndarray:
        """Speech probability of each 512-sample window of 16 kHz audio.

        The model reads one window at a time behind the last 64 samples of the window before it (zeros
        before the first), with its recurrent state carried from window to window, as Silero VAD's
        OnnxWrapper runs it. The windows are framed as ``faster_whisper.vad`` frames them: the audio is
        padded with ``512 - n % 512`` zeros (a whole window of them when ``n`` is a multiple of 512), and the
        last 64 samples of the last window are set to zero before the model reads them.

        Args:
            audio: Mono samples at 16 kHz. Not modified. Shape: (n,)
        Returns:
            float32 probabilities, one per window. Shape: (n // 512 + 1,)
        """
        padded = np.pad(np.asarray(audio, dtype=np.float32), (0, _WINDOW - len(audio) % _WINDOW))
        windows = padded.reshape(-1, _WINDOW)  # (W, 512), a view of the padded copy
        windows[-1, -_CONTEXT:] = 0.0
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros(_CONTEXT, dtype=np.float32)
        rate = np.array(VAD_RATE, dtype=np.int64)
        probs = np.empty(len(windows), dtype=np.float32)
        for i, window in enumerate(windows):
            feed = {"input": np.concatenate([context, window])[None], "state": state, "sr": rate}  # (1, 576)
            out, state = self.session.run(None, feed)
            probs[i] = out[0, 0]
            context = window[-_CONTEXT:]
        return probs


def timestamps_from_probs(
    probs: np.ndarray, audio_length_samples: int, options: VadOptions
) -> list[dict[str, int]]:
    """Speech segments, in samples of 16 kHz audio, from its per-window speech probabilities.

    Silero VAD's segmentation with no limit on a segment's length. A segment starts at a window at or above
    ``threshold``; a window below ``neg_threshold`` starts a silence, which a window at or above
    ``threshold`` cancels, and a silence that lasts ``min_silence_duration_ms`` ends the segment where it
    began. A segment still open at the end runs to the end of the audio. Segments of
    ``min_speech_duration_ms`` or shorter are dropped, and the rest are padded by ``speech_pad_ms``. The
    probabilities are compared in their own float32.

    Args:
        probs: One probability per 512-sample window, as :meth:`SileroVAD.speech_probs` gives them.
        audio_length_samples: Length of the audio before padding.
        options: The thresholds and durations.
    Returns:
        ``{"start": s, "end": e}`` per segment, in order.
    """
    threshold = options.threshold
    neg_threshold = options.neg_threshold
    if neg_threshold is None:
        neg_threshold = max(threshold - 0.15, 0.01)
    min_speech_samples = VAD_RATE * options.min_speech_duration_ms / 1000
    speech_pad_samples = VAD_RATE * options.speech_pad_ms / 1000
    min_silence_samples = VAD_RATE * options.min_silence_duration_ms / 1000

    triggered = False
    speeches: list[dict[str, int]] = []
    current: dict[str, int] = {}
    temp_end = 0  # where the silence inside the current segment began; 0 while there is none
    for i, prob in enumerate(probs):
        if prob >= threshold and temp_end:
            temp_end = 0
        if prob >= threshold and not triggered:
            triggered = True
            current["start"] = _WINDOW * i
            continue
        if prob < neg_threshold and triggered:
            if not temp_end:
                temp_end = _WINDOW * i
            if _WINDOW * i - temp_end < min_silence_samples:
                continue
            current["end"] = temp_end
            if current["end"] - current["start"] > min_speech_samples:
                speeches.append(current)
            current = {}
            temp_end = 0
            triggered = False
    if current and audio_length_samples - current["start"] > min_speech_samples:
        current["end"] = audio_length_samples
        speeches.append(current)

    for i, speech in enumerate(speeches):
        if i == 0:
            speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
        if i != len(speeches) - 1:
            silence = speeches[i + 1]["start"] - speech["end"]
            if silence < 2 * speech_pad_samples:
                speech["end"] += int(silence // 2)
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - silence // 2))
            else:
                speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - speech_pad_samples))
        else:
            speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))
    return speeches


def get_speech_timestamps(
    silero: SileroVAD, audio: np.ndarray, options: VadOptions | None = None, sampling_rate: int = VAD_RATE
) -> list[dict[str, int]]:
    """Speech segments of 16 kHz audio, in samples (:meth:`SileroVAD.speech_probs`, then
    :func:`timestamps_from_probs`).

    Args:
        silero: The loaded Silero VAD model.
        audio: Mono samples at 16 kHz. Shape: (n,)
        options: The thresholds and durations; the defaults of :class:`VadOptions` when ``None``.
        sampling_rate: The audio's sample rate, which must be 16000.
    Returns:
        ``{"start": s, "end": e}`` per segment, in order.
    Raises:
        ValueError: ``sampling_rate`` is not 16000.
    """
    if sampling_rate != VAD_RATE:
        raise ValueError(f"Silero VAD runs here on {VAD_RATE} Hz audio only, got {sampling_rate} Hz")
    return timestamps_from_probs(silero.speech_probs(audio), len(audio), options or VadOptions())


# ---------------------------------------------------------------------------------------------------------
# Voiced fallback
# ---------------------------------------------------------------------------------------------------------

_FALLBACK_GATE = 0.6  # measured only when silero hears less than this share as speech
_ACTIVE_REL_RMS = 0.01  # a frame is active above 1 % of the loudest frame's RMS (-40 dB)
_PYIN_FRAME = 1024
_PYIN_HOP = 256
_PYIN_FMIN = 60.0
_PYIN_FMAX = 500.0


@dataclass(frozen=True)
class VoicedFallback:
    """The voiced-fallback decision for one reference.

    Attributes:
        silero_ratio: The speech share silero gave.
        active_fraction: Share of frames above the energy gate; ``None`` when silero's share was high
            enough that nothing was measured.
        voiced_fraction: Share of the active frames that pYIN calls voiced; ``None`` likewise.
        fired: Whether the active share replaces silero's.
    """

    silero_ratio: float
    active_fraction: float | None
    voiced_fraction: float | None
    fired: bool

    @property
    def ratio(self) -> float:
        """The speech share the length rule reads."""
        return self.active_fraction if self.fired and self.active_fraction is not None else self.silero_ratio


def _voicing_fractions(audio: np.ndarray) -> tuple[float, float]:
    """Energy-active share of all frames, and pYIN-voiced share of the active frames, of 16 kHz audio."""
    rms = librosa.feature.rms(y=audio, frame_length=_PYIN_FRAME, hop_length=_PYIN_HOP)[0]
    active = rms > rms.max() * _ACTIVE_REL_RMS
    _, voiced_flag, _ = librosa.pyin(
        audio, fmin=_PYIN_FMIN, fmax=_PYIN_FMAX, sr=VAD_RATE, frame_length=_PYIN_FRAME, hop_length=_PYIN_HOP
    )
    n = min(len(voiced_flag), len(active))
    on = active[:n]
    voiced = float(voiced_flag[:n][on].mean()) if on.any() else 0.0
    return float(active.mean()), voiced


def voiced_fraction_fallback(
    silero_ratio: float, load_16k: Callable[[], np.ndarray], *, threshold: float
) -> VoicedFallback:
    """Raise the speech share of a reference that is mostly unvoiced, such as a whisper.

    silero hears little of a whispered reference, so the length rule would read its speaking rate too fast
    and cut the target short. Only when silero's share is under 0.6 is a second question asked: of the
    frames whose RMS is above 1 % of the loudest frame's, what share does pYIN (60-500 Hz) call voiced? When
    that share is under ``threshold`` and the energy-active share is larger than silero's, the active share
    is used instead. The fallback only ever raises the share.

    Args:
        silero_ratio: The reference's speech share from :func:`speech_ratio`.
        load_16k: Returns the reference as 16 kHz mono samples (:func:`load_wav_16k`); called only when the
            measurement runs, since pYIN is slow.
        threshold: The voiced share under which the fallback fires, in (0, 1].
    Returns:
        The decision; its ``ratio`` is the share the length rule reads.
    Raises:
        ValueError: ``threshold`` is outside (0, 1].
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    if silero_ratio >= _FALLBACK_GATE:
        return VoicedFallback(silero_ratio, None, None, False)
    active, voiced = _voicing_fractions(load_16k())
    return VoicedFallback(silero_ratio, active, voiced, voiced < threshold and active > silero_ratio)


# ---------------------------------------------------------------------------------------------------------
# Joining the segments of a split text
# ---------------------------------------------------------------------------------------------------------

_SILENCE_DBFS = -50.0  # pydub's silence threshold, on a copy raised to at least RMS 0.1
_EDGE_LEAD_MS = 100  # leading silence a segment keeps before it is joined
_EDGE_TRAIL_MS = 200  # trailing silence a segment keeps before it is joined
_CROSSFADE_MS = 100


def compact_silence(wav: np.ndarray, sr: int, *, lead_ms: int, trail_ms: int) -> np.ndarray:
    """Cut the silence at both ends of a waveform down to ``lead_ms`` before and ``trail_ms`` after the sound.

    Silence is pydub's: quieter than -50 dBFS, found with ``detect_leading_silence`` on an int16 copy whose
    level is first raised to RMS 0.1 when quieter (the thresholds of OmniVoice's prompt preprocessing).
    The copy only decides where to cut; the samples returned are the input's own. A waveform with nothing
    above the threshold comes back whole.

    Args:
        wav: Mono samples in [-1, 1). Shape: (T,)
        sr: Sample rate.
        lead_ms: Leading silence to keep, in milliseconds.
        trail_ms: Trailing silence to keep, in milliseconds.
    Returns:
        The trimmed samples, float32. Shape: (T',)
    """
    mono = np.asarray(wav, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return mono
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    gain = 0.1 / rms if 0.0 < rms < 0.1 else 1.0
    pcm = (mono * gain * 32768.0).clip(-32768, 32767).astype(np.int16)
    segment = AudioSegment(data=pcm.tobytes(), sample_width=2, frame_rate=sr, channels=1)
    lead = detect_leading_silence(segment, silence_threshold=_SILENCE_DBFS)
    if lead >= len(segment):  # nothing above the threshold
        return mono
    trail = detect_leading_silence(segment.reverse(), silence_threshold=_SILENCE_DBFS)
    start = int(max(0, lead - lead_ms) * sr / 1000)
    stop = len(mono) - int(max(0, trail - trail_ms) * sr / 1000)
    out = mono[start:stop]
    return out if out.size else mono


def _crossfade(wavs: Sequence[np.ndarray], sr: int, overlap_ms: int) -> np.ndarray:
    """Join waveforms end to end with an equal-power (cosine/sine) crossfade at each seam.

    A side shorter than the overlap is joined without a fade.
    """
    overlap = int(overlap_ms * sr / 1000)
    angle = np.linspace(0.0, np.pi / 2, overlap, dtype=np.float32)
    fade_out, fade_in = np.cos(angle), np.sin(angle)
    out = np.asarray(wavs[0], dtype=np.float32).reshape(-1).copy()
    for wav in wavs[1:]:
        nxt = np.asarray(wav, dtype=np.float32).reshape(-1)
        if overlap <= 0 or len(out) < overlap or len(nxt) < overlap:
            out = np.concatenate([out, nxt])
            continue
        seam = out[-overlap:] * fade_out + nxt[:overlap] * fade_in
        out = np.concatenate([out[:-overlap], seam, nxt[overlap:]])
    return out


def assemble_segments(wavs: Sequence[np.ndarray], sr: int) -> np.ndarray:
    """Join the decoded segments of a split text into one waveform.

    Each segment's edges are cut to 100 ms of leading and 200 ms of trailing silence
    (:func:`compact_silence`), and the segments are joined with 100 ms equal-power crossfades.

    Args:
        wavs: One waveform per segment, in order; at least one.
        sr: Their sample rate.
    Returns:
        The joined waveform, float32. Shape: (T,)
    Raises:
        ValueError: ``wavs`` is empty.
    """
    if not wavs:
        raise ValueError("assemble_segments needs at least one waveform")
    trimmed = [compact_silence(wav, sr, lead_ms=_EDGE_LEAD_MS, trail_ms=_EDGE_TRAIL_MS) for wav in wavs]
    return _crossfade(trimmed, sr, _CROSSFADE_MS)


# ---------------------------------------------------------------------------------------------------------
# Output tail
# ---------------------------------------------------------------------------------------------------------

_LONG_SECONDS = 30.0  # only outputs longer than this are trimmed
_TAIL_QUIET_DBFS = -70.0
_TAIL_BIN_MS = 10.0
_TAIL_FADE_MS = 5.0


def trim_long_tail(wav: np.ndarray, sr: int) -> np.ndarray:
    """Cut the silent tail of an output longer than 30 seconds, ending it with a 5 ms fade.

    The waveform is split into 10 ms bins counted back from its end; the trailing bins whose mean power is
    below -70 dBFS are removed, and the new end fades out linearly over 5 ms.

    Args:
        wav: Mono samples. Not modified. Shape: (T,)
        sr: Sample rate.
    Returns:
        The trimmed waveform in the input dtype, or ``wav`` itself when it is 30 seconds or shorter, wholly
        quiet, or does not end in a quiet bin.
    Raises:
        ValueError: ``wav`` is not 1-D or ``sr`` is not positive.
    """
    if wav.ndim != 1 or sr <= 0:
        raise ValueError("wav must be mono and sr must be positive")
    if len(wav) / sr <= _LONG_SECONDS:
        return wav
    frame = max(1, round(sr * _TAIL_BIN_MS / 1000))
    count = len(wav) // frame
    if not count:
        return wav
    # Bins are anchored at the end, so a partial bin at the start is left out; power is per bin in float64.
    blocks = wav[len(wav) - count * frame :].astype(np.float64).reshape(count, frame)
    power = np.mean(blocks * blocks, axis=1)
    active = np.flatnonzero(power >= 10 ** (_TAIL_QUIET_DBFS / 10))
    if not active.size:
        return wav
    stop = len(wav) - (count - int(active[-1]) - 1) * frame
    fade = round(sr * _TAIL_FADE_MS / 1000)
    if stop >= len(wav) or stop < fade:
        return wav
    out = wav[:stop].copy()
    out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def pad_tail(wav: np.ndarray, sr: int, ms: float) -> np.ndarray:
    """Append ``ms`` milliseconds of exact zeros to a waveform.

    Apply it last, after any trimming.

    Args:
        wav: Mono samples. Not modified. Shape: (T,)
        sr: Sample rate.
        ms: Length of the pad in milliseconds; 0 turns it off.
    Returns:
        ``wav`` itself when ``ms`` is 0 or rounds to no samples, otherwise a new array in the input dtype.
        Shape: (T + round(sr * ms / 1000),)
    Raises:
        ValueError: ``ms`` is not 0 and ``wav`` is not 1-D, ``sr`` is not positive, or ``ms`` is negative or
            not finite.
    """
    if ms == 0:
        return wav
    if wav.ndim != 1:
        raise ValueError("wav must be mono")
    if sr <= 0:
        raise ValueError(f"sr must be positive, got {sr}")
    if not np.isfinite(ms) or ms < 0:
        raise ValueError(f"ms must be a finite number >= 0, got {ms}")
    n = round(sr * ms / 1000)
    if not n:
        return wav
    return np.concatenate([wav, np.zeros(n, dtype=wav.dtype)])


# ---------------------------------------------------------------------------------------------------------
# Speech recognition: cutting long recordings at pauses
# ---------------------------------------------------------------------------------------------------------


def pause_cuts(
    wave: np.ndarray,
    sr: int,
    max_seconds: float,
    *,
    min_piece_seconds: float,
    min_pause_seconds: float,
    frame_seconds: float,
    pause_db: float,
    loudness_percentile: float,
) -> list[tuple[int, int]]:
    """Cut a recording into abutting pieces of ``min_piece_seconds`` to ``max_seconds``, inside its pauses.

    A recording that fits is one piece. A longer one becomes ``ceil(length / max_seconds)`` pieces, cut left
    to right; each cut lies in the window that keeps its piece within the bounds and leaves the pieces still
    to come room to fit.

    Frame energy is the mean square of ``frame_seconds`` frames in dB. A frame is quiet when it is more than
    ``pause_db`` below the recording's loudness (the ``loudness_percentile``-th percentile of the frame
    energies), and a pause is a run of quiet frames lying wholly inside the window (a run that crosses the
    window's edge does not count, so the recording's leading and trailing silence never takes a cut). A cut
    goes to the centre of, in order of preference,

    1. the pause of at least ``min_pause_seconds`` whose centre is nearest the window's middle (ties: the
       longer, then the earlier);
    2. the longest pause (ties: the centre nearest the middle, then the earlier);
    3. with no pause at all, the quietest frame outside the silences that cross the window's edges (same
       ties), or the window's middle when there is none.

    Args:
        wave: Mono samples. Shape: (n,)
        sr: Sample rate.
        max_seconds: Longest piece; at least twice ``min_piece_seconds``.
        min_piece_seconds: Shortest piece.
        min_pause_seconds: Shortest pause chosen by its position (rule 1).
        frame_seconds: Length of an energy frame.
        pause_db: How far below the loudness a quiet frame is.
        loudness_percentile: Percentile of the frame energies taken as the loudness.
    Returns:
        ``(start, end)`` sample spans in order, covering ``[0, n)``.
    Raises:
        ValueError: ``max_seconds`` is less than twice ``min_piece_seconds``, or that is not positive.
    """
    n = len(wave)
    longest, shortest = round(max_seconds * sr), math.ceil(min_piece_seconds * sr)
    if shortest < 1 or longest < 2 * shortest:
        raise ValueError(
            f"need 0 < 2 * min_piece_seconds <= max_seconds, got {min_piece_seconds} and {max_seconds}"
        )
    if n <= longest:
        return [(0, n)]
    hop = round(frame_seconds * sr)
    count = n // hop  # whole frames only; the last piece is long enough that the tail is never in a window
    power = np.square(np.asarray(wave[: count * hop], dtype=np.float64)).reshape(count, hop).mean(1)
    db = 10 * np.log10(power + 1e-10)  # (count,)
    quiet = db < np.percentile(db, loudness_percentile) - pause_db  # (count,)
    min_pause = round(min_pause_seconds * sr)
    cuts = [0]
    for left in range(math.ceil(n / longest) - 1, 0, -1):  # pieces still to come after this cut
        lo = max(cuts[-1] + shortest, n - left * longest)
        hi = min(cuts[-1] + longest, n - left * shortest)
        cuts.append(_cut(db, quiet, hop, lo, hi, min_pause))
    cuts.append(n)
    return list(zip(cuts[:-1], cuts[1:], strict=True))


def _quiet_runs(quiet: np.ndarray, first: int, last: int) -> Iterator[tuple[int, int]]:
    """Maximal quiet runs ``[i, j)`` inside frames ``[first, last)`` that do not continue past either end."""
    i = first
    while i < last:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < last and quiet[j]:
            j += 1
        if not (i == first and i > 0 and quiet[i - 1]) and not (j == last and j < len(quiet) and quiet[j]):
            yield i, j
        i = j


def _cut(db: np.ndarray, quiet: np.ndarray, hop: int, lo: int, hi: int, min_pause: int) -> int:
    """The cut inside samples ``[lo, hi]`` by the rules of :func:`pause_cuts` (``min_pause`` in samples)."""
    first, last = -(-lo // hop), hi // hop  # the frames wholly inside the window
    if first >= last:
        return (lo + hi) // 2
    middle2 = lo + hi  # twice the window's middle, so distances stay whole samples

    def off(i: int, j: int) -> int:
        """Twice the distance of the centre of frames ``[i, j)`` from the window's middle, in samples."""
        return abs((i + j) * hop - middle2)

    runs = list(_quiet_runs(quiet, first, last))
    long = [(i, j) for i, j in runs if (j - i) * hop >= min_pause]
    if long:
        i, j = min(long, key=lambda run: (off(*run), run[0] - run[1], run[0]))
    elif runs:
        i, j = min(runs, key=lambda run: (run[0] - run[1], off(*run), run[0]))
    else:
        loud = [f for f in range(first, last) if not quiet[f]]
        if not loud:
            return (lo + hi) // 2
        i = min(loud, key=lambda f: (float(db[f]), off(f, f + 1), f))
        j = i + 1
    return (i + j) * hop // 2
