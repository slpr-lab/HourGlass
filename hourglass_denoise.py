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
# Two parts of this file are adapted from other projects and remain under their licences:
#
# 1. The processing around the DeepFilterNet3 graphs (its constants, _vorbis_window, _analysis, _synthesis,
#    _features, _shift and _Dfn3) follows DeepFilterNet's libDF and the enhance.py, deepfilternet3.py and
#    multiframe.py modules of its df package (https://github.com/Rikorose/DeepFilterNet).
#    Copyright (c) 2021 Hendrik Schröter. DeepFilterNet is dual-licensed under the MIT License or the Apache
#    License 2.0, at your option; both texts are in dfn3/LICENSE-MIT and dfn3/LICENSE-APACHE of this
#    repository. The MIT License's notice:
#
#    Permission is hereby granted, free of charge, to any person obtaining a copy of
#    this software and associated documentation files (the "Software"), to deal in
#    the Software without restriction, including without limitation the rights to
#    use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
#    the Software, and to permit persons to whom the Software is furnished to do so,
#    subject to the following conditions:
#
#    The above copyright notice and this permission notice shall be included in all
#    copies or substantial portions of the Software.
#
#    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
#    FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
#    COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
#    IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
#    CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
# 2. resample is a copy of torchaudio.functional.resample at its default settings (the "sinc_interp_hann"
#    kernel of _get_sinc_resample_kernel and _apply_sinc_resample_kernel), from torchaudio
#    (https://github.com/pytorch/audio), under this licence:
#
#    BSD 2-Clause License
#
#    Copyright (c) 2017 Facebook Inc. (Soumith Chintala),
#    All rights reserved.
#
#    Redistribution and use in source and binary forms, with or without
#    modification, are permitted provided that the following conditions are met:
#
#    * Redistributions of source code must retain the above copyright notice, this
#      list of conditions and the following disclaimer.
#
#    * Redistributions in binary form must reproduce the above copyright notice,
#      this list of conditions and the following disclaimer in the documentation
#      and/or other materials provided with the distribution.
#
#    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
#    AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#    DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#    FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#    DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#    SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
#    CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
#    OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""Reference denoising for speech synthesis: DeepFilterNet3 on the reference recording (``ref_denoise=True``).

The option is off by default. With it, the processor's
``prepare_tts`` reads the reference at its own sample rate (soundfile, the mean of its channels) and cleans it
(:func:`denoise_reference`):

1. a reference quieter than -23 dBFS RMS is raised to that level, so that DeepFilterNet3 does not take a
   quiet, distant voice for noise (a reference at or above it, or a silent one, keeps its level);
2. it is resampled to 48 kHz, DeepFilterNet3's rate, with :func:`resample` (torchaudio's windowed-sinc
   resampler at its defaults);
3. DeepFilterNet3 removes noise, at most 15 dB of it (``atten_lim_db``);
4. it is resampled to 24 kHz the same way;
5. the gain of step 1 is divided back out, and the samples are clipped to [-1, 1].

The processor writes the result to a temporary 24 kHz 16-bit PCM wav file, which every later read of the
reference uses (the codec's encode, the silero speech share and the voiced fallback), and deletes the file
before ``prepare_tts`` returns. The reference transcript is used as given.

DeepFilterNet3 runs from the DeepFilterNet project's own ONNX graphs, included unchanged in ``dfn3/`` of the
model repository, with onnxruntime on the CPU. The files are found like the repository's other files, each
checked against its sha256 (:func:`load_weights`); the three inference sessions are built once per process.
The steps around the graphs (the short-time transforms, the features and the deep filter) are numpy code
here. onnxruntime is a requirement of the processor in any case, since it also runs the Silero VAD of the
default speech-share length rule.
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import onnxruntime
import torch
from transformers.utils import cached_file

from .hourglass_audio import CODEC_RATE

__all__ = [
    "ATTEN_DB",
    "MODEL_RATE",
    "Denoiser",
    "NORM_DBFS",
    "WEIGHTS_SHA256",
    "WEIGHT_FOLDER",
    "denoise_reference",
    "gain_to",
    "load_weights",
    "onnx_denoiser",
    "resample",
]

NORM_DBFS = -23.0  # a quieter reference is raised to this RMS level before denoising, and lowered after
ATTEN_DB = 15.0  # DeepFilterNet3's atten_lim_db: the most it may take away, in dB
MODEL_RATE = 48_000  # DeepFilterNet3's sample rate
WEIGHT_FOLDER = "dfn3"  # the folder of the model repository holding the ONNX graphs
# The three graphs, unchanged from models/DeepFilterNet3_onnx.tar.gz of DeepFilterNet.
WEIGHTS_SHA256 = {
    "enc.onnx": "7c5399d3da8a50ebef1c1a0ae421b33376aa5e45d0e92df16da7e83c9c131916",
    "erb_dec.onnx": "ab669a1d10afe20911728b33053a452071042317a90581092b325da7b2f9d895",
    "df_dec.onnx": "23114ce3b0f6464b763ee62f7bb8aab6b2a129a21eabd5bcfe59413db05f278a",
}

Denoiser = Callable[[np.ndarray, float], np.ndarray]


# ---------------------------------------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------------------------------------


def gain_to(audio: np.ndarray, norm_dbfs: float) -> float:
    """The linear gain that raises a clip quieter than ``norm_dbfs`` RMS to that level; only upwards.

    Args:
        audio: The clip, any shape.
        norm_dbfs: The target RMS in dBFS (a negative number).
    Returns:
        Greater than 1.0 for a clip below the target; exactly 1.0 for one at or above it, for a silent clip
        and for an empty one.
    """
    samples = np.asarray(audio, dtype=np.float64).reshape(-1)  # (N,)
    if samples.size == 0:
        return 1.0
    rms = float(np.sqrt(np.mean(samples**2)))
    target = 10.0 ** (norm_dbfs / 20.0)
    if rms <= 0.0 or rms >= target:
        return 1.0
    return target / rms


def denoise_reference(audio: np.ndarray, rate: int, denoiser: Denoiser) -> np.ndarray:
    """A reference recording cleaned by DeepFilterNet3, at 24 kHz and at the level it came in with.

    Args:
        audio: The reference at its own rate, mono. Shape: (T,)
        rate: Its sample rate.
        denoiser: ``denoiser(x, atten_db) -> y``, mono float32 at 48 kHz in and out (:func:`onnx_denoiser`).
    Returns:
        float32 samples at 24 kHz, clipped to [-1, 1]; an empty clip comes back empty. Shape:
        (ceil(N48 / 2),), where N48 = ceil(T * 48000 / rate)
    """
    mono = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)  # (T,)
    if mono.size == 0:
        return mono
    gain = np.float32(gain_to(mono, NORM_DBFS))
    at_model = resample(torch.from_numpy(mono * gain), rate, MODEL_RATE).numpy()  # (N48,)
    denoised = np.ascontiguousarray(denoiser(at_model, ATTEN_DB), dtype=np.float32).reshape(-1)  # (N48,)
    out = resample(torch.from_numpy(denoised), MODEL_RATE, CODEC_RATE).numpy() / gain  # (N24,)
    return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)


def resample(waveform: torch.Tensor, orig_freq: int, new_freq: int) -> torch.Tensor:
    """``torchaudio.functional.resample(waveform, orig_freq, new_freq)`` at its defaults (see the header).

    Windowed-sinc interpolation with a Hann window, ``lowpass_filter_width`` 6 and ``rolloff`` 0.99, the
    kernel built in the waveform's dtype.

    Args:
        waveform: Floating-point samples. Shape: (..., T)
        orig_freq: Their rate, a positive integer.
        new_freq: The rate wanted, a positive integer.
    Returns:
        The resampled samples; ``waveform`` itself when the rates are equal.
        Shape: (..., ceil(T * new_freq / orig_freq))
    """
    lowpass_filter_width, rolloff = 6, 0.99
    if orig_freq <= 0 or new_freq <= 0:
        raise ValueError("Original frequency and desired frequency should be positive")
    if orig_freq == new_freq:
        return waveform
    if not waveform.is_floating_point():
        raise TypeError(f"Expected floating point type for waveform tensor, but received {waveform.dtype}.")
    gcd = math.gcd(int(orig_freq), int(new_freq))
    orig = int(orig_freq) // gcd
    new = int(new_freq) // gcd

    # _get_sinc_resample_kernel
    base_freq = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    dtype = waveform.dtype
    idx = torch.arange(-width, width + orig, dtype=dtype)[None, None] / orig
    t = torch.arange(0, -new, -1, dtype=dtype)[:, None, None] / new + idx
    t *= base_freq
    t = t.clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t *= math.pi
    scale = base_freq / orig
    kernels = torch.where(t == 0, torch.tensor(1.0).to(t), t.sin() / t)
    kernels *= window * scale

    # _apply_sinc_resample_kernel
    shape = waveform.size()
    flat = waveform.view(-1, shape[-1])
    num_wavs, length = flat.shape
    flat = torch.nn.functional.pad(flat, (width, width + orig))
    resampled = torch.nn.functional.conv1d(flat[:, None], kernels, stride=orig)
    resampled = resampled.transpose(1, 2).reshape(num_wavs, -1)
    target_length = torch.ceil(torch.as_tensor(new * length / orig)).long()
    resampled = resampled[..., :target_length]
    return resampled.view(shape[:-1] + resampled.shape[-1:])


# ---------------------------------------------------------------------------------------------------------
# DeepFilterNet3: the steps around the ONNX graphs
# ---------------------------------------------------------------------------------------------------------

_N_FFT = 960  # 20 ms window at 48 kHz
_HOP = 480  # 10 ms hop
_NB_DF = 96  # bins the deep filter acts on (up to 4.8 kHz)
_DF_ORDER = 5  # taps of the deep filter
_DF_LOOKAHEAD = 2  # frames of lookahead of the deep filter
_CONV_LOOKAHEAD = 2  # frames the features are shifted earlier
_ALPHA = 0.99  # the features' normalisation decay: round(exp(-hop / rate / 1.0), 3)
# Bins per ERB band at 48 kHz, 960-point FFT, 32 bands of at least 2 bins (481 bins in all).
_ERB_WIDTHS = np.array([2] * 13 + [5, 5, 7, 7, 8, 10, 12, 13, 15, 18, 20, 24, 28, 31, 37, 42, 50, 56, 67])


def _vorbis_window(n: int = _N_FFT) -> np.ndarray:
    i = np.arange(n, dtype=np.float64)
    s = np.sin(0.5 * np.pi * (i + 0.5) / (n // 2))
    return np.sin(0.5 * np.pi * s * s).astype(np.float32)


_WINDOW = _vorbis_window()
_WNORM = np.float32(1.0 / (_N_FFT**2 / (2 * _HOP)))


def _analysis(x: np.ndarray) -> np.ndarray:
    """libDF's frame analysis over a whole signal. Shape: (L,) -> (L // 480, 481)"""
    k = len(x) // _HOP
    xp = np.concatenate([np.zeros(_N_FFT - _HOP, np.float32), x[: k * _HOP]])
    idx = np.arange(_N_FFT)[None, :] + _HOP * np.arange(k)[:, None]
    return (np.fft.rfft(xp[idx] * _WINDOW, axis=-1) * _WNORM).astype(np.complex64)


def _synthesis(spec: np.ndarray) -> np.ndarray:
    """libDF's frame synthesis: unnormalised inverse FFT, window, overlap-add. Shape: (F, 481) -> (F*480,)"""
    y = (np.fft.irfft(spec, n=_N_FFT, axis=-1) * _N_FFT).astype(np.float32) * _WINDOW
    out = y[:, :_HOP].copy()
    out[1:] += y[:-1, _HOP:]
    return out.reshape(-1)


def _features(spec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DeepFilterNet's ERB and complex features with their running normalisation.

    Shapes: spec (F, 481) -> ERB features (F, 32) float32, complex features (F, 96) complex64.
    """
    power = spec.real**2 + spec.imag**2
    edges = np.concatenate([[0], np.cumsum(_ERB_WIDTHS)])
    erb = np.stack(
        [power[:, a:b].mean(axis=1) for a, b in zip(edges[:-1], edges[1:], strict=True)], axis=1
    )
    erb = 10.0 * np.log10(erb + 1e-10)
    s = np.linspace(-60.0, -90.0, len(_ERB_WIDTHS), dtype=np.float32)
    feat_erb = np.empty_like(erb, dtype=np.float32)
    for t in range(erb.shape[0]):
        s = erb[t] * (1 - _ALPHA) + s * _ALPHA
        feat_erb[t] = (erb[t] - s) / 40.0
    low = spec[:, :_NB_DF]
    mag = np.abs(low)
    u = np.linspace(0.001, 0.0001, _NB_DF, dtype=np.float32)
    feat_spec = np.empty_like(low)
    for t in range(low.shape[0]):
        u = mag[t] * (1 - _ALPHA) + u * _ALPHA
        feat_spec[t] = low[t] / np.sqrt(u)
    return feat_erb.astype(np.float32), feat_spec


def _shift(a: np.ndarray) -> np.ndarray:
    """The features moved ``_CONV_LOOKAHEAD`` frames earlier, zeros at the end. Shape: (1, C, F, D)"""
    return np.concatenate([a[:, :, _CONV_LOOKAHEAD:], np.zeros_like(a[:, :, :_CONV_LOOKAHEAD])], axis=2)


class _Dfn3:
    """DeepFilterNet3 on a whole 48 kHz clip, as ``df.enhance.enhance(..., pad=True)`` runs it."""

    def __init__(self, sessions: Mapping[str, Any]) -> None:
        self.enc = sessions["enc.onnx"]
        self.erb_dec = sessions["erb_dec.onnx"]
        self.df_dec = sessions["df_dec.onnx"]

    def __call__(self, audio48: np.ndarray, atten_lim_db: float) -> np.ndarray:
        """Shape: (N,) float32 at 48 kHz -> (N,) float32 at 48 kHz."""
        orig = len(audio48)
        x = np.concatenate([audio48.astype(np.float32), np.zeros(_N_FFT, np.float32)])
        spec = _analysis(x)  # (F, 481)
        frames = spec.shape[0]
        fe, fs = _features(spec)
        feat_erb = fe[None, None]  # (1, 1, F, 32)
        feat_spec = np.stack([fs.real, fs.imag])[None].astype(np.float32)  # (1, 2, F, 96)
        e0, e1, e2, e3, emb, c0, _ = self.enc.run(
            None, {"feat_erb": _shift(feat_erb), "feat_spec": _shift(feat_spec)}
        )
        (m,) = self.erb_dec.run(None, {"emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0})
        coefs = self.df_dec.run(None, {"emb": emb, "c0": c0})[0]  # (1, F, 96, 10)
        spec_e = spec * np.repeat(m[0, 0], _ERB_WIDTHS, axis=-1)  # ERB gains on the noisy spectrum
        c = coefs[0].reshape(frames, _NB_DF, _DF_ORDER, 2)
        c = c[..., 0] + 1j * c[..., 1]
        lowp = np.pad(spec[:, :_NB_DF], ((_DF_ORDER - 1 - _DF_LOOKAHEAD, _DF_LOOKAHEAD), (0, 0)))
        # The deep filter, on the noisy spectrum.
        spec_e[:, :_NB_DF] = sum(lowp[n : n + frames] * c[:, :, n] for n in range(_DF_ORDER))
        if atten_lim_db is not None and abs(atten_lim_db) > 0:
            lim = 10 ** (-abs(atten_lim_db) / 20)
            spec_e = spec * lim + spec_e * (1 - lim)
        y = _synthesis(spec_e.astype(np.complex64))
        d = _N_FFT - _HOP
        return y[d : orig + d]


# ---------------------------------------------------------------------------------------------------------
# Weights and sessions
# ---------------------------------------------------------------------------------------------------------

_SESSIONS: dict[str, Any] = {}
_SESSIONS_LOCK = threading.Lock()


def load_weights(repo: str, hub: Mapping[str, Any]) -> dict[str, bytes]:
    """The three ONNX graphs of ``dfn3/``, read like the repository's other files and checked by sha256.

    Args:
        repo: The Hub repository id or local folder the processor was loaded from.
        hub: The Hub options it was loaded with (``revision``, ``cache_dir``, ``token``, ...).
    Returns:
        ``{file name: bytes}`` for the names of :data:`WEIGHTS_SHA256`.
    Raises:
        RuntimeError: A file is missing, cannot be fetched (for example offline, with no cached copy), or
            is not the expected file; the message names the file and the repository. The reference is
            never used un-denoised instead.
    """
    out = {}
    for name, digest in WEIGHTS_SHA256.items():
        filename = f"{WEIGHT_FOLDER}/{name}"
        try:
            path = cached_file(repo, filename, **hub)
        except OSError as error:
            raise RuntimeError(
                f"ref_denoise=True needs {filename} from {repo}, which could not be read: {error}"
            ) from error
        if path is None:
            raise RuntimeError(f"ref_denoise=True needs {filename}, which {repo} does not have")
        with open(path, "rb") as handle:
            data = handle.read()
        got = hashlib.sha256(data).hexdigest()
        if got != digest:
            raise RuntimeError(
                f"{filename} of {repo} is not the expected file: sha256 {got}, expected {digest}"
            )
        out[name] = data
    return out


def onnx_denoiser(weights: Mapping[str, bytes]) -> Denoiser:
    """DeepFilterNet3 as ``denoiser(x, atten_db) -> y`` (48 kHz mono float32), run with onnxruntime.

    The three sessions run on the CPU (up to 4 threads each) and are built once per process, from the first
    weights given; :func:`load_weights` checks every set of weights against the same digests.

    Args:
        weights: From :func:`load_weights`.
    Returns:
        The denoiser.
    """
    with _SESSIONS_LOCK:
        if not _SESSIONS:
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = min(4, os.cpu_count() or 1)
            options.inter_op_num_threads = 1
            built = {
                name: onnxruntime.InferenceSession(weights[name], options, providers=["CPUExecutionProvider"])
                for name in WEIGHTS_SHA256
            }
            _SESSIONS.update(built)
        return _Dfn3(_SESSIONS)
