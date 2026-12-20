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
"""transformers pipelines of HourGlass: text-to-speech and automatic speech recognition.

``config.json`` registers the two classes of this file under ``custom_pipelines``, so
``transformers.pipeline`` loads them from this repository when it is given ``trust_remote_code=True``:

- ``pipeline("text-to-speech", ...)`` and ``pipeline("text-to-audio", ...)`` give a
  :class:`HourGlassTextToSpeechPipeline`, which calls ``HourGlassModel.generate_speech``;
- ``pipeline("automatic-speech-recognition", ...)`` gives a :class:`HourGlassSpeechRecognitionPipeline`, which
  calls ``HourGlassModel.transcribe``.

A call hands its inputs and settings to that method, with the pipeline's processor, and returns the result in
the format of transformers' audio pipelines. Audio goes in as file paths (``str`` or ``os.PathLike``); an
array raises the model API's ``TypeError``. For example::

    tts = pipeline("text-to-speech", model=repo, trust_remote_code=True, dtype=torch.bfloat16, device="cuda")
    tts("The text to say.", ref_audio="reference.wav", ref_text="Words spoken in reference.wav.")
    # {"audio": float32 numpy array of shape (N,), "sampling_rate": 24000}

    asr = pipeline(
        "automatic-speech-recognition", model=repo, trust_remote_code=True, dtype=torch.bfloat16,
        device="cuda",
    )
    asr("speech.wav")  # {"text": "..."}

A list of texts, or of paths, gives a list of results in the order of the inputs.

The processor that ``pipeline()`` loads keeps the codec on the CPU until the pipeline moves it to the
pipeline's own device (``HourGlassProcessor.move_codec``); a processor given as ``processor=`` is used as it
is. Each ``pipeline(...)`` call that loads from a repository loads its own model (16.5 GB in bfloat16) and,
unless a processor is passed as ``processor=``, its own codec (7.1 GB in float32). To do both tasks with one
copy, use the model API with one model and one processor.
"""

from __future__ import annotations

import os
from typing import Any

from transformers import Pipeline

from .hourglass_audio import CODEC_RATE

__all__ = ["HourGlassSpeechRecognitionPipeline", "HourGlassTextToSpeechPipeline"]

_NO_BATCH_SIZE = (
    "batch_size is not a setting of speech recognition: transcribe batches the recordings by length itself"
)


class _HourGlassPipeline(Pipeline):
    """What both pipelines share: the processor is the only component ``pipeline()`` loads for them, and the
    codec of a processor it loaded is moved to the pipeline's device."""

    _load_processor = True
    _load_tokenizer = False
    _load_feature_extractor = False
    _load_image_processor = False
    _load_video_processor = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # pipeline() reads local_files_only for its own loads and hands it on here too: it is used already.
        kwargs.pop("local_files_only", None)
        if kwargs.get("num_workers") is not None:
            raise ValueError("num_workers is not used: each call goes to the model whole")
        super().__init__(*args, **kwargs)
        if self.processor is None:
            raise ValueError("the pipeline needs the model's HourGlassProcessor (processor=...)")
        # Only a processor pipeline() loaded and nothing placed yet; any other processor is used as it is.
        if getattr(self.processor, "_loaded_by_pipeline", False):
            self.processor.move_codec(self.device)

    def _sanitize_parameters(self, **settings: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        # The settings given to pipeline(...): defaults of every call, which the call's own settings override.
        return {}, settings, {}


class HourGlassTextToSpeechPipeline(_HourGlassPipeline):
    """Speech in the voice of a reference recording, through ``HourGlassModel.generate_speech``.

    Called as ``tts(text, ref_audio=..., ref_text=..., batch_size=None, **settings)``:

    - ``text``: the text to say, or a list of texts;
    - ``ref_audio``: the path of the reference recording; with a list of texts, one path for every text or a
      list of paths of the same length;
    - ``ref_text``: what is said in the reference; likewise one for every text or a list;
    - ``batch_size``: ``generate_speech``'s ``batch_size``, the requests per generation call; one given to the
      call wins over one given to ``pipeline(...)``, and with neither, ``generate_speech``'s default applies;
    - ``settings``: any other keyword of ``generate_speech`` (decoding settings, processor settings,
      ``runtime``, ``use_kernels``, ``ref_denoise``), passed on unchanged, so an unknown or invalid one raises
      the model API's error. Settings given to ``pipeline(...)`` apply to every call; the call's own win.

    Returns ``{"audio": samples, "sampling_rate": 24000}``, the samples a float32 numpy array of shape (N,),
    or for a list of texts a list of these in the order of the texts. Lists of different lengths raise
    ``ValueError`` before anything is read.
    """

    def __call__(  # type: ignore[override]
        self, text: Any, *, ref_audio: Any, ref_text: Any, batch_size: int | None = None, **settings: Any
    ) -> Any:
        if batch_size is None:
            batch_size = self._batch_size
        if batch_size is not None:
            settings["batch_size"] = batch_size
        request = self.preprocess(text, ref_audio=ref_audio, ref_text=ref_text)
        return self.postprocess(self._forward(request, **{**self._forward_params, **settings}))

    def preprocess(self, text: Any, *, ref_audio: Any, ref_text: Any) -> dict[str, Any]:  # type: ignore[override]
        """The request of ``generate_speech``: with a list of texts, a single reference is used for each."""
        if isinstance(text, (list, tuple)):
            if isinstance(ref_audio, (str, os.PathLike)):
                ref_audio = [ref_audio] * len(text)
            if isinstance(ref_text, str):
                ref_text = [ref_text] * len(text)
            lists = {"ref_audio": ref_audio, "ref_text": ref_text}
            lengths = {name: len(v) for name, v in lists.items() if isinstance(v, (list, tuple))}
            if any(n != len(text) for n in lengths.values()):
                raise ValueError(
                    f"ref_audio and ref_text must be one value or a list with one entry per text; got "
                    f"{len(text)} texts and {lengths}"
                )
        return {"ref_audio": ref_audio, "ref_text": ref_text, "text": text}

    def _forward(self, request: dict[str, Any], **settings: Any) -> Any:  # type: ignore[override]
        return self.model.generate_speech(self.processor, **request, **settings)

    def postprocess(self, speech: Any) -> Any:  # type: ignore[override]
        if isinstance(speech, list):
            return [{"audio": samples, "sampling_rate": CODEC_RATE} for samples in speech]
        return {"audio": speech, "sampling_rate": CODEC_RATE}


class HourGlassSpeechRecognitionPipeline(_HourGlassPipeline):
    """Transcripts of recordings, through ``HourGlassModel.transcribe``.

    Called as ``asr(audio, **settings)``:

    - ``audio``: the path of a recording, or a list of paths;
    - ``settings``: any keyword of ``transcribe`` (recognition settings and processor settings), passed on
      unchanged, so an unknown or invalid one raises the model API's error. Settings given to
      ``pipeline(...)`` apply to every call; the call's own win.

    ``transcribe`` batches the recordings by length itself and takes no ``batch_size``, so a ``batch_size``
    given to the call or to ``pipeline(...)`` raises ``ValueError``.

    Returns ``{"text": transcript}``, or for a list of paths a list of these in the order of the paths.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("batch_size") is not None:
            raise ValueError(_NO_BATCH_SIZE)
        super().__init__(*args, **kwargs)

    def __call__(self, audio: Any, **settings: Any) -> Any:  # type: ignore[override]
        if settings.pop("batch_size", None) is not None:
            raise ValueError(_NO_BATCH_SIZE)
        return self.postprocess(self._forward(self.preprocess(audio), **{**self._forward_params, **settings}))

    def preprocess(self, audio: Any) -> Any:  # type: ignore[override]
        """The audio as given: ``transcribe`` checks that it is a path or a list of paths."""
        return audio

    def _forward(self, audio: Any, **settings: Any) -> Any:  # type: ignore[override]
        return self.model.transcribe(self.processor, audio, **settings)

    def postprocess(self, texts: Any) -> Any:  # type: ignore[override]
        if isinstance(texts, list):
            return [{"text": text} for text in texts]
        return {"text": texts}
