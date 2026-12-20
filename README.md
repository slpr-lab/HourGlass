# HourGlass-8B ⏳

<p align="center">
  <img src="assets/logo.svg" alt="HourGlass logo" width="150">
</p>

<p align="center">
  <a href="https://huggingface.co/slpr-lab/HourGlass-8B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E" alt="Hugging Face: Model"></a>
  <a href="https://hourglass-demo.pages.dev"><img src="https://img.shields.io/badge/Demo-Page-2F80ED?logo=data:image%2Fsvg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAzNiAzNiI%2BPHBhdGggZmlsbD0iI0ZGRThCNiIgZD0iTTIxIDE4YzAtMi4wMDEgMy4yNDYtMy4zNjkgNS02IDItMyAyLTEwIDItMTBIOHMwIDcgMiAxMGMxLjc1NCAyLjYzMSA1IDMuOTk5IDUgNnMtMy4yNDYgMy4zNjktNSA2Yy0yIDMtMiAxMC0yIDEwaDIwczAtNy0yLTEwYy0xLjc1NC0yLjYzMS01LTMuOTk5LTUtNnoiLz48cGF0aCBmaWxsPSIjRkZBQzMzIiBkPSJNMTggMmgtOHMwIDQgMSA3YzEuMzA0IDMuOTEyIDYgNC45OTkgNiA5czAgMTMgMSAxMyAxLTkgMS0xMyA0LjY5Ny01LjA4OCA2LTljMS0zIDEtNyAxLTdoLTh6Ii8%2BPHBhdGggZmlsbD0iIzNCODhDMyIgZD0iTTMwIDM0YzAgMS4xMDQtLjg5NiAyLTIgMkg4Yy0xLjEwNCAwLTItLjg5Ni0yLTJzLjg5Ni0yIDItMmgyMGMxLjEwNCAwIDIgLjg5NiAyIDJ6bTAtMzJjMCAxLjEwNC0uODk2IDItMiAySDhjLTEuMTA0IDAtMi0uODk2LTItMnMuODk2LTIgMi0yaDIwYzEuMTA0IDAgMiAuODk2IDIgMnoiLz48L3N2Zz4%3D" alt="Demo: Page"></a>
  <a href="https://huggingface.co/slpr-lab/HourGlass-8B/blob/main/LICENSE-WEIGHTS"><img src="https://img.shields.io/badge/License-Non--commercial-lightgrey" alt="License: Non-commercial"></a>
</p>

## Overview

HourGlass is an 8B discrete diffusion language model that does zero-shot text-to-speech (TTS) and automatic speech recognition (ASR) with one set of weights. Text and speech share one sequence, `[text | audio]`: for TTS the model predicts masked audio codec tokens from a text and a reference recording of the voice to clone; for ASR it predicts masked text tokens from the audio. It starts from the iLLaDA-8B-Base diffusion language model and was trained on public speech data only.

## What is released

| Model | Parameters | Weights | Audio codec | Text tokenizer |
|---|---|---|---|---|
| HourGlass-8B | 8.2B | bf16 safetensors, 16.5 GB | MOSS-Audio-Tokenizer, loaded by the processor | iLLaDA-8B-Base tokenizer |

One checkpoint serves both tasks.

The weights and model files are in the Hugging Face repository [slpr-lab/HourGlass-8B](https://huggingface.co/slpr-lab/HourGlass-8B); this repository holds its code. The full training code is planned for release in this repository.

## Architecture

- One sequence `[text | audio]`. Text positions hold iLLaDA tokens; each audio position holds one 80 ms frame of MOSS Audio Tokenizer codes, 16 codebook tokens whose embeddings are summed.
- Five stages built from the 32 Transformer blocks of iLLaDA-8B (4, 10, 4, 10 and 4 blocks) place speech positions at 80, 160, 320, 160 and 80 ms.
- A Conformer-style convolution module follows each block, on the speech positions only. A bypass keeps the 80 ms frame features beside the lower-resolution stages and merges each stage's output back through a learned per-channel gate.
- TTS: 16 codebook heads on the final 80 ms stage. Generation fills codec levels 0-7 and then 8-15 in order of confidence, with classifier-free guidance. The reference recording conditions the voice directly, with no separate speaker encoder.
- ASR: a text head reads the transcript positions at the end of the second 160 ms stage, where recognition stops.

## Quick start

The model and the processor run this code from the Hugging Face repository, so `trust_remote_code=True` is required. The processor also downloads and runs the remote code of the audio codec, [OpenMOSS-Team/MOSS-Audio-Tokenizer](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer), at the commit pinned in the model's `config.json`.

```bash
pip install torch "transformers==5.15.*" numpy scipy librosa soundfile av onnxruntime pydub "audioop-lts; python_version >= '3.13'"
```

The model's weights take 16.5 GB of GPU memory in bf16 and the codec's 7.1 GB in float32. With `AutoProcessor.from_pretrained(repo, trust_remote_code=True, low_memory=True)` the codec stays on the CPU between calls; in that mode the model was run on a 24 GB GPU.

### Usage

```python
import soundfile as sf
import torch
from transformers import AutoModel, AutoProcessor

repo = "slpr-lab/HourGlass-8B"
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)

# Text-to-speech: say a text in the voice of a reference recording.
speech = model.generate_speech(
    processor,
    ref_audio="reference.wav",
    ref_text="The words spoken in reference.wav.",
    text="The text to say in that voice.",
)
sf.write("output.wav", speech, 24000)  # float32 samples at 24 kHz

# Speech recognition: one path gives a string, a list of paths gives a list.
print(model.transcribe(processor, "speech.wav"))
print(model.transcribe(processor, ["first.wav", "second.wav"]))
```

Audio is passed as file paths. Settings can be changed per call as keyword arguments, for example `cfg_scale=1.5`; `help(model.generate_speech)` and `help(model.transcribe)` list them with their defaults.

The output follows the recording conditions of the reference, such as noise and channel. For a noisy reference recording, `ref_denoise=True` cleans it with DeepFilterNet3 (included in the Hugging Face repository) before the voice is cloned.

```python
# Many requests at once: three lists of the same length give a list of outputs, in the same order.
speeches = model.generate_speech(
    processor,
    ref_audio=["first.wav", "second.wav", "third.wav"],
    ref_text=["Words spoken in first.wav.", "Words spoken in second.wav.", "Words spoken in third.wav."],
    text=["The first text to say.", "The second text to say.", "The third text to say."],
    batch_size=2,
)
```

A `batch_size` above 1 can give different speech than one request at a time.

`generate_speech` also takes `runtime="cuda_graph"` and `use_kernels=True`, two optional ways to run text-to-speech decoding on the GPU; see its docstring and [`hourglass-kernels/README.md`](hourglass-kernels/README.md).

Both tasks also run as transformers pipelines:

```python
import soundfile as sf
import torch
from transformers import pipeline

repo = "slpr-lab/HourGlass-8B"

tts = pipeline("text-to-speech", model=repo, trust_remote_code=True, dtype=torch.bfloat16, device="cuda")
out = tts(
    "The text to say in that voice.",
    ref_audio="reference.wav",
    ref_text="The words spoken in reference.wav.",
)
sf.write("output.wav", out["audio"], out["sampling_rate"])

asr = pipeline(
    "automatic-speech-recognition", model=repo, trust_remote_code=True, dtype=torch.bfloat16, device="cuda"
)
print(asr("speech.wav")["text"])
print(asr(["first.wav", "second.wav"]))
```

The text-to-speech pipeline returns `{"audio": samples, "sampling_rate": 24000}` and the speech recognition pipeline `{"text": transcript}`. A processor built with `AutoProcessor.from_pretrained`, for example with `low_memory=True`, can be passed to `pipeline(...)` as `processor=`.

### Example

This example says a new sentence in the voice of a short LibriSpeech recording and transcribes the result with the same model.

```python
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoProcessor

repo = "slpr-lab/HourGlass-8B"
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)

# A short LibriSpeech recording (5.9 s), from a public dataset on the Hub.
ref_audio = hf_hub_download(
    "hf-internal-testing/dummy-audio-samples",
    "librispeech_mr_quilter.wav",
    repo_type="dataset",
    revision="fc67780d297bce1a105fd36ec8d4b75aa00a7767",
)
speech = model.generate_speech(
    processor,
    ref_audio=ref_audio,
    ref_text="Mister Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.",
    text="This sentence was generated by HourGlass in the voice of the reference recording.",
)
sf.write("output.wav", speech, 24000)

# Transcribe the generated speech with the same model.
print(model.transcribe(processor, "output.wav"))
```

The reference recording is LibriSpeech dev-clean utterance `1272-128104-0000` ([LibriSpeech](https://www.openslr.org/12), CC BY 4.0).

The same example with transformers' text-to-speech pipeline:

```python
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from transformers import pipeline

tts = pipeline(
    "text-to-speech",
    model="slpr-lab/HourGlass-8B",
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device="cuda",
)

# A short LibriSpeech recording (5.9 s), from a public dataset on the Hub.
ref_audio = hf_hub_download(
    "hf-internal-testing/dummy-audio-samples",
    "librispeech_mr_quilter.wav",
    repo_type="dataset",
    revision="fc67780d297bce1a105fd36ec8d4b75aa00a7767",
)
out = tts(
    "This sentence was generated by HourGlass in the voice of the reference recording.",
    ref_audio=ref_audio,
    ref_text="Mister Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.",
)
sf.write("output.wav", out["audio"], out["sampling_rate"])
```

## Results

From the HourGlass technical report (forthcoming). WER is in %, lower is better; SIM is speaker similarity, higher is better.

### Text-to-speech

| Benchmark | WER (%) ↓ | SIM ↑ |
|---|---:|---:|
| Seed-TTS-Eval test-en | 1.62 | 0.782 |
| CV3-Eval EN | 3.37 | 0.754 |
| CV3-Eval Hard-EN | 5.60 | 0.752 |
| Raon-OpenTTS-Eval, all | 2.09 | 0.734 |

The text-to-speech results were measured without `ref_denoise`.

### Speech recognition

| LibriSpeech | dev-clean | dev-other | test-clean | test-other |
|---|---:|---:|---:|---:|
| WER (%) ↓ | 1.93 | 4.58 | 2.09 | 4.80 |

Transcripts are normalized with the Kimi-Audio Evalkit text normalizer before scoring.

## Training data

- TTS pretraining: Raon-OpenTTS-Core, 10 English sources with 508.4K hours of speech.
- Joint TTS and ASR training: the same data for TTS, and its Emilia and LibriHeavy portions for ASR.
- Reinforcement learning (GRPO): reference recordings from Common Voice 17 (English); target texts from Common Voice 17, plus 1,000 digit-bearing sentences from Emilia transcripts.

Restricted sources include original Emilia (`amphion/Emilia-Dataset`; CC BY-NC 4.0, per its dataset card) and SPGISpeech2-Cut (Kensho non-commercial research terms governing trained models, outputs, and redistribution of the data).

Training reference: [TRAINING.md](TRAINING.md).

## Ethics

- Clone a voice only with the consent of its speaker. Do not use the model to impersonate people, to deceive or defraud, or to get past voice-based authentication.
- Disclose speech generated with this model as synthetic when you share or publish it. The model adds no watermark to its output.
- Check the laws on synthetic voices that apply where you use it.

## License

- Model weights (`*.safetensors`, in the Hugging Face repository): the HourGlass-8B Model License ([`LICENSE-WEIGHTS`](https://huggingface.co/slpr-lab/HourGlass-8B/blob/main/LICENSE-WEIGHTS)), non-commercial research use only, outputs and derived models included.
- Code (the `*.py` files of this repository) and the logo (`assets/logo.svg`, from the technical report's architecture figure): Apache License 2.0, see `LICENSE`, except the portions whose file headers name another licence.
- Other files keep their own licences: the CUDA kernels in `hourglass-kernels/` (see its `LICENSE`) and, in the Hugging Face repository, the tokenizer files, the DeepFilterNet3 and Silero VAD model files, and the hourglass icon (`assets/hourglass.svg`, from [Twemoji](https://github.com/twitter/twemoji), CC BY 4.0), which is also the demo badge's icon. The base model, iLLaDA-8B-Base, and the audio codec, MOSS-Audio-Tokenizer, which is downloaded from its own repository, are under the Apache License 2.0. Third-party material and credited methods are listed in `NOTICE`.

## Citation

```bibtex
@misc{hourglass2026,
  title        = {HourGlass-8B},
  author       = {{The HourGlass Authors}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/slpr-lab/HourGlass-8B}}
}
```
