# HourGlass: Unifying TTS and ASR in a Diffusion Language Model

Hoseong Ahn, Junwon Moon, Seungbeom Kim, Kyuhong Shim

Speech, Language, Perception, and Reasoning (SLPR) Lab, Sungkyunkwan University

**[Demo](https://hourglass-demo.pages.dev)** | Paper (coming soon) | Weights (coming soon)

HourGlass is an 8B discrete diffusion language model that performs zero-shot text-to-speech and speech recognition
with one set of weights. Its multi-resolution hourglass backbone combines utterance context gathered at lower temporal
resolutions with frame-level acoustic information at higher resolutions.

## Release plan

- Model weights and inference code (runnable from the Hugging Face Hub).
- Training code, released later in this repository.

## License

The code in this repository is released under the Apache License 2.0 (see `LICENSE`). The model weights, when
released, are licensed separately under CC BY-NC 4.0 because the training data carries non-commercial terms.

## Citation

A citation will be added when the paper is public.
