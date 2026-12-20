# HourGlass kernels

Optional CUDA operators for the text-to-speech decoder of the HourGlass model and for the audio codec its processor runs. This folder holds the operators' source and one prebuilt binary, made with Hugging Face's kernel-builder. The model loads it when `generate_codes` or `generate_speech` is called with `use_kernels=True`.

## Operators

| operator | stands in for |
|---|---|
| `rms_norm(x, weight, eps)` | `F.rms_norm(x, (D,), weight, eps)` |
| `residual_rms_norm(x, residual, weight, eps)` | `h = x + residual`, then the RMS norm of `h`; returns both |
| `swiglu(gate, up)` | `F.silu(gate) * up` |
| `rotary(q, k, cos, sin)` | `x * cos + rotate_half(x) * sin` for the queries and the keys |
| `choice(cond, uncond, vocab, cfg_scale)` | the guided logits `cond + cfg_scale * (cond - uncond)`, their float32 log-softmax, its argmax and the log-probability there |
| `rope_interleaved(q, k, cos, sin)` | the codec's rotation `r * cos - m * sin` and `r * sin + m * cos`, with `r = x[..., 0::2]` and `m = x[..., 1::2]`, for the queries and the keys |
| `scale_residual(x, scale, update)` | the codec's `x + scale * update` |

The last two are used by the audio codec. All operators run inference only, on one CUDA device, and can be recorded in a CUDA graph. Matrix products, attention and the rest of the model stay in PyTorch.

## One validated stack

The operators follow the arithmetic order of the PyTorch operations they stand in for, on this stack:

- PyTorch 2.11.0 built for CUDA 12.8, on x86_64 Linux;
- a GPU of compute capability 9.0 (`sm_90`);
- this source compiled by nvcc 12.8.93.

The build is `build/torch211-cu128-x86_64-linux/`. Its compiled file is pinned by its sha256 in the model's `config.kernels_sha256`; `BUILD.md` records how it was built and checked.

## How the model uses this folder

- Install `kernels>=0.19.1` (`pip install 'kernels>=0.19.1'`), which needs `huggingface-hub>=1.32`.
- With `use_kernels=True` the model loads the build after checking its sha256. On another stack, or if loading fails, the call runs in PyTorch with one warning.
- `save_pretrained` does not copy this folder; copy `hourglass-kernels/` next to the saved files to use the kernels with them.

## Checked and timed

Timed on one NVIDIA H100 80GB HBM3 (8 requests at `batch_size=1`, the median of 5 calls after a warm-up call), `generate_speech` ran about 1.20 times faster with `runtime="cuda_graph"` than with the default. It ran about 1.16 times faster with `use_kernels=True` than with the default. With both options on, it ran about 1.36 times faster than with the default.

Each option alone and the two together gave the same tokens and the same float32 audio, bit for bit, as the default, with `torch` 2.11.0 (CUDA 12.8 build), `transformers` 5.15.0 and `kernels` 0.19.1.

## Layout

- `build/torch211-cu128-x86_64-linux/`: the build (the compiled file, `__init__.py`, `_ops.py`, `metadata.json` and `symbols.json`).
- `csrc/ops.cu`: the CUDA kernels and their launchers.
- `torch-ext/torch_binding.cpp`, `torch-ext/torch_binding.h`: the operator schemas, argument checks, and the CUDA and Meta registrations.
- `torch-ext/hourglass_kernels/`: the Python package.
- `build.toml`, `flake.nix`, `flake.lock`: the kernel-builder project; `flake.lock` fixes the kernel-builder release.
- `BUILD.md`: how the build was made and checked.

## License

Apache License 2.0; see `LICENSE`. `flake.nix` is the flake of kernel-builder's project template, which is under the same licence, with this project's description and input.
