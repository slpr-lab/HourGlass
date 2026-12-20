# Building the HourGlass kernels

This file records the source, build settings and verification results of the `sm_90` kernels that ship in `build/torch211-cu128-x86_64-linux/`, and how a rebuilt binary is adopted.

## Source

- The build was made from commit `40d2387df0351e16cfd1b94cadcdf377dc8ae15f` (author and committer "HourGlass Authors"), tree `df82a37e273b081e6741624ebdc580d8d069f258`.
- That tree holds this folder's kernel source: `csrc/`, `torch-ext/`, `build.toml`, `flake.nix`, `flake.lock` and `LICENSE` are the same files, byte for byte. It also held earlier versions of `README.md` and `BUILD.md`; since the build, only those two files have been rewritten, and `build/` has been added.
- `metadata.json` in the build records the commit (`provenance.kernel`, not dirty), and the commit's first seven hex digits name the compiled file and the operator namespace, `_hourglass_kernels_cuda_40d2387`.

## Build

- Builder: kernel-builder v0.19.1, commit `a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f`, as `flake.lock` fixes it. `metadata.json` records the same release and commit (`provenance.kernel-builder`).
- Sandbox: the build ran in the Nix sandbox (`sandbox = true` with `sandbox-fallback = false`, on a multi-user Nix install), as kernel-builder's security guide asks. The compiled file names the build directory only as `/build/source/...`; its other paths are under `/nix/store/...`, apart from `/build/glibc-2.28/csu` from the start-up files of the toolchain's glibc 2.28.
- Command: `nix build .#redistributable.torch211-cu128-x86_64-linux`, which builds that one variant.
- Compiler: nvcc 12.8.93. The log of this build does not print the nvcc command line; the flags below were recorded by a verbose (`ninja -v`) rebuild of the earlier build of this folder (source commit `9dd669a99729319a0401eb17eb8a2477657bc7c4`). That derivation differs from this build's only in the source, the provenance record and the operator namespace: its other inputs, among them nvcc, the host compiler, CMake and PyTorch, are the same, and so are the build settings, so it fixes the same compiler and flags. The recorded nvcc command line of `csrc/ops.cu` is `-O3 -DNDEBUG -std=c++17` with `-gencode arch=compute_90,code=sm_90`; none of `--use_fast_math`, `-ffast-math`, `--ftz`, `--prec-div` or `--prec-sqrt` was passed, and `--fmad` was left at its default (true). The decoder's operators rely on that default floating-point contraction, and all the operators rely on fast math being off; the codec's operators round each product, sum and difference on its own with explicit intrinsics, so contraction does not change them. The comparison with PyTorch below remains the decisive check that the compiled arithmetic is PyTorch's.
- Device code: machine code (SASS) for `sm_90` only (`cuda-capabilities = ["9.0"]` in `build.toml`). The compiled file holds one `sm_90` cubin and no PTX.

The build is these five files, with their sha256:

- `_hourglass_kernels_cuda_40d2387.abi3.so` `41d7ad999b081ab35f22a196e5e385c90a078648d4cfd97ff792b803c93d8dd6`
- `__init__.py` `f2c5d75a51c7f1980fef73dc11d354b25315ba780db885a76bd1434209bed18b`
- `metadata.json` `05bcb342ae4a2ee3d6f55fb6bc39a67c68ae31de0b0f8a7a446800fffada9db6`
- `_ops.py` `a4d4e1b947a955bce0d3fb32a545d55be86d1263863af4cc26b0f6cc4faf77d3`
- `symbols.json` `dc79d54259d13408e99061a887d2aa3f2024a98c85bf56b54a37160216c0b52f`

The model's `config.kernels_sha256` pins the first, the compiled file.

### Why the binary is pinned by its digest

Byte-for-byte reproducibility is not guaranteed: the build directory ends up in the compiled file (source paths in assertion messages), and nvcc's names for anonymous namespaces change with it. A sandboxed rebuild on the same machine (`nix build --rebuild`) gave identical bytes; other environments may produce different bytes. So the model pins the shipped binary by its own sha256, not by the source commit, and the checks below were run on the files that ship.

## Verification

The checks compare a build's five files, each matching its sha256, with PyTorch, bit for bit, on one H100 with PyTorch 2.11.0 built for CUDA 12.8, as steps 3 and 4 below describe. A build is published only after they pass.

This build, compiled file sha256 `41d7ad999b081ab35f22a196e5e385c90a078648d4cfd97ff792b803c93d8dd6`, which has the five decoder operators and the codec's two, passed them:

- the decoder operators, each against the PyTorch operations it stands in for, in float32 and bfloat16, on the vectorised kernels, the strided kernels and the ATen fallback that `csrc/ops.cu` takes for layouts the kernels cannot address: 401 of 401 cases equal;
- the codec operators, each against the codec's own expression, in float32: 24 of 24 cases equal;
- the codec's outputs with the processor's `codec_fast_path=True`, with the codec operators and without them, against the codec's own code, on the codec's weights, codes of 8 encodes and float32 waveforms of 13 decodes, each with the float mask and with the boolean mask, and with TF32 on and off: 16 of 16 comparisons equal;
- the HourGlass model's outputs with the kernels and without them, with the processor's `codec_fast_path=False` (the codec on its own code), token grids and float32 waveforms: equal for 8 of 8 requests in the eager runtime and 8 of 8 in the CUDA-graph runtime.

## Adopting a rebuilt binary

A rebuilt binary is published only after the same checks:

1. Build it as above, from this folder's source.
2. Put the new files in `build/torch211-cu128-x86_64-linux/` and set `kernels_sha256` in the model's `config.json` to the sha256 of the new compiled file. The model loads no other binary: a compiled file whose sha256 differs from `config.kernels_sha256` is not loaded, and the call runs in PyTorch. A build from another source commit also renames the compiled file (its name carries the commit's first seven hex digits), so `KERNEL_SO` in `hourglass_kernels_loader.py` changes with it.
3. On a GPU of compute capability 9.0 with PyTorch 2.11.0 built for CUDA 12.8, compare each operator with the PyTorch operations it stands in for, bit for bit: the decoder's operators in float32 and bfloat16, on the vectorised kernels, the strided kernels and the ATen fallback; the codec's operators in float32.
4. Compare outputs with and without the build:
   - Model: generate speech with `use_kernels=True` and with `use_kernels=False`, with and without `runtime="cuda_graph"`, from a processor built with `codec_fast_path=False` (the codec runs its own code). Compare the token grids and the waveforms.
   - Codec: from a processor built with `codec_fast_path=True`, take the codec's codes and float32 waveforms with the build's codec operators attached (as `use_kernels=True` attaches them) and without them, with the float mask and with the boolean mask (`_MASK_VARIANT` in `hourglass_codec_launches.py`), and with `codec_tf32=True` and `codec_tf32=False`. Compare them with those from a processor built with `codec_fast_path=False`.
5. Record the results under Verification. Publish the model repository with the new build only when every comparison is equal; otherwise put the previous build, its `kernels_sha256` and its `KERNEL_SO` back.

## Earlier build

The previous build, compiled file sha256 `a05b936275bd8beb54dc543aca25896412422f25d3fbef1c88622ba0fb489514` (source commit `9dd669a99729319a0401eb17eb8a2477657bc7c4`), had the five decoder operators and not the codec's two. It passed the operator checks (401 of 401 cases equal) and the model comparison (8 of 8 requests equal in the eager runtime and 8 of 8 in the CUDA-graph runtime).
