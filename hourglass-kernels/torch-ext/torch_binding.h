// Copyright 2026 The HourGlass Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The CUDA entry points defined in csrc/ops.cu. They expect arguments already checked by the operators in
// torch_binding.cpp.
#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <optional>
#include <tuple>

// (residual sum or an undefined tensor, normalised output). With a residual: h = x + residual, then the
// RMSNorm of h.
std::tuple<at::Tensor, at::Tensor> norm_cuda(const at::Tensor& x, const std::optional<at::Tensor>& residual,
                                             const at::Tensor& weight, double eps);

// silu(gate) * up, in the dtype of the inputs.
at::Tensor swiglu_cuda(const at::Tensor& gate, const at::Tensor& up);

// (rotated q, rotated k); q and k are (B, H, L, D), the cos and sin tables (B, L, D).
std::tuple<at::Tensor, at::Tensor> rotary_cuda(const at::Tensor& q, const at::Tensor& k, const at::Tensor& cos,
                                               const at::Tensor& sin);

// (token ids, float log-probabilities) of the greedy choice over the first `vocab` columns of (B, T, Q, V)
// logits, guided by `uncond` when it is given.
std::tuple<at::Tensor, at::Tensor> choice_cuda(const at::Tensor& cond, const std::optional<at::Tensor>& uncond,
                                               int64_t vocab, double cfg_scale);

// The MOSS codec's operators, float32 only.

// (rotated q, rotated k): channel pairs (2i, 2i + 1) of q and k, both (B, H, T, D) with a contiguous last
// dimension, rotated by the (B, 1, T, D/2) cos and sin tables; the outputs are contiguous.
std::tuple<at::Tensor, at::Tensor> rope_interleaved_cuda(const at::Tensor& q, const at::Tensor& k,
                                                         const at::Tensor& cos, const at::Tensor& sin);

// x + scale * update, for contiguous (..., C) x and update and a (C,) scale; the output is contiguous.
at::Tensor scale_residual_cuda(const at::Tensor& x, const at::Tensor& scale, const at::Tensor& update);
