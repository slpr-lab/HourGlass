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

// Registration of the HourGlass inference operators with PyTorch: their schemas, the argument checks, a
// CUDA implementation (csrc/ops.cu) and a Meta implementation of each. The Meta implementations give every
// output's shape, dtype and layout without running anything, so FakeTensor tracing and torch.compile can
// reason about the operators. The namespace is the extension name the build assigns
// (TORCH_EXTENSION_NAME); Python code reaches the operators through the hourglass_kernels package. The
// model's operators come first; the two float32 operators of the MOSS audio codec follow, with their checks
// in a namespace of their own.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <cmath>
#include <tuple>

#include "registration.h"
#include "torch_binding.h"

using at::Tensor;
using Pair = std::tuple<Tensor, Tensor>;

namespace {
void check_tensor(const Tensor& x) {
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kBFloat16,
                "hourglass kernels require float32 or bfloat16 tensors");
    TORCH_CHECK(x.dim() >= 1 && x.dim() <= 4, "hourglass kernels require tensor rank 1..4");
    TORCH_CHECK(x.layout() == at::kStrided, "hourglass kernels require strided tensors");
}

void check_pair(const Tensor& x, const Tensor& y) {
    check_tensor(x);
    check_tensor(y);
    TORCH_CHECK(x.device() == y.device(), "hourglass kernel inputs must share a device");
    // Compared as symbolic sizes, so that the Meta implementations keep symbolic lengths when traced.
    TORCH_CHECK(x.sym_sizes() == y.sym_sizes(), "hourglass kernel input shapes must match");
}

void check_norm(const Tensor& x, const Tensor& w, double eps) {
    check_tensor(x);
    check_tensor(w);
    TORCH_CHECK(x.sym_size(-1) > 0 && w.dim() == 1 && w.sym_size(0) == x.sym_size(-1),
                "rms_norm weight must match the nonempty last input dimension");
    TORCH_CHECK(x.device() == w.device(), "rms_norm inputs must share a device");
    TORCH_CHECK(std::isfinite(eps) && eps >= 0, "rms_norm eps must be finite and nonnegative");
}

Tensor norm_meta(const Tensor& x, const Tensor& w, double eps) {
    check_norm(x, w, eps);
    return at::empty_like(x, x.options(), at::MemoryFormat::Contiguous);
}

Pair residual_meta(const Tensor& x, const Tensor& r, const Tensor& w, double eps) {
    check_pair(x, r);
    check_norm(x, w, eps);
    auto options = x.options().dtype(at::promote_types(x.scalar_type(), r.scalar_type()));
    return {at::empty_like(x, options, at::MemoryFormat::Contiguous),
            at::empty_like(x, options, at::MemoryFormat::Contiguous)};
}

Tensor norm(const Tensor& x, const Tensor& w, double eps) {
    check_norm(x, w, eps);
    return std::get<1>(norm_cuda(x, std::nullopt, w, eps));
}

Pair residual(const Tensor& x, const Tensor& r, const Tensor& w, double eps) {
    check_pair(x, r);
    check_norm(x, w, eps);
    return norm_cuda(x, r, w, eps);
}

Tensor swiglu_meta(const Tensor& gate, const Tensor& up) {
    check_pair(gate, up);
    TORCH_CHECK(gate.scalar_type() == up.scalar_type(), "swiglu input dtypes must match");
    return at::empty_like(gate, gate.options(), at::MemoryFormat::Contiguous);
}

Tensor swiglu(const Tensor& gate, const Tensor& up) {
    check_pair(gate, up);
    TORCH_CHECK(gate.scalar_type() == up.scalar_type(), "swiglu input dtypes must match");
    return swiglu_cuda(gate, up);
}

void check_rotary(const Tensor& q, const Tensor& k, const Tensor& c, const Tensor& s) {
    check_tensor(q);
    check_tensor(k);
    check_pair(c, s);
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && c.dim() == 3,
                "rotary expects q/k (B,H,L,D) and cos/sin (B,L,D)");
    TORCH_CHECK(q.sym_size(0) == k.sym_size(0) && q.sym_size(2) == k.sym_size(2)
                && q.sym_size(3) == k.sym_size(3),
                "rotary q/k batch, sequence and head dimensions must match");
    TORCH_CHECK(c.sym_size(0) == q.sym_size(0) && c.sym_size(1) == q.sym_size(2)
                && c.sym_size(2) == q.sym_size(3) && q.sym_size(3) > 0 && q.sym_size(3) % 2 == 0,
                "rotary tables must match q/k with an even nonempty head dimension");
    TORCH_CHECK(q.scalar_type() == k.scalar_type(), "rotary q/k dtypes must match");
    TORCH_CHECK(q.device() == k.device() && q.device() == c.device(),
                "rotary inputs must share a device");
}

Pair rotary_meta(const Tensor& q, const Tensor& k, const Tensor& c, const Tensor& s) {
    check_rotary(q, k, c, s);
    return {at::empty_like(q, q.options(), at::MemoryFormat::Contiguous),
            at::empty_like(k, k.options(), at::MemoryFormat::Contiguous)};
}

Pair rotary(const Tensor& q, const Tensor& k, const Tensor& c, const Tensor& s) {
    check_rotary(q, k, c, s);
    return rotary_cuda(q, k, c, s);
}

void check_choice(const Tensor& c, const std::optional<Tensor>& u, int64_t vocab, double scale) {
    check_tensor(c);
    TORCH_CHECK(c.dim() == 4 && vocab > 0 && vocab <= c.sym_size(3),
                "choice vocab must select real columns of (B,T,Q,V) logits");
    TORCH_CHECK(std::isfinite(scale), "choice cfg_scale must be finite");
    if (u.has_value()) {
        check_pair(c, *u);
        TORCH_CHECK(c.scalar_type() == u->scalar_type(), "choice logits dtypes must match");
    }
}

Pair choice_meta(const Tensor& c, const std::optional<Tensor>& u, int64_t vocab, double scale) {
    check_choice(c, u, vocab, scale);
    auto shape = c.sym_sizes().vec();
    shape.pop_back();
    return {at::empty_symint(shape, c.options().dtype(at::kLong)),
            at::empty_symint(shape, c.options().dtype(at::kFloat))};
}

Pair choice(const Tensor& c, const std::optional<Tensor>& u, int64_t vocab, double scale) {
    check_choice(c, u, vocab, scale);
    return choice_cuda(c, u, vocab, scale);
}
}  // namespace

// The MOSS codec's operators: float32 only, the dtype the processor runs the codec in.
namespace {
void check_codec_tensor(const Tensor& x) {
    TORCH_CHECK(x.scalar_type() == at::kFloat, "hourglass codec kernels require float32 tensors");
    TORCH_CHECK(x.layout() == at::kStrided, "hourglass codec kernels require strided tensors");
}

void check_rope_interleaved(const Tensor& q, const Tensor& k, const Tensor& c, const Tensor& s) {
    check_codec_tensor(q);
    check_codec_tensor(k);
    check_codec_tensor(c);
    check_codec_tensor(s);
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && c.dim() == 4 && s.dim() == 4,
                "rope_interleaved expects q/k (B,H,T,D) and cos/sin (B,1,T,D/2)");
    TORCH_CHECK(q.sym_sizes() == k.sym_sizes(), "rope_interleaved q/k shapes must match");
    TORCH_CHECK(q.sym_size(3) > 0 && q.sym_size(3) % 2 == 0,
                "rope_interleaved requires an even nonempty head dimension");
    TORCH_CHECK(c.sym_sizes() == s.sym_sizes() && c.sym_size(0) == q.sym_size(0) && c.sym_size(1) == 1
                && c.sym_size(2) == q.sym_size(2) && c.sym_size(3) * 2 == q.sym_size(3),
                "rope_interleaved tables must be (B,1,T,D/2) for q/k (B,H,T,D)");
    TORCH_CHECK(q.sym_stride(3) == 1 && k.sym_stride(3) == 1,
                "rope_interleaved requires q/k with a contiguous last dimension");
    TORCH_CHECK(c.is_contiguous() && s.is_contiguous(), "rope_interleaved requires contiguous tables");
    TORCH_CHECK(q.device() == k.device() && q.device() == c.device() && q.device() == s.device(),
                "rope_interleaved inputs must share a device");
}

Pair rope_interleaved_meta(const Tensor& q, const Tensor& k, const Tensor& c, const Tensor& s) {
    check_rope_interleaved(q, k, c, s);
    return {at::empty_like(q, q.options(), at::MemoryFormat::Contiguous),
            at::empty_like(k, k.options(), at::MemoryFormat::Contiguous)};
}

Pair rope_interleaved(const Tensor& q, const Tensor& k, const Tensor& c, const Tensor& s) {
    check_rope_interleaved(q, k, c, s);
    TORCH_CHECK(q.is_cuda(), "rope_interleaved requires CUDA tensors");
    return rope_interleaved_cuda(q, k, c, s);
}

void check_scale_residual(const Tensor& x, const Tensor& scale, const Tensor& update) {
    check_codec_tensor(x);
    check_codec_tensor(scale);
    check_codec_tensor(update);
    TORCH_CHECK(x.dim() >= 1 && x.sym_sizes() == update.sym_sizes(),
                "scale_residual x and update shapes must match");
    TORCH_CHECK(scale.dim() == 1 && scale.sym_size(0) == x.sym_size(-1),
                "scale_residual scale must be (C,) for (..., C) inputs");
    TORCH_CHECK(x.is_contiguous() && update.is_contiguous() && scale.is_contiguous(),
                "scale_residual requires contiguous tensors");
    TORCH_CHECK(x.device() == update.device() && x.device() == scale.device(),
                "scale_residual inputs must share a device");
}

Tensor scale_residual_meta(const Tensor& x, const Tensor& scale, const Tensor& update) {
    check_scale_residual(x, scale, update);
    return at::empty_like(x, x.options(), at::MemoryFormat::Contiguous);
}

Tensor scale_residual(const Tensor& x, const Tensor& scale, const Tensor& update) {
    check_scale_residual(x, scale, update);
    TORCH_CHECK(x.is_cuda(), "scale_residual requires CUDA tensors");
    return scale_residual_cuda(x, scale, update);
}
}  // namespace

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
    ops.def("rms_norm(Tensor x, Tensor weight, float eps) -> Tensor");
    ops.def("residual_rms_norm(Tensor x, Tensor residual, Tensor weight, float eps) -> (Tensor, Tensor)");
    ops.def("swiglu(Tensor gate, Tensor up) -> Tensor");
    ops.def("rotary(Tensor q, Tensor k, Tensor cos, Tensor sin) -> (Tensor, Tensor)");
    ops.def("choice(Tensor cond, Tensor? uncond, int vocab, float cfg_scale) -> (Tensor, Tensor)");
    ops.def("rope_interleaved(Tensor q, Tensor k, Tensor cos, Tensor sin) -> (Tensor, Tensor)");
    ops.def("scale_residual(Tensor x, Tensor scale, Tensor update) -> Tensor");

    ops.impl("rms_norm", c10::DispatchKey::CUDA, &norm);
    ops.impl("residual_rms_norm", c10::DispatchKey::CUDA, &residual);
    ops.impl("swiglu", c10::DispatchKey::CUDA, &swiglu);
    ops.impl("rotary", c10::DispatchKey::CUDA, &rotary);
    ops.impl("choice", c10::DispatchKey::CUDA, &choice);
    ops.impl("rope_interleaved", c10::DispatchKey::CUDA, &rope_interleaved);
    ops.impl("scale_residual", c10::DispatchKey::CUDA, &scale_residual);

    ops.impl("rms_norm", c10::DispatchKey::Meta, &norm_meta);
    ops.impl("residual_rms_norm", c10::DispatchKey::Meta, &residual_meta);
    ops.impl("swiglu", c10::DispatchKey::Meta, &swiglu_meta);
    ops.impl("rotary", c10::DispatchKey::Meta, &rotary_meta);
    ops.impl("choice", c10::DispatchKey::Meta, &choice_meta);
    ops.impl("rope_interleaved", c10::DispatchKey::Meta, &rope_interleaved_meta);
    ops.impl("scale_residual", c10::DispatchKey::Meta, &scale_residual_meta);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
