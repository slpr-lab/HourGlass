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

// CUDA kernels of the HourGlass inference operators: RMSNorm, RMSNorm after a residual add, SwiGLU,
// the rotary embedding, and the greedy token choice of one decoding step; and, at the end of the file, two
// float32 operators of the MOSS audio codec's Transformer layers: the rotation of its rotary embedding and
// its residual add after a layer scale.
//
// Each operator is written to return the same bits as the PyTorch operations it stands in for, on one
// stack: PyTorch 2.11 built for CUDA 12.8, this file compiled by nvcc 12.8.93 with its default
// floating-point contraction (--fmad=true) and without fast math, for compute capability 9.0. Where
// PyTorch runs several kernels, every intermediate is rounded to the tensor dtype as storing it would
// round it, with the __f*_rn intrinsics, which the compiler never fuses into a multiply-add. Reductions
// follow the thread layout and summation order of the PyTorch kernel named at each operator. Inputs a
// kernel here does not cover are handed to the ATen operators themselves.
//
// Nothing here is meant to wait for the device or branch on tensor values on the host, so that the
// operators can be recorded in a CUDA graph. The host picks a vectorised path from tensor metadata alone
// (dtype, strides, alignment): rows with a contiguous last dimension are read and written in vectors, and
// the index arithmetic is done once per row instead of once per element.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>

using at::Tensor;
using Pair = std::tuple<Tensor, Tensor>;

namespace {
// A strided tensor of rank 1 to 4 read in place, such as the transposed heads of grouped-query attention,
// so that no copy is made.
struct View {
    const void* data;
    int64_t size[4];
    int64_t stride[4];
    int rank;
    bool bf16;

    __device__ int64_t offset(int64_t index) const {
        int64_t out = 0;
        for (int d = rank - 1; d >= 0; --d) {
            out += (index % size[d]) * stride[d];
            index /= size[d];
        }
        return out;
    }

    __device__ float get(int64_t index) const {
        const int64_t pos = offset(index);
        return bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(data)[pos])
                    : static_cast<const float*>(data)[pos];
    }
};

View view(const Tensor& x) {
    View v{};
    v.data = x.const_data_ptr();
    v.rank = x.dim();
    v.bf16 = x.scalar_type() == at::kBFloat16;
    for (int d = 0; d < v.rank; ++d) {
        v.size[d] = x.size(d);
        v.stride[d] = x.stride(d);
    }
    return v;
}

// The leading dimensions of a tensor whose last dimension is walked separately; offset() is evaluated
// once per row. Callers keep the number of rows below 2^31, so splitting a row index divides in 32 bits.
struct Rows {
    uint32_t size[3];
    int64_t stride[3];
    int lead;

    __device__ int64_t offset(uint32_t row) const {
        int64_t out = 0;
        // Unrolled with constant indices, so the struct stays in registers.
#pragma unroll
        for (int d = 2; d >= 0; --d) {
            if (d < lead) {
                out += static_cast<int64_t>(row % size[d]) * stride[d];
                row /= size[d];
            }
        }
        return out;
    }
};

Rows rows_of(const Tensor& x) {
    Rows r{};
    r.lead = x.dim() - 1;
    for (int d = 0; d < r.lead; ++d) {
        r.size[d] = static_cast<uint32_t>(x.size(d));
        r.stride[d] = x.stride(d);
    }
    return r;
}

constexpr int64_t kMaxRows = std::numeric_limits<int32_t>::max();

bool aligned(const Tensor& x, int64_t bytes) {
    return reinterpret_cast<std::uintptr_t>(x.const_data_ptr()) % bytes == 0;
}

// True when every row can be read in n-element vectors: the last dimension is contiguous, its length and
// the stride of every leading dimension longer than one are multiples of n, and the base address is
// aligned to n elements.
bool row_vectorizable(const Tensor& x, int64_t n) {
    if (x.stride(-1) != 1 || x.size(-1) % n != 0 || !aligned(x, n * x.element_size())) return false;
    for (int d = 0; d + 1 < x.dim(); ++d)
        if (x.size(d) != 1 && x.stride(d) % n != 0) return false;
    return true;
}

template <typename T>
struct Tag {
    using type = T;
};

template <typename F>
void dispatch_float(at::ScalarType t, F&& f) {
    if (t == at::kBFloat16) f(Tag<__nv_bfloat16>{});
    else f(Tag<float>{});
}

__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }

// The float value rounded to the precision of T (unchanged for float), as storing it in a tensor of
// dtype T would round it.
template <typename T>
__device__ __forceinline__ float round_to(float v) {
    if constexpr (std::is_same_v<T, float>) return v;
    else return __bfloat162float(__float2bfloat16_rn(v));
}

// Vector loads and stores of 4 and 8 elements; the pointer must be aligned to the vector size.
__device__ __forceinline__ void load4(const __nv_bfloat16* p, float* out) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 a = __bfloat1622float2(pairs[0]);
    const float2 b = __bfloat1622float2(pairs[1]);
    out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
}

__device__ __forceinline__ void load4(const float* p, float* out) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
}

__device__ __forceinline__ void store4(__nv_bfloat16* p, const float* v) {
    uint2 raw;
    __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
    pairs[0] = __floats2bfloat162_rn(v[0], v[1]);
    pairs[1] = __floats2bfloat162_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(p) = raw;
}

__device__ __forceinline__ void store4(float* p, const float* v) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}

template <typename T>
__device__ __forceinline__ void load8(const T* p, float* out) {
    load4(p, out);
    load4(p + 4, out + 4);
}

template <typename T>
__device__ __forceinline__ void store8(T* p, const float* v) {
    store4(p, v);
    store4(p + 4, v + 4);
}

__device__ float rounded(float value, bool bf16) {
    return bf16 ? __bfloat162float(__float2bfloat16_rn(value)) : value;
}

__device__ void put(void* out, int64_t i, float value, bool bf16) {
    if (bf16) static_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(value);
    else static_cast<float*>(out)[i] = value;
}

// Butterfly sum over a warp, each lane adding its partner's value to its own. Float addition is
// commutative, so every lane ends with the value lane 0 gets from PyTorch's __shfl_down reduction over the
// same lanes.
__device__ float warp_sum(float value) {
    for (int delta = 16; delta; delta >>= 1)
        value += __shfl_xor_sync(0xffffffff, value, delta);
    return value;
}

// ======================================================================================== RMSNorm
// On CUDA, F.rms_norm runs PyTorch's vectorized_layer_norm_kernel with rms_norm=true
// (aten/src/ATen/native/cuda/layer_norm_kernel.cu in PyTorch 2.11) when the width is a multiple of 4 and
// the input, the weight and the output are aligned to 4 elements. This kernel does the same arithmetic in
// the same order: one block of 128 threads, laid out 32 x 4, per row; thread t holds the 4-element vectors
// t, t + 128, ...; it adds val * val to its partial sum vector by vector (a fused multiply-add under
// --fmad=true); a warp reduction; the four warp sums combined as (w0 + w2) + (w1 + w3); a division by the
// width; rsqrt(mean + eps); and y = weight * (rstd * x), rounded once. Unlike PyTorch it keeps the row in
// registers instead of reading it twice, and when a residual is given it first adds it (the PyTorch form:
// h = x + update, then the norm of h).
constexpr int kNormThreads = 128;
constexpr int kMaxNormVectors = 16;  // at most 16 vectors of 4 per thread: widths up to 8192

template <typename TX, typename TR, typename TW, typename TO, bool kResidual, int VPT>
__global__ void __launch_bounds__(kNormThreads) rms_rows_kernel(
    const TX* __restrict__ x, Rows xr, const TR* __restrict__ r, Rows rr, const TW* __restrict__ w,
    TO* __restrict__ h, TO* __restrict__ out, int vectors, float width, float eps) {
    const uint32_t row = blockIdx.x;
    const TX* xrow = x + xr.offset(row);
    const TR* rrow = kResidual ? r + rr.offset(row) : nullptr;
    const int64_t base = row * static_cast<int64_t>(vectors) * 4;
    float v[VPT][4], weight[VPT][4], b[kResidual ? VPT : 1][4];
    // Every load is issued first and unconditionally (threads past the end of the row read its last
    // vector again), so no load waits behind the branch that uses it.
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int c = min(static_cast<int>(threadIdx.x) + i * kNormThreads, vectors - 1);
        load4(xrow + c * 4, v[i]);
        load4(w + c * 4, weight[i]);
        if constexpr (kResidual) load4(rrow + c * 4, b[i]);
    }
    float total = 0;
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int c = threadIdx.x + i * kNormThreads;
        if (c < vectors) {
            if constexpr (kResidual) {
                // As in PyTorch's add: one float sum, rounded once to the promoted dtype.
#pragma unroll
                for (int e = 0; e < 4; ++e) v[i][e] = round_to<TO>(__fadd_rn(v[i][e], b[i][e]));
                store4(h + base + c * 4, v[i]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) total = __fmaf_rn(v[i][e], v[i][e], total);
        }
    }
    __shared__ float sums[kNormThreads / 32];
    __shared__ float inverse;
    total = warp_sum(total);
    if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = total;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float sum = __fadd_rn(__fadd_rn(sums[0], sums[2]), __fadd_rn(sums[1], sums[3]));
        inverse = rsqrtf(__fadd_rn(__fdiv_rn(sum, width), eps));
    }
    __syncthreads();
    const float scale = inverse;
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int c = threadIdx.x + i * kNormThreads;
        if (c < vectors) {
            float o[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) o[e] = __fmul_rn(weight[i][e], __fmul_rn(scale, v[i][e]));
            store4(out + base + c * 4, o);
        }
    }
}

// ========================================================================================= SwiGLU
// The PyTorch form is F.silu(gate) * up. PyTorch's silu kernel (ActivationSiluKernel.cu in PyTorch 2.11)
// evaluates x / (1 + exp(-x)) in float and stores the result in the gate's dtype, and the product is
// rounded again. Written as the same expression and compiled with the same --fmad=true, the last step of
// exp is folded into the "1 +" here exactly as in PyTorch's build.
template <typename T>
__global__ void __launch_bounds__(256) swiglu_vec_kernel(
    const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ out, int64_t vectors) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; c < vectors; c += step) {
        float g[8], u[8], o[8];
        load8(gate + c * 8, g);
        load8(up + c * 8, u);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float activated = round_to<T>(g[e] / (1.0f + expf(-g[e])));
            o[e] = __fmul_rn(activated, u[e]);
        }
        store8(out + c * 8, o);
    }
}

__global__ void swiglu_kernel(View gate, View up, void* out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate.get(i);
    const float activated = rounded(g / (1.0f + expf(-g)), gate.bf16);
    put(out, i, __fmul_rn(activated, up.get(i)), gate.bf16);
}

// ========================================================================================= Rotary
// The PyTorch form casts the cos and sin tables to the activation dtype, rounds q * cos and
// rotate_half(q) * sin as two separate products, then rounds their sum once (add computes
// self + 1 * other). On the vectorised path one thread rotates 8 channel pairs (d, d + D/2) of the head
// vector at one (batch, head, position); the outputs are dense.
struct Heads {
    int64_t stride[3];  // strides of batch, head, position
    uint32_t heads;
};

template <typename T, typename TC>
__global__ void __launch_bounds__(256) rotary_vec_kernel(
    const T* __restrict__ q, const T* __restrict__ k, const TC* __restrict__ c, const TC* __restrict__ s,
    T* __restrict__ oq, T* __restrict__ ok, Heads hq, Heads hk, int64_t cb, int64_t ct, int64_t sb, int64_t st,
    uint32_t length, uint32_t width, uint32_t items_q, uint32_t items) {
    // The host keeps items below 2^31, so splitting an index divides in 32 bits.
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= items) return;
    const bool query = i < items_q;
    if (!query) i -= items_q;
    // Selecting field by field keeps both structs in registers.
    const uint32_t heads = query ? hq.heads : hk.heads;
    const int64_t stride_b = query ? hq.stride[0] : hk.stride[0];
    const int64_t stride_h = query ? hq.stride[1] : hk.stride[1];
    const int64_t stride_t = query ? hq.stride[2] : hk.stride[2];
    const uint32_t chunks = width / 16;
    const uint32_t row = i / chunks;
    const uint32_t d = (i - row * chunks) * 8;
    const uint32_t half = width / 2;
    const uint32_t t = row % length;
    const uint32_t bh = row / length;
    const uint32_t head = bh % heads;
    const uint32_t b = bh / heads;
    const T* src = (query ? q : k) + b * stride_b + head * stride_h + t * stride_t;
    T* dst = (query ? oq : ok) + static_cast<int64_t>(row) * width;
    const TC* crow = c + b * cb + t * ct;
    const TC* srow = s + b * sb + t * st;
    float x1[8], x2[8], c1[8], c2[8], s1[8], s2[8], o1[8], o2[8];
    load8(src + d, x1);
    load8(src + d + half, x2);
    load8(crow + d, c1);
    load8(crow + d + half, c2);
    load8(srow + d, s1);
    load8(srow + d + half, s2);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        // rotate_half maps (x1, x2) to (-x2, x1).
        o1[e] = __fadd_rn(round_to<T>(__fmul_rn(x1[e], round_to<T>(c1[e]))),
                          round_to<T>(__fmul_rn(-x2[e], round_to<T>(s1[e]))));
        o2[e] = __fadd_rn(round_to<T>(__fmul_rn(x2[e], round_to<T>(c2[e]))),
                          round_to<T>(__fmul_rn(x1[e], round_to<T>(s2[e]))));
    }
    store8(dst + d, o1);
    store8(dst + d + half, o2);
}

__global__ void rotary_kernel(View q, View k, View c, View s, void* oq, void* ok,
                              int64_t nq, int64_t nk) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nq + nk) return;
    const bool query = i < nq;
    const View v = query ? q : k;
    void* output = query ? oq : ok;
    if (!query) i -= nq;
    const int64_t width = v.size[3];
    const int64_t d = i % width;
    const int64_t t = i / width % v.size[2];
    const int64_t b = i / (width * v.size[2] * v.size[1]);
    const int64_t table = (b * v.size[2] + t) * width + d;
    const int64_t other = d < width / 2 ? i + width / 2 : i - width / 2;
    const float half = (d < width / 2 ? -1.0f : 1.0f) * v.get(other);
    const float a = rounded(__fmul_rn(v.get(i), rounded(c.get(table), v.bf16)), v.bf16);
    const float z = rounded(__fmul_rn(half, rounded(s.get(table), v.bf16)), v.bf16);
    put(output, i, __fadd_rn(a, z), v.bf16);
}

// ========================================================================================= Choice
// The greedy token choice of one decoding step: guided = c + w * (c - u) as three tensor operations, each
// rounded; then log_softmax(guided.float()), its argmax, and the log-probability at the argmax. For a
// float row of at most 2048 columns PyTorch's log_softmax runs softmax_warp_forward (SoftMax.cu and
// PersistentSoftmax.cuh in PyTorch 2.11), and this kernel repeats it for rows of up to 1024 columns. One
// warp per row; P is the column count rounded up to a power of two, and min(P, 32) lanes take part; lane l
// holds the columns l + 32 * i, with -inf past the last column. Each lane's maximum starts from its first
// element and keeps max > e ? max : e, then a butterfly takes a < b ? b : a. The sum adds exp(e - max),
// contracted as in PyTorch's build, and a butterfly reduces it; then the log, and e - max - log_sum.
// at::argmax picks the first NaN if there is one, otherwise the first maximum (SharedReduceOps.h).
constexpr int kChoiceWarps = 8;

// The order at::argmax ranks by: a NaN before everything, then the larger value, then the lower index.
__device__ __forceinline__ bool argmax_before(float a, int ia, float b, int ib) {
    if (isnan(a)) return isnan(b) ? ia < ib : true;
    return a == b ? ia < ib : a > b;
}

template <typename T, int N, bool kGuided>
__global__ void __launch_bounds__(kChoiceWarps * 32) choice_rows_kernel(
    const T* __restrict__ c, Rows cr, int64_t cs, const T* __restrict__ u, Rows ur, int64_t us,
    int64_t* __restrict__ ids, float* __restrict__ scores, int64_t rows, int vocab, int lanes, float scale) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kChoiceWarps + threadIdx.x / 32;
    if (row >= rows) return;  // the same for every lane of the warp
    const int lane = threadIdx.x % 32;
    const T* crow = c + cr.offset(static_cast<uint32_t>(row));
    const T* urow = kGuided ? u + ur.offset(static_cast<uint32_t>(row)) : nullptr;
    // The loads are unconditional (a column past the vocabulary reads the last real column and is replaced
    // below), so no load waits behind the branch that uses it.
    T raw_c[N], raw_u[kGuided ? N : 1];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int64_t j = min(lane + 32 * i, vocab - 1);
        raw_c[i] = crow[j * cs];
        if constexpr (kGuided) raw_u[i] = urow[j * us];
    }
    float v[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        v[i] = to_float(raw_c[i]);
        if constexpr (kGuided) {
            const float difference = round_to<T>(__fsub_rn(v[i], to_float(raw_u[i])));
            v[i] = round_to<T>(__fadd_rn(v[i], round_to<T>(__fmul_rn(difference, scale))));
        }
        if (lane + 32 * i >= vocab) v[i] = -INFINITY;
    }
    // With P < 32 PyTorch launches fewer lanes. Here the extra lanes hold -inf, which changes no maximum,
    // and they add nothing to the sum.
    const bool present = lane < lanes;
    float maximum = v[0];
#pragma unroll
    for (int i = 0; i < N; ++i) maximum = maximum > v[i] ? maximum : v[i];
    for (int delta = 16; delta; delta >>= 1) {
        const float other = __shfl_xor_sync(0xffffffff, maximum, delta);
        maximum = maximum < other ? other : maximum;
    }
    float total = 0;
    if (present) {
#pragma unroll
        for (int i = 0; i < N; ++i) total += expf(v[i] - maximum);
    }
    const float log_z = logf(warp_sum(total));
    float best = 0;
    int index = -1;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int j = lane + 32 * i;
        if (j < vocab) {
            const float lp = __fsub_rn(__fsub_rn(v[i], maximum), log_z);
            if (index < 0 || argmax_before(lp, j, best, index)) {
                best = lp;
                index = j;
            }
        }
    }
    // The ranking is a total order, so merging the lanes in any order yields the column at::argmax picks.
    for (int delta = 16; delta; delta >>= 1) {
        const float other = __shfl_xor_sync(0xffffffff, best, delta);
        const int other_index = __shfl_xor_sync(0xffffffff, index, delta);
        if (other_index >= 0 && (index < 0 || argmax_before(other, other_index, best, index))) {
            best = other;
            index = other_index;
        }
    }
    if (lane == 0) {
        ids[row] = index;
        scores[row] = best;
    }
}

int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

// The number of 4-element vectors each thread of the RMSNorm kernel holds: 1, 2, 4, 8 or 16.
template <typename F>
void dispatch_norm_vectors(int64_t n, F&& f) {
    if (n <= 1) f(std::integral_constant<int, 1>{});
    else if (n <= 2) f(std::integral_constant<int, 2>{});
    else if (n <= 4) f(std::integral_constant<int, 4>{});
    else if (n <= 8) f(std::integral_constant<int, 8>{});
    else f(std::integral_constant<int, kMaxNormVectors>{});
}

// Rows that this kernel reads exactly as PyTorch's vectorised kernel reads them (PyTorch first makes a
// strided input contiguous, which also aligns it).
bool norm_rows_ok(const Tensor& x) { return row_vectorizable(x, 4); }
}  // namespace

Pair norm_cuda(const Tensor& x, const std::optional<Tensor>& r, const Tensor& w, double eps) {
    const c10::cuda::CUDAGuard guard(x.device());
    const auto dtype = r ? at::promote_types(x.scalar_type(), r->scalar_type()) : x.scalar_type();
    const int64_t width = x.size(-1);
    const int64_t rows = x.numel() / width;
    const int64_t per_thread = ceil_div(width / 4, kNormThreads);
    // Every other case runs the ATen operators: F.rms_norm takes its composite path when the weight's
    // dtype differs from the input's, and its two-kernel Welford path for a contiguous input that is not
    // aligned to 4 elements.
    const bool fast = width % 4 == 0 && per_thread <= kMaxNormVectors && rows <= kMaxRows
        && w.scalar_type() == dtype && w.stride(0) == 1 && aligned(w, 4 * w.element_size())
        && norm_rows_ok(x) && (!r || norm_rows_ok(*r));
    if (!fast) {
        const Tensor h = r ? at::add(x, *r).contiguous() : x;
        return {r ? h : Tensor(), at::rms_norm(h, {width}, w, eps).contiguous()};
    }
    auto options = x.options().dtype(dtype);
    auto out = at::empty(x.sizes(), options);
    // Without a residual only the normalised output is allocated.
    auto h = r ? at::empty(x.sizes(), options) : Tensor();
    if (!x.numel()) return {h, out};
    auto stream = at::cuda::getCurrentCUDAStream();
    const int vectors = static_cast<int>(width / 4);
    const float n = static_cast<float>(width);
    const float e = static_cast<float>(eps);
    dispatch_float(x.scalar_type(), [&](auto tx) {
        using TX = typename decltype(tx)::type;
        dispatch_float(w.scalar_type(), [&](auto tw) {
            using TW = typename decltype(tw)::type;
            if (!r) {
                dispatch_norm_vectors(per_thread, [&](auto v) {
                    rms_rows_kernel<TX, TX, TW, TX, false, decltype(v)::value><<<rows, kNormThreads, 0, stream>>>(
                        static_cast<const TX*>(x.const_data_ptr()), rows_of(x), nullptr, Rows{},
                        static_cast<const TW*>(w.const_data_ptr()), nullptr,
                        static_cast<TX*>(out.mutable_data_ptr()), vectors, n, e);
                });
                return;
            }
            dispatch_float(r->scalar_type(), [&](auto tr) {
                using TR = typename decltype(tr)::type;
                using TO = std::conditional_t<std::is_same_v<TX, float> || std::is_same_v<TR, float>,
                                              float, __nv_bfloat16>;
                dispatch_norm_vectors(per_thread, [&](auto v) {
                    rms_rows_kernel<TX, TR, TW, TO, true, decltype(v)::value><<<rows, kNormThreads, 0, stream>>>(
                        static_cast<const TX*>(x.const_data_ptr()), rows_of(x),
                        static_cast<const TR*>(r->const_data_ptr()), rows_of(*r),
                        static_cast<const TW*>(w.const_data_ptr()), static_cast<TO*>(h.mutable_data_ptr()),
                        static_cast<TO*>(out.mutable_data_ptr()), vectors, n, e);
                });
            });
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {h, out};
}

Tensor swiglu_cuda(const Tensor& gate, const Tensor& up) {
    const c10::cuda::CUDAGuard guard(gate.device());
    auto out = at::empty(gate.sizes(), gate.options());
    if (!gate.numel()) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool fast = gate.is_contiguous() && up.is_contiguous() && gate.numel() % 8 == 0
        && aligned(gate, 16) && aligned(up, 16);
    if (!fast) {
        swiglu_kernel<<<(gate.numel() + 255) / 256, 256, 0, stream>>>(
            view(gate), view(up), out.mutable_data_ptr(), gate.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }
    const int64_t vectors = gate.numel() / 8;
    const int64_t blocks = std::min<int64_t>(ceil_div(vectors, 256), int64_t{1} << 20);
    dispatch_float(gate.scalar_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        swiglu_vec_kernel<T><<<blocks, 256, 0, stream>>>(
            static_cast<const T*>(gate.const_data_ptr()), static_cast<const T*>(up.const_data_ptr()),
            static_cast<T*>(out.mutable_data_ptr()), vectors);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

Pair rotary_cuda(const Tensor& q, const Tensor& k, const Tensor& c, const Tensor& s) {
    const c10::cuda::CUDAGuard guard(q.device());
    auto oq = at::empty(q.sizes(), q.options());
    auto ok = at::empty(k.sizes(), k.options());
    if (!(q.numel() + k.numel())) return {oq, ok};
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t width = q.size(3);
    const bool fast = width % 16 == 0 && c.scalar_type() == s.scalar_type() && row_vectorizable(q, 8)
        && row_vectorizable(k, 8) && row_vectorizable(c, 8) && row_vectorizable(s, 8)
        && (q.numel() + k.numel()) / 16 <= kMaxRows;
    if (!fast) {
        rotary_kernel<<<(q.numel() + k.numel() + 255) / 256, 256, 0, stream>>>(
            view(q), view(k), view(c), view(s), oq.mutable_data_ptr(), ok.mutable_data_ptr(),
            q.numel(), k.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {oq, ok};
    }
    const auto items_q = static_cast<uint32_t>(q.numel() / 16);
    const auto items = static_cast<uint32_t>(items_q + k.numel() / 16);
    const Heads hq{{q.stride(0), q.stride(1), q.stride(2)}, static_cast<uint32_t>(q.size(1))};
    const Heads hk{{k.stride(0), k.stride(1), k.stride(2)}, static_cast<uint32_t>(k.size(1))};
    dispatch_float(q.scalar_type(), [&](auto tq) {
        using T = typename decltype(tq)::type;
        dispatch_float(c.scalar_type(), [&](auto tc) {
            using TC = typename decltype(tc)::type;
            rotary_vec_kernel<T, TC><<<ceil_div(items, 256), 256, 0, stream>>>(
                static_cast<const T*>(q.const_data_ptr()), static_cast<const T*>(k.const_data_ptr()),
                static_cast<const TC*>(c.const_data_ptr()), static_cast<const TC*>(s.const_data_ptr()),
                static_cast<T*>(oq.mutable_data_ptr()), static_cast<T*>(ok.mutable_data_ptr()), hq, hk,
                c.stride(0), c.stride(1), s.stride(0), s.stride(1), static_cast<uint32_t>(q.size(2)),
                static_cast<uint32_t>(width), items_q, items);
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {oq, ok};
}

namespace {
template <typename T, int N>
void launch_choice(const Tensor& c, const std::optional<Tensor>& u, Tensor& ids, Tensor& scores,
                   int64_t vocab, int lanes, float scale, cudaStream_t stream) {
    const int64_t rows = ids.numel();
    const Tensor& uu = u ? *u : c;
    auto kernel = u ? choice_rows_kernel<T, N, true> : choice_rows_kernel<T, N, false>;
    kernel<<<ceil_div(rows, kChoiceWarps), kChoiceWarps * 32, 0, stream>>>(
        static_cast<const T*>(c.const_data_ptr()), rows_of(c), c.stride(3),
        static_cast<const T*>(uu.const_data_ptr()), rows_of(uu), uu.stride(3),
        ids.mutable_data_ptr<int64_t>(), scores.mutable_data_ptr<float>(), rows, static_cast<int>(vocab),
        lanes, scale);
}

// The PyTorch operations themselves, for rows wider than the warp kernel covers.
Pair eager_choice(const Tensor& c, const std::optional<Tensor>& u, int64_t vocab, double scale) {
    const Tensor cond = c.narrow(-1, 0, vocab);
    const Tensor guided = u ? at::add(cond, at::mul(at::sub(cond, u->narrow(-1, 0, vocab)), scale)) : cond;
    const Tensor lp = at::log_softmax(guided.to(at::kFloat), -1);
    const Tensor ids = lp.argmax(-1);
    return {ids, lp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)};
}
}  // namespace

Pair choice_cuda(const Tensor& c, const std::optional<Tensor>& u, int64_t vocab, double scale) {
    const c10::cuda::CUDAGuard guard(c.device());
    auto shape = c.sizes().vec();
    shape.pop_back();
    if (vocab > 32 * 32 || c.numel() / c.size(3) > kMaxRows) return eager_choice(c, u, vocab, scale);
    auto ids = at::empty(shape, c.options().dtype(at::kLong));
    auto scores = at::empty(shape, c.options().dtype(at::kFloat));
    if (!ids.numel()) return {ids, scores};
    auto stream = at::cuda::getCurrentCUDAStream();
    const float g = static_cast<float>(scale);
    int64_t power = 1;
    while (power < vocab) power *= 2;
    const int lanes = static_cast<int>(std::min<int64_t>(power, 32));
    // Columns per lane, P / min(P, 32) (WARP_ITERATIONS in PyTorch's kernel).
    const int64_t per_lane = power / lanes;
    dispatch_float(c.scalar_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if (per_lane == 1) launch_choice<T, 1>(c, u, ids, scores, vocab, lanes, g, stream);
        else if (per_lane == 2) launch_choice<T, 2>(c, u, ids, scores, vocab, lanes, g, stream);
        else if (per_lane == 4) launch_choice<T, 4>(c, u, ids, scores, vocab, lanes, g, stream);
        else if (per_lane == 8) launch_choice<T, 8>(c, u, ids, scores, vocab, lanes, g, stream);
        else if (per_lane == 16) launch_choice<T, 16>(c, u, ids, scores, vocab, lanes, g, stream);
        else launch_choice<T, 32>(c, u, ids, scores, vocab, lanes, g, stream);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ids, scores};
}

// =============================================================================== MOSS codec operators
// Two operators of the Transformer layers of the MOSS Audio Tokenizer, the codec the processor runs in
// float32: the rotation of its rotary embedding (apply_rope) and its residual add after a layer scale. They
// take float32 tensors only. PyTorch runs each product, sum and difference of these as a kernel of its own,
// which rounds it to float32; here each is one __f*_rn intrinsic, rounded on its own the same way, and never
// fused into a multiply-add. One thread computes one output pair or element, with 64-bit indices.
namespace {
// apply_rope with the heads before the time axis: the last dimension of q and k is D/2 pairs (r, m), at
// channels 2i and 2i + 1, and the float32 PyTorch form computes r * cos - m * sin and r * sin + m * cos
// as four rounded products, then a rounded difference and a rounded sum. One thread rotates one pair of q
// and the same pair of k, at one (batch, head, position), reading the tables once for both. q and k are
// read through their batch, head and position strides (they are views of one projection); the tables and
// the outputs are dense.
struct HeadStrides {
    int64_t batch, head, time;
};

__global__ void __launch_bounds__(256) rope_interleaved_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ c,
    const float* __restrict__ s, float* __restrict__ oq, float* __restrict__ ok, HeadStrides sq,
    HeadStrides sk, int64_t heads, int64_t length, int64_t pairs, int64_t items) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= items) return;
    const int64_t p = i % pairs;
    const int64_t row = i / pairs;  // (batch * heads + head) * length + position
    const int64_t t = row % length;
    const int64_t head = row / length % heads;
    const int64_t b = row / length / heads;
    const int64_t table = (b * length + t) * pairs + p;  // the tables are (B, 1, T, D/2)
    const float cv = c[table];
    const float sv = s[table];
    const float* qp = q + b * sq.batch + head * sq.head + t * sq.time + 2 * p;
    const float* kp = k + b * sk.batch + head * sk.head + t * sk.time + 2 * p;
    const float qr = qp[0], qm = qp[1], kr = kp[0], km = kp[1];
    // The outputs are dense (B, H, T, D): pair i of the flattened pairs is at 2i.
    oq[2 * i] = __fsub_rn(__fmul_rn(qr, cv), __fmul_rn(qm, sv));
    oq[2 * i + 1] = __fadd_rn(__fmul_rn(qr, sv), __fmul_rn(qm, cv));
    ok[2 * i] = __fsub_rn(__fmul_rn(kr, cv), __fmul_rn(km, sv));
    ok[2 * i + 1] = __fadd_rn(__fmul_rn(kr, sv), __fmul_rn(km, cv));
}

// The layer's residual add, x + layer_scale(update), where the layer scale computes scale * update: one
// rounded product, then one rounded sum. x, update and the output are dense (..., C), scale is (C,).
__global__ void __launch_bounds__(256) scale_residual_kernel(
    const float* __restrict__ x, const float* __restrict__ scale, const float* __restrict__ u,
    float* __restrict__ y, int64_t channels, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = __fadd_rn(x[i], __fmul_rn(scale[i % channels], u[i]));
}
}  // namespace

Pair rope_interleaved_cuda(const Tensor& q, const Tensor& k, const Tensor& c, const Tensor& s) {
    const c10::cuda::CUDAGuard guard(q.device());
    auto oq = at::empty(q.sizes(), q.options());
    auto ok = at::empty(k.sizes(), k.options());
    const int64_t items = q.numel() / 2;  // the channel pairs of q; k has as many
    if (!items) return {oq, ok};
    auto stream = at::cuda::getCurrentCUDAStream();
    const HeadStrides sq{q.stride(0), q.stride(1), q.stride(2)};
    const HeadStrides sk{k.stride(0), k.stride(1), k.stride(2)};
    rope_interleaved_kernel<<<ceil_div(items, 256), 256, 0, stream>>>(
        static_cast<const float*>(q.const_data_ptr()), static_cast<const float*>(k.const_data_ptr()),
        static_cast<const float*>(c.const_data_ptr()), static_cast<const float*>(s.const_data_ptr()),
        static_cast<float*>(oq.mutable_data_ptr()), static_cast<float*>(ok.mutable_data_ptr()), sq, sk,
        q.size(1), q.size(2), q.size(3) / 2, items);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {oq, ok};
}

Tensor scale_residual_cuda(const Tensor& x, const Tensor& scale, const Tensor& update) {
    const c10::cuda::CUDAGuard guard(x.device());
    auto out = at::empty(x.sizes(), x.options());
    if (!x.numel()) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    scale_residual_kernel<<<ceil_div(x.numel(), 256), 256, 0, stream>>>(
        static_cast<const float*>(x.const_data_ptr()), static_cast<const float*>(scale.const_data_ptr()),
        static_cast<const float*>(update.const_data_ptr()), static_cast<float*>(out.mutable_data_ptr()),
        x.size(-1), x.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
