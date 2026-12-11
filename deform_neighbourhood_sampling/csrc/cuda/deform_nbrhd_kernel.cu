// CUDA kernels of deform_neighbourhood_sampling::deform_neighbourhood (forward and backward).
//
// Built against the LibTorch stable ABI (torch/csrc/stable, torch/headeronly): the binary runs on every torch >= the
// TORCH_TARGET_VERSION of setup.py.
//
// Semantics (the same as the deformable im2col of torchvision's deform_conv2d, without the modulation mask):
//   output[n, c * K + k, oy, ox] = bilinear(input[n, c], y, x),  k = i * kw + j,  g = c / (C / G),
//   y = oy * stride_h - pad_h + i * dilation_h + offset[n, g, k, 0, oy, ox],
//   x = ox * stride_w - pad_w + j * dilation_w + offset[n, g, k, 1, oy, ox],
// with offset viewed as (N, G, K, 2, Ho, Wo) and zero padding: corners outside the image count as 0.
//
// Parallelization: one thread per (n, g, k, oy, ox) computes the sampling position and the bilinear weights once and
// loops over the C / G channels of its group, so the offsets are read once per position and consecutive threads
// (consecutive ox) read and write consecutive addresses. The whole batch is processed by one launch.
// Coordinates, weights and accumulations use float (double for double tensors), also for half/bfloat16 inputs.
//
// Adapted from torchvision/csrc/ops/cuda/deform_conv2d_kernel.cu (BSD-3-Clause), itself based on
// https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch and MSRA's Deformable ConvNets (MIT); their
// notices follow.
//
// /*!
//  ******************* BEGIN Caffe Copyright Notice and Disclaimer
//  *****************
//  *
//  * COPYRIGHT
//  *
//  * All contributions by the University of California:
//  * Copyright (c) 2014-2017 The Regents of the University of California (Regents)
//  * All rights reserved.
//  *
//  * All other contributions:
//  * Copyright (c) 2014-2017, the respective contributors
//  * All rights reserved.
//  *
//  * Caffe uses a shared copyright model: each contributor holds copyright over
//  * their contributions to Caffe. The project versioning records all such
//  * contribution and copyright details. If a contributor wants to further mark
//  * their specific copyright on a particular contribution, they should indicate
//  * their copyright solely in the commit message of the change when it is
//  * committed.
//  *
//  * LICENSE
//  *
//  * Redistribution and use in source and binary forms, with or without
//  * modification, are permitted provided that the following conditions are met:
//  *
//  * 1. Redistributions of source code must retain the above copyright notice,
//  *this list of conditions and the following disclaimer.
//  * 2. Redistributions in binary form must reproduce the above copyright notice,
//  * this list of conditions and the following disclaimer in the documentation
//  * and/or other materials provided with the distribution.
//  *
//  * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
//  *AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
//  *IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
//  * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE
//  *FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
//  *DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
//  *SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
//  *CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
//  *OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
//  *OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//  *
//  * CONTRIBUTION AGREEMENT
//  *
//  * By contributing to the BVLC/caffe repository through pull-request, comment,
//  * or otherwise, the contributor releases their content to the
//  * license and copyright terms herein.
//  *
//  ***************** END Caffe Copyright Notice and Disclaimer
//  *********************
//  *
//  * Copyright (c) 2018 Microsoft
//  * Licensed under The MIT License [see LICENSE for details]
//  * \file modulated_deformable_im2col.cuh
//  * \brief Function definitions of converting an image to
//  * column matrix based on kernel, padding, dilation, and offset.
//  * These functions are mainly used in deformable convolution operators.
//  * \ref: https://arxiv.org/abs/1703.06211
//  * \author Yuwen Xiong, Haozhi Qi, Jifeng Dai, Xizhou Zhu, Han Hu, Dazhi Cheng
//  */
//
// // modified from
// // https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch/blob/mmdetection/mmdet/ops/dcn/src/deform_conv_cuda_kernel.cu
//
// // modified from
// // https://github.com/open-mmlab/mmdetection/blob/master/mmdet/ops/dcn/src/deform_conv_cuda.cpp
//
// // modified from
// // https://github.com/pytorch/vision/blob/main/torchvision/csrc/ops/cuda/deform_conv2d_kernel.cu

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <tuple>
#include <type_traits>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/Dispatch_v2.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/Half.h>

namespace deform_neighbourhood_sampling {
namespace {

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

constexpr int kThreads = 256;

// Arithmetic type of a storage type: float for float/half/bfloat16, double for double.
template <typename T>
using opmath_t = std::conditional_t<std::is_same_v<T, double>, double, float>;

template <typename index_t>
struct Geometry {
  index_t batch, channels, height, width;  // input (N, C, H, W)
  index_t out_h, out_w;                    // output spatial size
  index_t nbrhd_h, nbrhd_w;                // neighbourhood (kh, kw), K = kh * kw
  index_t stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w;
  index_t groups;  // offset groups G
};

// Bilinear sampling of one H x W plane at (y, x) with zero padding: the four corner indices (clamped into the
// plane, so that reading them is always safe) and their weights (zero for corners outside the image).
template <typename acc_t, typename index_t>
struct Bilinear {
  index_t idx[4];  // (y0, x0), (y0, x1), (y1, x0), (y1, x1)
  acc_t w[4];
  acc_t ly, lx;    // fractional parts, for the derivatives
  bool valid[4];

  __device__ Bilinear(acc_t y, acc_t x, index_t height, index_t width) {
    // Outside (-1, H) x (-1, W) every corner is outside the image; the negated test also catches NaN.
    if (!(y > acc_t(-1) && y < acc_t(height) && x > acc_t(-1) && x < acc_t(width))) {
      for (int q = 0; q < 4; ++q) {
        idx[q] = 0;
        w[q] = 0;
        valid[q] = false;
      }
      ly = lx = 0;
      return;
    }
    const acc_t y_floor = floor(y), x_floor = floor(x);
    const index_t y0 = static_cast<index_t>(y_floor), x0 = static_cast<index_t>(x_floor);
    const index_t y1 = y0 + 1, x1 = x0 + 1;
    ly = y - y_floor;
    lx = x - x_floor;
    const acc_t hy = 1 - ly, hx = 1 - lx;
    valid[0] = y0 >= 0 && x0 >= 0;
    valid[1] = y0 >= 0 && x1 < width;
    valid[2] = y1 < height && x0 >= 0;
    valid[3] = y1 < height && x1 < width;
    const index_t ys[4] = {y0, y0, y1, y1}, xs[4] = {x0, x1, x0, x1};
    const acc_t ws[4] = {hy * hx, hy * lx, ly * hx, ly * lx};
    for (int q = 0; q < 4; ++q) {
      idx[q] = valid[q] ? ys[q] * width + xs[q] : 0;
      w[q] = valid[q] ? ws[q] : acc_t(0);
    }
  }
};

// Decomposes a flat thread index into (n, g, k, oy, ox), ox fastest.
template <typename index_t>
__device__ void unravel(index_t index, const Geometry<index_t>& p, index_t& n, index_t& g, index_t& k, index_t& oy,
                        index_t& ox) {
  ox = index % p.out_w;
  index /= p.out_w;
  oy = index % p.out_h;
  index /= p.out_h;
  const index_t num_nbrs = p.nbrhd_h * p.nbrhd_w;
  k = index % num_nbrs;
  index /= num_nbrs;
  g = index % p.groups;
  n = index / p.groups;
}

// Sampling position of neighbour k of output pixel (oy, ox), before the offset.
template <typename acc_t, typename index_t>
__device__ void base_position(const Geometry<index_t>& p, index_t k, index_t oy, index_t ox, acc_t& y, acc_t& x) {
  const index_t i = k / p.nbrhd_w, j = k % p.nbrhd_w;
  y = static_cast<acc_t>(oy * p.stride_h - p.pad_h + i * p.dilation_h);
  x = static_cast<acc_t>(ox * p.stride_w - p.pad_w + j * p.dilation_w);
}

template <typename scalar_t, typename offset_t, typename index_t>
__global__ void deform_neighbourhood_forward_kernel(const scalar_t* __restrict__ input,
                                                    const offset_t* __restrict__ offset,
                                                    scalar_t* __restrict__ output, const Geometry<index_t> p,
                                                    const index_t total) {
  using acc_t = opmath_t<scalar_t>;
  const index_t num_nbrs = p.nbrhd_h * p.nbrhd_w;
  const index_t plane = p.height * p.width;
  const index_t out_plane = p.out_h * p.out_w;
  const index_t group_channels = p.channels / p.groups;

  for (index_t index = blockIdx.x * static_cast<index_t>(blockDim.x) + threadIdx.x; index < total;
       index += static_cast<index_t>(blockDim.x) * gridDim.x) {
    index_t n, g, k, oy, ox;
    unravel(index, p, n, g, k, oy, ox);
    const index_t pixel = oy * p.out_w + ox;

    // offset (N, G, K, 2, Ho, Wo): (dy, dx) of neighbour k of group g
    const offset_t* off = offset + ((n * p.groups + g) * num_nbrs + k) * 2 * out_plane + pixel;
    acc_t y, x;
    base_position(p, k, oy, ox, y, x);
    y += static_cast<acc_t>(off[0]);
    x += static_cast<acc_t>(off[out_plane]);
    const Bilinear<acc_t, index_t> b(y, x, p.height, p.width);

    const index_t c0 = g * group_channels;
    const scalar_t* in = input + (n * p.channels + c0) * plane;
    scalar_t* out = output + ((n * p.channels + c0) * num_nbrs + k) * out_plane + pixel;
#pragma unroll 4
    for (index_t c = 0; c < group_channels; ++c) {
      acc_t value = 0;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (b.valid[q]) {  // skipped, not multiplied by 0: a corner outside must not propagate an inf/NaN of pixel 0
          value += b.w[q] * static_cast<acc_t>(in[b.idx[q]]);
        }
      }
      *out = static_cast<scalar_t>(value);
      in += plane;
      out += num_nbrs * out_plane;
    }
  }
}

// Backward of the forward kernel, with the same parallelization. Gradient w.r.t. the input: every sample adds
// weight * grad to its (up to) four corners, so it is an atomic scatter (non-deterministic order of the float
// additions) into grad_input, an acc_t buffer. Gradient w.r.t. the offsets: each thread owns its (dy, dx) pair and
// sums d bilinear / d(y, x) * grad over the channels of its group, so it is a plain store (deterministic).
template <typename scalar_t, typename offset_t, typename index_t, bool kGradInput, bool kGradOffset>
__global__ void deform_neighbourhood_backward_kernel(const scalar_t* __restrict__ grad_output,
                                                     const scalar_t* __restrict__ input,
                                                     const offset_t* __restrict__ offset,
                                                     opmath_t<scalar_t>* __restrict__ grad_input,
                                                     offset_t* __restrict__ grad_offset, const Geometry<index_t> p,
                                                     const index_t total) {
  using acc_t = opmath_t<scalar_t>;
  const index_t num_nbrs = p.nbrhd_h * p.nbrhd_w;
  const index_t plane = p.height * p.width;
  const index_t out_plane = p.out_h * p.out_w;
  const index_t group_channels = p.channels / p.groups;

  for (index_t index = blockIdx.x * static_cast<index_t>(blockDim.x) + threadIdx.x; index < total;
       index += static_cast<index_t>(blockDim.x) * gridDim.x) {
    index_t n, g, k, oy, ox;
    unravel(index, p, n, g, k, oy, ox);
    const index_t pixel = oy * p.out_w + ox;

    const index_t off_index = ((n * p.groups + g) * num_nbrs + k) * 2 * out_plane + pixel;
    acc_t y, x;
    base_position(p, k, oy, ox, y, x);
    y += static_cast<acc_t>(offset[off_index]);
    x += static_cast<acc_t>(offset[off_index + out_plane]);
    const Bilinear<acc_t, index_t> b(y, x, p.height, p.width);
    // d bilinear / dy = sum_q dwy[q] v[q], d bilinear / dx = sum_q dwx[q] v[q] (corners outside count as v = 0)
    const acc_t hy = 1 - b.ly, hx = 1 - b.lx;
    const acc_t dwy[4] = {-hx, -b.lx, hx, b.lx};
    const acc_t dwx[4] = {-hy, hy, -b.ly, b.ly};

    const index_t c0 = g * group_channels;
    const scalar_t* in = input + (n * p.channels + c0) * plane;
    const scalar_t* gout = grad_output + ((n * p.channels + c0) * num_nbrs + k) * out_plane + pixel;
    acc_t* gin = kGradInput ? grad_input + (n * p.channels + c0) * plane : nullptr;
    acc_t grad_y = 0, grad_x = 0;
#pragma unroll 4
    for (index_t c = 0; c < group_channels; ++c) {
      const acc_t go = static_cast<acc_t>(*gout);
      if constexpr (kGradInput) {
        if (go != acc_t(0)) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            if (b.valid[q]) {
              atomicAdd(gin + b.idx[q], b.w[q] * go);
            }
          }
        }
        gin += plane;
      }
      if constexpr (kGradOffset) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          if (b.valid[q]) {
            const acc_t v = static_cast<acc_t>(in[b.idx[q]]);
            grad_y += dwy[q] * v * go;
            grad_x += dwx[q] * v * go;
          }
        }
        in += plane;
      }
      gout += num_nbrs * out_plane;
    }
    if constexpr (kGradOffset) {
      grad_offset[off_index] = static_cast<offset_t>(grad_y);
      grad_offset[off_index + out_plane] = static_cast<offset_t>(grad_x);
    }
  }
}

// Output size of one dimension; 0 when the (dilated) neighbourhood does not fit in the padded input (checked before
// dividing: C++ division truncates towards zero, so a negative numerator must not reach it).
int64_t out_size(int64_t in, int64_t nbrhd, int64_t stride, int64_t pad, int64_t dilation) {
  const int64_t room = in + 2 * pad - (dilation * (nbrhd - 1) + 1);
  return room < 0 ? 0 : room / stride + 1;
}

bool is_reduced_float(ScalarType t) { return t == ScalarType::Half || t == ScalarType::BFloat16; }

// Validates the arguments (the same checks as the fake kernel in ops.py) and returns the geometry.
Geometry<int64_t> check_arguments(const Tensor& input, const Tensor& offset, int64_t nbrhd_h, int64_t nbrhd_w,
                                  int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
                                  int64_t dilation_h, int64_t dilation_w, int64_t groups) {
  STD_TORCH_CHECK(input.dim() == 4, "deform_neighbourhood: input must be 4D (N, C, H, W), got ", input.dim(), "D");
  STD_TORCH_CHECK(offset.dim() == 4, "deform_neighbourhood: offset must be 4D (N, G * 2 * K, Ho, Wo), got ",
                  offset.dim(), "D");
  STD_TORCH_CHECK(input.is_cuda() && offset.is_cuda(), "deform_neighbourhood: input and offset must be CUDA tensors");
  STD_TORCH_CHECK(input.get_device_index() == offset.get_device_index(),
                  "deform_neighbourhood: input and offset must be on the same device");
  const ScalarType dtype = input.scalar_type(), offset_dtype = offset.scalar_type();
  STD_TORCH_CHECK(dtype == ScalarType::Float || dtype == ScalarType::Double || is_reduced_float(dtype),
                  "deform_neighbourhood: input must be float, double, half or bfloat16");
  STD_TORCH_CHECK(offset_dtype == dtype || (is_reduced_float(dtype) && offset_dtype == ScalarType::Float),
                  "deform_neighbourhood: offset must have the dtype of input, or float32 when input is half or "
                  "bfloat16");
  STD_TORCH_CHECK(nbrhd_h > 0 && nbrhd_w > 0, "deform_neighbourhood: neighbourhood_size must be positive, got (",
                  nbrhd_h, ", ", nbrhd_w, ")");
  STD_TORCH_CHECK(stride_h > 0 && stride_w > 0, "deform_neighbourhood: stride must be positive, got (", stride_h,
                  ", ", stride_w, ")");
  STD_TORCH_CHECK(pad_h >= 0 && pad_w >= 0, "deform_neighbourhood: padding must be non-negative, got (", pad_h, ", ",
                  pad_w, ")");
  STD_TORCH_CHECK(dilation_h > 0 && dilation_w > 0, "deform_neighbourhood: dilation must be positive, got (",
                  dilation_h, ", ", dilation_w, ")");
  STD_TORCH_CHECK(groups > 0, "deform_neighbourhood: offset_groups must be positive, got ", groups);
  const int64_t channels = input.size(1);
  STD_TORCH_CHECK(input.size(2) > 0 && input.size(3) > 0, "deform_neighbourhood: input must have non-empty spatial ",
                  "dimensions, got ", input.size(2), " x ", input.size(3));
  STD_TORCH_CHECK(channels % groups == 0, "deform_neighbourhood: the ", channels,
                  " input channels are not divisible by offset_groups = ", groups);
  STD_TORCH_CHECK(offset.size(0) == input.size(0), "deform_neighbourhood: offset has batch size ", offset.size(0),
                  ", input has ", input.size(0));
  STD_TORCH_CHECK(offset.size(1) == groups * 2 * nbrhd_h * nbrhd_w, "deform_neighbourhood: offset has ",
                  offset.size(1), " channels, expected offset_groups * 2 * K = ", groups * 2 * nbrhd_h * nbrhd_w);
  const int64_t out_h = out_size(input.size(2), nbrhd_h, stride_h, pad_h, dilation_h);
  const int64_t out_w = out_size(input.size(3), nbrhd_w, stride_w, pad_w, dilation_w);
  STD_TORCH_CHECK(out_h > 0 && out_w > 0, "deform_neighbourhood: the output would be empty (", out_h, " x ", out_w,
                  "): the neighbourhood does not fit in the padded input");
  STD_TORCH_CHECK(offset.size(2) == out_h && offset.size(3) == out_w, "deform_neighbourhood: offset is ",
                  offset.size(2), " x ", offset.size(3), " spatially, expected the output size ", out_h, " x ", out_w);
  return {input.size(0), channels,  input.size(2), input.size(3), out_h,    out_w,      nbrhd_h, nbrhd_w,
          stride_h,      stride_w,  pad_h,         pad_w,         dilation_h, dilation_w, groups};
}

template <typename index_t>
Geometry<index_t> narrow_geometry(const Geometry<int64_t>& p) {
  return {static_cast<index_t>(p.batch),    static_cast<index_t>(p.channels),   static_cast<index_t>(p.height),
          static_cast<index_t>(p.width),    static_cast<index_t>(p.out_h),      static_cast<index_t>(p.out_w),
          static_cast<index_t>(p.nbrhd_h),  static_cast<index_t>(p.nbrhd_w),    static_cast<index_t>(p.stride_h),
          static_cast<index_t>(p.stride_w), static_cast<index_t>(p.pad_h),      static_cast<index_t>(p.pad_w),
          static_cast<index_t>(p.dilation_h), static_cast<index_t>(p.dilation_w), static_cast<index_t>(p.groups)};
}

// 32-bit indexing when every index fits, with room for the grid-stride increment (index + blockDim * gridDim < 2 *
// total) and for the sampling coordinates (oy * stride - pad + i * dilation); the kernels then do cheaper arithmetic.
bool fits_int32(const Geometry<int64_t>& p, std::initializer_list<int64_t> numels, int64_t total) {
  constexpr int64_t limit = std::numeric_limits<int32_t>::max();
  for (int64_t numel : numels) {
    if (numel > limit) {
      return false;
    }
  }
  const int64_t max_y = p.out_h * p.stride_h + p.pad_h + p.nbrhd_h * p.dilation_h;
  const int64_t max_x = p.out_w * p.stride_w + p.pad_w + p.nbrhd_w * p.dilation_w;
  return 2 * total + kThreads <= limit && max_y <= limit && max_x <= limit;
}

unsigned int num_blocks(int64_t total) {
  const int64_t blocks = (total + kThreads - 1) / kThreads;
  return static_cast<unsigned int>(std::min<int64_t>(blocks, std::numeric_limits<int32_t>::max()));
}

cudaStream_t current_stream(const Tensor& t) {
  return static_cast<cudaStream_t>(torch::stable::accelerator::getCurrentStream(t.get_device_index()).nativeHandle());
}

// Calls f(scalar_t{}, offset_t{}) for the dtypes of input and offset (offset may be float32 for half/bfloat16).
template <typename F>
void dispatch_dtypes(const Tensor& input, const Tensor& offset, F&& f) {
  const bool float_offset = offset.scalar_type() != input.scalar_type();
  THO_DISPATCH_V2(
      input.scalar_type(), "deform_neighbourhood", AT_WRAP([&] {
        if constexpr (std::is_same_v<scalar_t, float> || std::is_same_v<scalar_t, double>) {
          f(scalar_t{}, scalar_t{});
        } else {
          if (float_offset) {
            f(scalar_t{}, float{});
          } else {
            f(scalar_t{}, scalar_t{});
          }
        }
      }),
      AT_EXPAND(AT_FLOATING_TYPES), ScalarType::Half, ScalarType::BFloat16);
}

Tensor deform_neighbourhood_cuda(const Tensor& input_, const Tensor& offset_, int64_t nbrhd_h, int64_t nbrhd_w,
                                 int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
                                 int64_t dilation_h, int64_t dilation_w, int64_t groups) {
  const Geometry<int64_t> p = check_arguments(input_, offset_, nbrhd_h, nbrhd_w, stride_h, stride_w, pad_h, pad_w,
                                              dilation_h, dilation_w, groups);
  torch::stable::accelerator::DeviceGuard guard(input_.get_device_index());
  const Tensor input = torch::stable::contiguous(input_);
  const Tensor offset = torch::stable::contiguous(offset_);
  const int64_t num_nbrs = nbrhd_h * nbrhd_w;
  Tensor output = torch::stable::new_empty(input, {p.batch, p.channels * num_nbrs, p.out_h, p.out_w});
  const int64_t total = p.batch * groups * num_nbrs * p.out_h * p.out_w;
  if (total == 0 || p.channels == 0) {
    return output;
  }
  const cudaStream_t stream = current_stream(input);
  const bool int32 = fits_int32(p, {input.numel(), offset.numel(), output.numel()}, total);
  dispatch_dtypes(input, offset, [&](auto scalar_tag, auto offset_tag) {
    using scalar_t = decltype(scalar_tag);
    using offset_t = decltype(offset_tag);
    const auto* in = input.const_data_ptr<scalar_t>();
    const auto* off = offset.const_data_ptr<offset_t>();
    auto* out = output.mutable_data_ptr<scalar_t>();
    if (int32) {
      deform_neighbourhood_forward_kernel<scalar_t, offset_t, int32_t><<<num_blocks(total), kThreads, 0, stream>>>(
          in, off, out, narrow_geometry<int32_t>(p), static_cast<int32_t>(total));
    } else {
      deform_neighbourhood_forward_kernel<scalar_t, offset_t, int64_t><<<num_blocks(total), kThreads, 0, stream>>>(
          in, off, out, p, total);
    }
    STD_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return output;
}

template <typename scalar_t, typename offset_t, typename index_t, bool kGradInput, bool kGradOffset>
void launch_backward(const scalar_t* gout, const scalar_t* in, const offset_t* off, opmath_t<scalar_t>* gin,
                     offset_t* goff, const Geometry<int64_t>& p, int64_t total, cudaStream_t stream) {
  const auto q = narrow_geometry<index_t>(p);
  deform_neighbourhood_backward_kernel<scalar_t, offset_t, index_t, kGradInput, kGradOffset>
      <<<num_blocks(total), kThreads, 0, stream>>>(gout, in, off, gin, goff, q, static_cast<index_t>(total));
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

// Returns (grad_input, grad_offset); a gradient that is not requested is returned as an empty (0,) tensor.
std::tuple<Tensor, Tensor> deform_neighbourhood_backward_cuda(
    const Tensor& grad_output_, const Tensor& input_, const Tensor& offset_, int64_t nbrhd_h, int64_t nbrhd_w,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t dilation_h, int64_t dilation_w,
    int64_t groups, bool input_requires_grad, bool offset_requires_grad) {
  const Geometry<int64_t> p = check_arguments(input_, offset_, nbrhd_h, nbrhd_w, stride_h, stride_w, pad_h, pad_w,
                                              dilation_h, dilation_w, groups);
  const int64_t num_nbrs = nbrhd_h * nbrhd_w;
  STD_TORCH_CHECK(grad_output_.dim() == 4 && grad_output_.size(0) == p.batch &&
                      grad_output_.size(1) == p.channels * num_nbrs && grad_output_.size(2) == p.out_h &&
                      grad_output_.size(3) == p.out_w,
                  "deform_neighbourhood_backward: grad_output must have the shape of the output");
  STD_TORCH_CHECK(grad_output_.scalar_type() == input_.scalar_type(),
                  "deform_neighbourhood_backward: grad_output must have the dtype of input");
  STD_TORCH_CHECK(grad_output_.is_cuda() && grad_output_.get_device_index() == input_.get_device_index(),
                  "deform_neighbourhood_backward: grad_output must be on the device of input");
  torch::stable::accelerator::DeviceGuard guard(input_.get_device_index());
  const Tensor grad_output = torch::stable::contiguous(grad_output_);
  const Tensor input = torch::stable::contiguous(input_);
  const Tensor offset = torch::stable::contiguous(offset_);

  const bool reduced = is_reduced_float(input.scalar_type());
  // grad_input is accumulated in float for half/bfloat16 inputs (exact float atomics, then one rounding)
  const ScalarType acc_dtype = input.scalar_type() == ScalarType::Double ? ScalarType::Double : ScalarType::Float;
  Tensor grad_input = input_requires_grad
                          ? torch::stable::new_zeros(input, {p.batch, p.channels, p.height, p.width}, acc_dtype)
                          : torch::stable::new_empty(input, {0});
  Tensor grad_offset = offset_requires_grad
                           ? torch::stable::new_empty(offset, {p.batch, offset.size(1), p.out_h, p.out_w})
                           : torch::stable::new_empty(offset, {0});
  const int64_t total = p.batch * groups * num_nbrs * p.out_h * p.out_w;
  if (total > 0 && (input_requires_grad || offset_requires_grad)) {
    if (p.channels == 0) {
      if (offset_requires_grad) {
        torch::stable::zero_(grad_offset);
      }
    } else {
      const cudaStream_t stream = current_stream(input);
      const bool int32 = fits_int32(p, {input.numel(), offset.numel(), grad_output.numel()}, total);
      dispatch_dtypes(input, offset, [&](auto scalar_tag, auto offset_tag) {
        using scalar_t = decltype(scalar_tag);
        using offset_t = decltype(offset_tag);
        using acc_t = opmath_t<scalar_t>;
        const auto* gout = grad_output.const_data_ptr<scalar_t>();
        const auto* in = input.const_data_ptr<scalar_t>();
        const auto* off = offset.const_data_ptr<offset_t>();
        auto* gin = input_requires_grad ? grad_input.mutable_data_ptr<acc_t>() : nullptr;
        auto* goff = offset_requires_grad ? grad_offset.mutable_data_ptr<offset_t>() : nullptr;
        auto launch = [&](auto index_tag) {
          using index_t = decltype(index_tag);
          if (input_requires_grad && offset_requires_grad) {
            launch_backward<scalar_t, offset_t, index_t, true, true>(gout, in, off, gin, goff, p, total, stream);
          } else if (input_requires_grad) {
            launch_backward<scalar_t, offset_t, index_t, true, false>(gout, in, off, gin, goff, p, total, stream);
          } else {
            launch_backward<scalar_t, offset_t, index_t, false, true>(gout, in, off, gin, goff, p, total, stream);
          }
        };
        if (int32) {
          launch(int32_t{});
        } else {
          launch(int64_t{});
        }
      });
    }
  }
  if (input_requires_grad && reduced) {
    grad_input = torch::stable::to(grad_input, input.scalar_type());
  }
  return std::make_tuple(grad_input, grad_offset);
}

}  // namespace

STABLE_TORCH_LIBRARY_IMPL(deform_neighbourhood_sampling, CUDA, m) {
  m.impl("deform_neighbourhood", TORCH_BOX(&deform_neighbourhood_cuda));
  m.impl("deform_neighbourhood_backward", TORCH_BOX(&deform_neighbourhood_backward_cuda));
}

}  // namespace deform_neighbourhood_sampling
