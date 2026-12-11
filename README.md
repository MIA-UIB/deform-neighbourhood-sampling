# deform-neighbourhood-sampling

A PyTorch custom operator that samples a deformable neighbourhood of every output pixel with bilinear
interpolation: the im2col of a deformable convolution ([Dai et al., ICCV 2017](https://arxiv.org/abs/1703.06211),
eq. 2) without the convolution, so that any module can process the K sampled points (attention, non-local
filtering, transforms over the samples, ...).

- CUDA kernels built on the **LibTorch stable ABI**: one binary works with every PyTorch >= 2.14 and every
  CPython >= 3.10 (abi3).
- CPU support through a pure-PyTorch implementation (`deform_neighbourhood_reference`, written like the kernels:
  gathers and scatters of the same four corners).
- Differentiable w.r.t. the input and the offsets, `torch.compile`-compatible (fake kernels), checked with
  `torch.library.opcheck`.
- float32, float64, float16 and bfloat16 (computed in float32), with float32 offsets allowed for 16-bit inputs.

## Usage

```python
import torch
from deform_neighbourhood_sampling import deform_neighbourhood, neighbourhood_grid

x = torch.randn(4, 64, 128, 128, device="cuda")              # (N, C, H, W)
offset = torch.randn(4, 2 * 2 * 9, 128, 128, device="cuda")  # (N, G * 2 * K, Ho, Wo), G = 2 groups, K = 3 x 3
samples = deform_neighbourhood(x, offset, (3, 3), offset_groups=2)  # (N, C * K, Ho, Wo) = (4, 576, 128, 128)
```

`deform_neighbourhood(input, offset, neighbourhood_size, *, stride=1, padding=None, dilation=1, offset_groups=1)`.
Neighbour `k = i * kw + j` of output pixel `(oy, ox)` reads channel `c` (offset group `g = c // (C // G)`) at

```
y = oy * stride_h - pad_h + i * dilation_h + offset[n, g * 2K + 2k,     oy, ox]
x = ox * stride_w - pad_w + j * dilation_w + offset[n, g * 2K + 2k + 1, oy, ox]
```

and writes `output[n, c * K + k, oy, ox]`. Points outside the image read zeros. `padding=None` pads
`dilation * (k - 1) // 2`, which keeps the size for odd neighbourhoods and stride 1.

**Offset layout and the built-in grid.** The offset channels are ordered (group, neighbour, (dy, dx)). With zero
offsets the neighbours form the regular kh x kw window of a convolution, because the grid position
`(i * dilation_h - pad_h, j * dilation_w - pad_w)` is part of every sampling position. If your offsets are
displacements from the pixel itself (e.g. a motion vector shared by all neighbours), subtract the grid:

```python
offset = offset - neighbourhood_grid((3, 3), dtype=offset.dtype, device=offset.device).reshape(-1, 1, 1)  # one group
```

**Precision.** Positions, interpolation weights and sums are computed in float32 (float64 for float64 tensors).
For float16/bfloat16 inputs, pass the offsets in float32: a 16-bit float cannot represent positions of tens of
pixels with sub-pixel precision.

**Determinism.** The forward pass and the gradient w.r.t. the offsets are deterministic. On CUDA the gradient
w.r.t. the input accumulates with atomic additions, so it is not bitwise reproducible: under
`torch.use_deterministic_algorithms(True)` computing it raises (or warns with `warn_only=True`).

**Derivatives.** First derivatives only (double backward raises). At integer sampling positions the bilinear
interpolation is not differentiable; the gradient is the one-sided derivative given by the floor convention.
Positions at or beyond -1 and H (or W) read zero and get zero gradient: with zero offsets and the default padding,
the outward neighbours of border pixels sit exactly at -1 and receive no offset gradient.

**Autocast.** Under `torch.autocast` the operator runs in float32 (as torchvision's `deform_conv2d`), so mixed
dtypes from autocast regions are accepted.

## Installation

Prebuilt wheels (Linux x86_64, CUDA 13, any PyTorch >= 2.14 built for CUDA 13, any CPython >= 3.10) are attached
to the [GitHub releases](https://github.com/MIA-UIB/deform-neighbourhood-sampling/releases). With uv:

```toml
[tool.uv.sources]
deform-neighbourhood-sampling = { url = "https://github.com/MIA-UIB/deform-neighbourhood-sampling/releases/download/v1.0.0rc1/deform_neighbourhood_sampling-1.0.0rc1-cp310-abi3-manylinux_2_28_x86_64.whl" }
```

or `pip install <wheel URL>`. The wheel ships SASS for compute capabilities 7.5, 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0
(plus PTX for newer GPUs) and uses the CUDA runtime that PyTorch installs.

### Building from source

Requirements: a CUDA toolkit with the same **major** version as the CUDA of your PyTorch (`torch.version.cuda`),
and a host compiler it supports.

```bash
export CUDA_HOME=/usr/local/cuda             # or: module load cuda/13.1 (a cluster)
export TORCH_CUDA_ARCH_LIST="8.9;9.0;10.0"   # only the GPUs you need: much faster to compile
export MAX_JOBS=8
pip install --no-build-isolation .           # against the installed torch (or let pip build in isolation)
```

With uv, from git: `uv add "deform-neighbourhood-sampling @ git+https://github.com/MIA-UIB/deform-neighbourhood-sampling@v1.0.0rc1"`.
An isolated build installs the newest PyPI torch (CUDA 13), whose CUDA major must match `CUDA_HOME`; to build
against the project's own torch instead, add `no-build-isolation-package = ["deform-neighbourhood-sampling"]` to
`[tool.uv]` (then torch must be installed first). The environment variables above can be added to
`[tool.uv] extra-build-variables` so that they are part of the build cache key.

## Development

```bash
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9 python setup.py build_ext --inplace   # DEBUG=1 for -O0 -g
pip install pytest expecttest numpy
PYTHONPATH=. pytest tests        # CUDA tests are skipped without a GPU; one test needs a 24 GB GPU
```

The tests compare the CUDA kernels with the pure-PyTorch reference (float64 to 1e-10, and every supported dtype),
run `opcheck` and `gradcheck`, and cover strides, dilations, groups, batch sizes above 32, non-contiguous and
empty tensors, `torch.compile` and the determinism checks.

Code: `csrc/deform_nbrhd.cpp` (operator schemas), `csrc/cuda/deform_nbrhd_kernel.cu` (CUDA kernels),
`ops.py` (Python API, CPU kernels, fake kernels, autograd), `reference.py` (pure-PyTorch implementation).

## Changes in 1.0

- LibTorch stable ABI, abi3 wheels, PyTorch >= 2.14 (no longer pinned to one PyTorch version).
- Fixed: batches whose size was above 32 and not prime were processed in chunks that mixed the images up (wrong
  outputs and gradients).
- Kernels launched on the current CUDA stream; whole batch in one launch; float32 arithmetic for 16-bit inputs;
  2.6-5.9x faster forward and 1.5-3x faster forward + backward (RTX 4050, typical shapes).
- Backward computes only the requested gradients; argument checks in every path; determinism alert.
- API: `stride`, `padding`, `dilation`, `offset_groups` are keyword arguments with defaults; new
  `neighbourhood_grid` and `deform_neighbourhood_reference`; CPU implementation in pure PyTorch.

## License

MIT (see LICENSE). The CUDA kernels are adapted from torchvision's `deform_conv2d` (BSD-3-Clause, see
THIRD_PARTY_NOTICES.md), itself based on MSRA's Deformable ConvNets (MIT).
