"""Python API and registrations of the deform_neighbourhood_sampling operators.

The schemas and the CUDA kernels come from the compiled extension (csrc/), loaded by __init__.py. This module
registers what the LibTorch stable ABI leaves to Python: the CPU kernels (the pure-PyTorch reference), the fake
kernels used by torch.compile, and the autograd formula.
"""

import operator
import warnings

import torch
from torch import Tensor

from . import reference

__all__ = ["deform_neighbourhood", "neighbourhood_grid"]

_ops = torch.ops.deform_neighbourhood_sampling


def _pair(value: int | tuple[int, int], name: str) -> tuple[int, int]:
    """An int or a pair of ints (any sequence, e.g. a Hydra ListConfig; numpy integers too) as a pair of ints."""
    try:
        if not isinstance(value, (str, bytes)) and hasattr(value, "__len__"):
            if len(value) == 2:
                return operator.index(value[0]), operator.index(value[1])
        else:
            return (operator.index(value),) * 2
    except TypeError:
        pass
    raise ValueError(f"{name} must be an int or a pair of ints, got {value!r}")


def _normalize_arguments(neighbourhood_size, stride, padding, dilation) -> tuple[int, ...]:
    nbrhd_h, nbrhd_w = _pair(neighbourhood_size, "neighbourhood_size")
    stride_h, stride_w = _pair(stride, "stride")
    dilation_h, dilation_w = _pair(dilation, "dilation")
    if padding is None:
        pad_h, pad_w = dilation_h * (nbrhd_h - 1) // 2, dilation_w * (nbrhd_w - 1) // 2
    else:
        pad_h, pad_w = _pair(padding, "padding")
    return nbrhd_h, nbrhd_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w


def deform_neighbourhood(
    input: Tensor,
    offset: Tensor,
    neighbourhood_size: int | tuple[int, int],
    *,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] | None = None,
    dilation: int | tuple[int, int] = 1,
    offset_groups: int = 1,
) -> Tensor:
    """Samples a deformable neighbourhood of K = kh * kw points around every output pixel, with bilinear
    interpolation: the im2col of a deformable convolution (Dai et al., "Deformable Convolutional Networks", ICCV
    2017, eq. 2), without the convolution.

    Neighbour k = i * kw + j (0 <= i < kh, 0 <= j < kw) of output pixel (oy, ox) samples channel c of image n at
        y = oy * stride_h - pad_h + i * dilation_h + offset[n, g * 2K + 2k,     oy, ox],
        x = ox * stride_w - pad_w + j * dilation_w + offset[n, g * 2K + 2k + 1, oy, ox],
    where g = c // (C // offset_groups) is the offset group of the channel, and writes it to
        output[n, c * K + k, oy, ox].
    Points outside the image read zeros (each of the four bilinear corners outside the image counts as 0).

    The neighbour grid (i * dilation_h - pad_h, j * dilation_w - pad_w) is part of the sampling position: with zero
    offsets the samples form the regular (dilated) kh x kw window, as in a convolution. To give the offsets an
    absolute meaning instead (e.g. displacements from the pixel, or a motion vector shared by all neighbours),
    subtract neighbourhood_grid(...) from them.

    Args:
        input: (N, C, H, W), float32, float64, float16 or bfloat16.
        offset: (N, offset_groups * 2 * K, Ho, Wo), channels ordered (group, neighbour, (dy, dx)); the dtype of
            input, or float32 for float16/bfloat16 input (recommended: positions of tens of pixels lose sub-pixel
            precision in 16-bit floats).
        neighbourhood_size: (kh, kw), or an int for a square neighbourhood.
        stride, dilation: ints or pairs, as in a convolution.
        padding: int or pair; None (default) pads dilation * (k - 1) // 2, which keeps the spatial size for odd
            neighbourhoods and stride 1.
        offset_groups: G; C must be divisible by G. Each group of C // G consecutive channels has its own offsets.

    Returns:
        (N, C * K, Ho, Wo), the dtype of input, with
        Ho = (H + 2 pad_h - dilation_h (kh - 1) - 1) // stride_h + 1, and Wo likewise.

    Notes:
        - CUDA kernels compute positions, weights and sums in float32 (float64 for float64 tensors); CPU tensors use
          the pure-PyTorch reference (deform_neighbourhood_reference).
        - Differentiable w.r.t. input and offset (first derivatives only). At integer positions, where bilinear
          interpolation is not differentiable, the gradient is the one-sided derivative of the floor convention;
          positions at or beyond -1 and H (or W), where every corner is outside, get zero gradient.
        - On CUDA the gradient w.r.t. input uses atomic additions, so it is not bitwise deterministic: with
          torch.use_deterministic_algorithms(True) its computation raises (or warns, with warn_only=True). Under
          torch.compile this check runs when the backward graph is traced.
        - Supports torch.compile (fake kernels are registered) and torch.library.opcheck. Under torch.autocast the
          operator runs in float32 (as torchvision's deform_conv2d).
    """
    args = _normalize_arguments(neighbourhood_size, stride, padding, dilation)
    return _ops.deform_neighbourhood.default(input, offset, *args, offset_groups)


def neighbourhood_grid(
    neighbourhood_size: int | tuple[int, int],
    *,
    padding: int | tuple[int, int] | None = None,
    dilation: int | tuple[int, int] = 1,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    """The built-in displacement of every neighbour from its output pixel (stride 1), (K, 2) as (dy, dx):
    (i * dilation_h - pad_h, j * dilation_w - pad_w) for k = i * kw + j. Subtract it from offsets that are meant as
    displacements from the pixel, e.g. with one offset group: offset - neighbourhood_grid(...).reshape(-1, 1, 1)."""
    nbrhd_h, nbrhd_w, _, _, pad_h, pad_w, dilation_h, dilation_w = _normalize_arguments(
        neighbourhood_size, 1, padding, dilation
    )
    i = torch.arange(nbrhd_h, dtype=dtype, device=device) * dilation_h - pad_h
    j = torch.arange(nbrhd_w, dtype=dtype, device=device) * dilation_w - pad_w
    return torch.stack(torch.meshgrid(i, j, indexing="ij"), dim=-1).reshape(nbrhd_h * nbrhd_w, 2)


def _output_size(input: Tensor, nbrhd, stride, pad, dilation, dim: int) -> int:
    room = input.size(dim) + 2 * pad - dilation * (nbrhd - 1) - 1
    return 0 if room < 0 else room // stride + 1  # as the CUDA check (C++ division truncates towards zero)


def _check_arguments(
    input, offset, nbrhd_h, nbrhd_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups
) -> tuple[int, int]:
    """The checks of the CUDA kernels (csrc/cuda/deform_nbrhd_kernel.cu, check_arguments), for the fake kernels."""
    torch._check(input.dim() == 4, lambda: f"deform_neighbourhood: input must be 4D, got {input.dim()}D")
    torch._check(offset.dim() == 4, lambda: f"deform_neighbourhood: offset must be 4D, got {offset.dim()}D")
    torch._check(input.device == offset.device, lambda: "deform_neighbourhood: input and offset must share a device")
    torch._check(
        input.dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16),
        lambda: f"deform_neighbourhood: unsupported dtype {input.dtype}",
    )
    torch._check(
        offset.dtype == input.dtype
        or (input.dtype in (torch.float16, torch.bfloat16) and offset.dtype == torch.float32),
        lambda: "deform_neighbourhood: offset must have the dtype of input, or float32 for float16/bfloat16 input",
    )
    torch._check(nbrhd_h > 0 and nbrhd_w > 0, lambda: "deform_neighbourhood: neighbourhood_size must be positive")
    torch._check(stride_h > 0 and stride_w > 0, lambda: "deform_neighbourhood: stride must be positive")
    torch._check(pad_h >= 0 and pad_w >= 0, lambda: "deform_neighbourhood: padding must be non-negative")
    torch._check(dilation_h > 0 and dilation_w > 0, lambda: "deform_neighbourhood: dilation must be positive")
    torch._check(groups > 0, lambda: "deform_neighbourhood: offset_groups must be positive")
    torch._check(
        input.size(2) > 0 and input.size(3) > 0,
        lambda: "deform_neighbourhood: input must have non-empty spatial dimensions",
    )
    torch._check(
        input.size(1) % groups == 0,
        lambda: f"deform_neighbourhood: {input.size(1)} channels are not divisible by offset_groups = {groups}",
    )
    torch._check(offset.size(0) == input.size(0), lambda: "deform_neighbourhood: offset and input batch sizes differ")
    torch._check(
        offset.size(1) == groups * 2 * nbrhd_h * nbrhd_w,
        lambda: f"deform_neighbourhood: offset has {offset.size(1)} channels, expected {groups * 2 * nbrhd_h * nbrhd_w}",
    )
    out_h = _output_size(input, nbrhd_h, stride_h, pad_h, dilation_h, 2)
    out_w = _output_size(input, nbrhd_w, stride_w, pad_w, dilation_w, 3)
    torch._check(out_h > 0 and out_w > 0, lambda: "deform_neighbourhood: the output would be empty")
    torch._check(
        offset.size(2) == out_h and offset.size(3) == out_w,
        lambda: f"deform_neighbourhood: offset is {tuple(offset.shape[2:])} spatially, expected ({out_h}, {out_w})",
    )
    return out_h, out_w


@torch.library.register_fake("deform_neighbourhood_sampling::deform_neighbourhood")
def _(input, offset, nbrhd_h, nbrhd_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups):
    out_h, out_w = _check_arguments(
        input, offset, nbrhd_h, nbrhd_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups
    )
    return input.new_empty((input.size(0), input.size(1) * nbrhd_h * nbrhd_w, out_h, out_w))


@torch.library.register_fake("deform_neighbourhood_sampling::deform_neighbourhood_backward")
def _(
    grad_output,
    input,
    offset,
    nbrhd_h,
    nbrhd_w,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    groups,
    input_requires_grad,
    offset_requires_grad,
):
    _check_arguments(input, offset, nbrhd_h, nbrhd_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups)
    grad_input = input.new_empty(input.shape if input_requires_grad else (0,))
    grad_offset = offset.new_empty(offset.shape if offset_requires_grad else (0,))
    return grad_input, grad_offset


# CPU kernels: the pure-PyTorch reference, after the checks of the CUDA kernels. Autocast is disabled inside: the
# kernels are made of torch ops, which an enclosing autocast region (e.g. a backward called inside it) would cast.
@torch.library.register_kernel("deform_neighbourhood_sampling::deform_neighbourhood", "cpu")
def _(input, offset, *args):
    _check_arguments(input, offset, *args)
    with torch.autocast("cpu", enabled=False):
        return reference._forward(input, offset, *args)


@torch.library.register_kernel("deform_neighbourhood_sampling::deform_neighbourhood_backward", "cpu")
def _(grad_output, input, offset, *args):
    out_h, out_w = _check_arguments(input, offset, *args[:-2])
    num_nbrs = args[0] * args[1]
    torch._check(
        grad_output.shape == (input.size(0), input.size(1) * num_nbrs, out_h, out_w) and grad_output.dtype == input.dtype,
        lambda: "deform_neighbourhood_backward: grad_output must have the shape and dtype of the output",
    )
    with torch.autocast("cpu", enabled=False):
        return reference._backward(grad_output, input, offset, *args)


def _alert_not_deterministic(device: torch.device):
    """torch.use_deterministic_algorithms: the CUDA gradient w.r.t. input adds with atomics in arbitrary order."""
    if device.type == "cuda" and torch.are_deterministic_algorithms_enabled():
        message = (
            "deform_neighbourhood_backward (gradient w.r.t. input) does not have a deterministic CUDA "
            "implementation: it accumulates with atomic additions"
        )
        if torch.is_deterministic_algorithms_warn_only_enabled():
            warnings.warn(message, stacklevel=2)
        else:
            raise RuntimeError(message)


def _setup_context(ctx, inputs, output):
    input, offset, *params = inputs
    ctx.params = params
    ctx.save_for_backward(input, offset)


def _backward(ctx, grad_output):
    input, offset = ctx.saved_tensors
    input_requires_grad, offset_requires_grad = ctx.needs_input_grad[:2]
    grad_input = grad_offset = None
    if input_requires_grad or offset_requires_grad:
        if input_requires_grad:
            _alert_not_deterministic(input.device)
        grad_input, grad_offset = _ops.deform_neighbourhood_backward.default(
            grad_output, input, offset, *ctx.params, input_requires_grad, offset_requires_grad
        )
    return (
        grad_input if input_requires_grad else None,
        grad_offset if offset_requires_grad else None,
        *([None] * len(ctx.params)),
    )


torch.library.register_autograd(
    "deform_neighbourhood_sampling::deform_neighbourhood", _backward, setup_context=_setup_context
)
# Under autocast, inputs and offsets of different dtypes (e.g. a float32 feature map and offsets from a float16
# convolution) are both cast to float32.
for _device_type in ("cuda", "cpu"):
    torch.library.register_autocast("deform_neighbourhood_sampling::deform_neighbourhood", _device_type, torch.float32)


def _no_double_backward(ctx, *grads):
    raise RuntimeError("deform_neighbourhood supports first derivatives only (no double backward)")


torch.library.register_autograd("deform_neighbourhood_sampling::deform_neighbourhood_backward", _no_double_backward)
