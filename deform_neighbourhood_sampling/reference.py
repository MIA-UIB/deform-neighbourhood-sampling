"""Pure-PyTorch implementation of deform_neighbourhood, written like the CUDA kernels: the same sampling positions,
the same four bilinear corners with a validity mask (zero padding), and the same treatment of positions outside
(-1, H) x (-1, W), NaN included. It is therefore the same function, also at integer positions, where bilinear
interpolation is not differentiable (both take the derivative given by the floor convention).

It runs on any device and is differentiable through torch.autograd. The package uses it as the CPU kernel of the
operator (with the explicit backward below), and the tests use it as the oracle of the CUDA kernels.
"""

import torch
from torch import Tensor

__all__ = ["deform_neighbourhood_reference"]


def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
    # the CUDA kernels compute in float32 for float32/float16/bfloat16 tensors, in float64 for float64 ones
    return torch.float64 if dtype == torch.float64 else torch.float32


def _positions(
    offset: Tensor,
    nbrhd_h: int,
    nbrhd_w: int,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    dilation_h: int,
    dilation_w: int,
    groups: int,
) -> tuple[Tensor, Tensor]:
    """Sampling positions (y, x), each (N, G, K, Ho, Wo), in the compute dtype."""
    n, _, out_h, out_w = offset.shape
    dtype = _compute_dtype(offset.dtype)
    device = offset.device
    off = offset.to(dtype).reshape(n, groups, nbrhd_h * nbrhd_w, 2, out_h, out_w)
    # position of neighbour k = i * kw + j of output pixel (oy, ox) before the offset: (K, Ho) and (K, Wo)
    i = torch.arange(nbrhd_h, device=device, dtype=dtype)
    j = torch.arange(nbrhd_w, device=device, dtype=dtype)
    oy = torch.arange(out_h, device=device, dtype=dtype)
    ox = torch.arange(out_w, device=device, dtype=dtype)
    base_y = (oy[None, :] * stride_h - pad_h + i[:, None] * dilation_h).repeat_interleave(nbrhd_w, dim=0)
    base_x = (ox[None, :] * stride_w - pad_w + j[:, None] * dilation_w).repeat(nbrhd_h, 1)
    return base_y[:, :, None] + off[:, :, :, 0], base_x[:, None, :] + off[:, :, :, 1]


def _bilinear(y: Tensor, x: Tensor, height: int, width: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """The four corners (y0, x0), (y0, x1), (y1, x0), (y1, x1) of every position, as in the CUDA kernels: flat
    indices into the H x W plane (0 for corners outside the image), weights, the derivatives of the weights w.r.t. y
    and x (all 0 for corners outside), and the validity of the corners. Each (4, *y.shape)."""
    inside = (y > -1) & (y < height) & (x > -1) & (x < width)  # False for NaN
    y = torch.where(inside, y, 0)
    x = torch.where(inside, x, 0)
    y0, x0 = torch.floor(y), torch.floor(x)
    ly, lx = y - y0, x - x0
    hy, hx = 1 - ly, 1 - lx
    y0, x0 = y0.long(), x0.long()
    ys = torch.stack((y0, y0, y0 + 1, y0 + 1))
    xs = torch.stack((x0, x0 + 1, x0, x0 + 1))
    valid = inside & (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width)
    index = torch.where(valid, ys * width + xs, 0)
    weight = torch.where(valid, torch.stack((hy * hx, hy * lx, ly * hx, ly * lx)), 0)
    weight_dy = torch.where(valid, torch.stack((-hx, -lx, hx, lx)), 0)
    weight_dx = torch.where(valid, torch.stack((-hy, hy, -ly, ly)), 0)
    return index, weight, weight_dy, weight_dx, valid


def _gather_corners(input: Tensor, index: Tensor, valid: Tensor, groups: int, dtype: torch.dtype) -> Tensor:
    """input (N, C, H, W) at the corners index (4, N, G, K, Ho, Wo): (4, N, G, C / G, K * Ho * Wo), with 0 (not the
    value of pixel 0, which may be inf or NaN) for corners outside the image."""
    n, c, h, w = input.shape
    planes = input.to(dtype).reshape(n, groups, c // groups, h * w)
    index = index.flatten(-3)[:, :, :, None, :].expand(-1, -1, -1, c // groups, -1)
    values = torch.stack([torch.gather(planes, 3, index[q]) for q in range(4)])
    return torch.where(valid.flatten(-3)[:, :, :, None, :], values, 0)


def _forward(
    input: Tensor,
    offset: Tensor,
    nbrhd_h: int,
    nbrhd_w: int,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    dilation_h: int,
    dilation_w: int,
    groups: int,
) -> Tensor:
    n, c, h, w = input.shape
    _, _, out_h, out_w = offset.shape
    y, x = _positions(offset, nbrhd_h, nbrhd_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups)
    index, weight, _, _, valid = _bilinear(y, x, h, w)
    values = _gather_corners(input, index, valid, groups, y.dtype)
    out = (weight.flatten(-3)[:, :, :, None, :] * values).sum(0)  # (N, G, C / G, K * Ho * Wo)
    # channel (g * C / G + c) * K + k
    return out.reshape(n, c * nbrhd_h * nbrhd_w, out_h, out_w).to(input.dtype)


def _backward(
    grad_output: Tensor,
    input: Tensor,
    offset: Tensor,
    nbrhd_h: int,
    nbrhd_w: int,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    dilation_h: int,
    dilation_w: int,
    groups: int,
    input_requires_grad: bool,
    offset_requires_grad: bool,
) -> tuple[Tensor, Tensor]:
    """The gradients of _forward, explicitly (the same formulas as the CUDA backward kernel); a gradient that is not
    requested is an empty (0,) tensor."""
    n, c, h, w = input.shape
    _, _, out_h, out_w = offset.shape
    num_nbrs = nbrhd_h * nbrhd_w
    y, x = _positions(offset, nbrhd_h, nbrhd_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups)
    index, weight, weight_dy, weight_dx, valid = _bilinear(y, x, h, w)
    grad = grad_output.to(y.dtype).reshape(n, groups, c // groups, num_nbrs * out_h * out_w)
    grad_input = input.new_empty(0)
    grad_offset = offset.new_empty(0)
    if input_requires_grad:
        # every sample adds weight * grad to its four corners
        planes = grad.new_zeros(n, groups, c // groups, h * w)
        flat_index = index.flatten(-3)[:, :, :, None, :].expand(-1, -1, -1, c // groups, -1)
        flat_weight = weight.flatten(-3)[:, :, :, None, :]
        for q in range(4):
            planes.scatter_add_(3, flat_index[q], flat_weight[q] * grad)
        grad_input = planes.reshape(n, c, h, w).to(input.dtype)
    if offset_requires_grad:
        # d output / d(y, x) = sum_q d weight_q / d(y, x) * value_q, summed with grad over the channels of the group
        weighted = (_gather_corners(input, index, valid, groups, y.dtype) * grad).sum(3)  # (4, N, G, K * Ho * Wo)
        grad_y = (weight_dy.flatten(-3) * weighted).sum(0)
        grad_x = (weight_dx.flatten(-3) * weighted).sum(0)
        grad_offset = torch.stack((grad_y, grad_x), dim=3)  # (N, G, K * Ho * Wo, 2)
        grad_offset = grad_offset.reshape(n, groups, num_nbrs, out_h, out_w, 2).movedim(-1, 3)
        grad_offset = grad_offset.reshape(n, groups * num_nbrs * 2, out_h, out_w).to(offset.dtype)
    return grad_input, grad_offset


def deform_neighbourhood_reference(
    input: Tensor,
    offset: Tensor,
    neighbourhood_size: int | tuple[int, int],
    *,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] | None = None,
    dilation: int | tuple[int, int] = 1,
    offset_groups: int = 1,
) -> Tensor:
    """Same arguments, checks and result as deform_neighbourhood_sampling.deform_neighbourhood, in pure PyTorch: any
    device, differentiable with torch.autograd (also twice), deterministic on CPU."""
    from .ops import _check_arguments, _normalize_arguments

    args = (*_normalize_arguments(neighbourhood_size, stride, padding, dilation), offset_groups)
    _check_arguments(input, offset, *args)
    return _forward(input, offset, *args)
