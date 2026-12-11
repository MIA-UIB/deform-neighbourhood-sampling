"""Tests of deform_neighbourhood: registration (opcheck), CUDA kernels against the pure-PyTorch reference, gradients,
dtypes, layouts, edge cases, torch.compile and determinism. CUDA tests are skipped without a GPU."""

import itertools
import math

import numpy as np
import pytest
import torch
from torch.library import opcheck

from deform_neighbourhood_sampling import deform_neighbourhood, deform_neighbourhood_reference, neighbourhood_grid
from deform_neighbourhood_sampling.ops import _normalize_arguments

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]

# (N, C, H, W, neighbourhood_size, kwargs of deform_neighbourhood)
CONFIGS = [
    (1, 1, 9, 11, (3, 3), {}),
    (2, 6, 13, 17, (3, 5), {"offset_groups": 3}),
    (3, 4, 16, 12, (1, 5), {"offset_groups": 2, "stride": 2}),
    (2, 3, 15, 15, (3, 3), {"dilation": (2, 1), "padding": 0}),
    (1, 8, 10, 10, (5, 5), {"offset_groups": 4, "stride": (2, 3), "padding": (1, 3), "dilation": 2}),
]


def op_arguments(size, kwargs) -> tuple[int, ...]:
    """The integer arguments of the raw operator."""
    args = _normalize_arguments(size, kwargs.get("stride", 1), kwargs.get("padding"), kwargs.get("dilation", 1))
    return (*args, kwargs.get("offset_groups", 1))


def make_inputs(n, c, h, w, size, kwargs, *, device, dtype=torch.float32, offset_dtype=None, scale=3.0, seed=0):
    """Random input and offsets (about N(0, scale^2) pixels: some samples fall outside the image). The fractional
    parts are kept in [0.2, 0.8] so that finite differences (gradcheck) never cross a kink of the bilinear
    interpolation; integer and boundary positions have their own tests."""
    kh, kw, sh, sw, ph, pw, dh, dw, groups = op_arguments(size, kwargs)
    out_h = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    out_w = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, c, h, w, generator=g)
    shape = (n, groups * 2 * kh * kw, out_h, out_w)
    offset = torch.floor(scale * torch.randn(shape, generator=g)) + 0.2 + 0.6 * torch.rand(shape, generator=g)
    return x.to(device, dtype), offset.to(device, offset_dtype or dtype)


def forward_backward(fn, x, offset, size, kwargs, seed=1):
    """Output and gradients w.r.t. input and offset for a random output gradient."""
    x = x.detach().requires_grad_()
    offset = offset.detach().requires_grad_()
    out = fn(x, offset, size, **kwargs)
    grad = torch.randn(out.shape, generator=torch.Generator().manual_seed(seed)).to(out)
    out.backward(grad)
    return out.detach(), x.grad, offset.grad


def assert_matches_reference(x, offset, size, kwargs, **tolerances):
    got = forward_backward(deform_neighbourhood, x, offset, size, kwargs)
    want = forward_backward(deform_neighbourhood_reference, x, offset, size, kwargs)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, **tolerances)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("config", CONFIGS)
def test_opcheck(device, config):
    n, c, h, w, size, kwargs = config
    x, offset = make_inputs(n, c, h, w, size, kwargs, device=device)
    for requires_grad in [(True, True), (True, False), (False, True)]:
        opcheck(
            torch.ops.deform_neighbourhood_sampling.deform_neighbourhood.default,
            (x.clone().requires_grad_(requires_grad[0]), offset.clone().requires_grad_(requires_grad[1]),
             *op_arguments(size, kwargs)),
        )


@cuda
@pytest.mark.parametrize("config", CONFIGS)
def test_cuda_matches_reference_float64(config):
    n, c, h, w, size, kwargs = config
    x, offset = make_inputs(n, c, h, w, size, kwargs, device="cuda", dtype=torch.float64)
    assert_matches_reference(x, offset, size, kwargs, rtol=1e-10, atol=1e-10)


@cuda
@pytest.mark.parametrize(
    "dtype, offset_dtype, tol",
    [
        (torch.float32, None, 2e-4),
        (torch.float16, None, 5e-3),
        (torch.float16, torch.float32, 5e-3),
        (torch.bfloat16, None, 4e-2),
        (torch.bfloat16, torch.float32, 4e-2),
    ],
)
@pytest.mark.parametrize("config", CONFIGS[:3])
def test_cuda_dtypes(config, dtype, offset_dtype, tol):
    """Reduced precision against the float64 reference on the same (rounded) values: the kernels compute in float32,
    so the only error is the rounding of the results to the storage dtype."""
    n, c, h, w, size, kwargs = config
    x, offset = make_inputs(n, c, h, w, size, kwargs, device="cuda", dtype=dtype, offset_dtype=offset_dtype)
    got = forward_backward(deform_neighbourhood, x, offset, size, kwargs)
    want = forward_backward(deform_neighbourhood_reference, x.double(), offset.double(), size, kwargs)
    assert [t.dtype for t in got] == [dtype, dtype, offset_dtype or dtype]
    for a, b in zip(got, want):
        torch.testing.assert_close(a.double(), b, rtol=tol, atol=tol * b.abs().max().item())


@cuda
@pytest.mark.parametrize("batch", [1, 17, 34, 64, 96])
def test_cuda_batch_sizes(batch):
    """v0.1 processed composite batches above 32 in chunks and mixed their images up."""
    kwargs = {"offset_groups": 2}
    x, offset = make_inputs(batch, 4, 12, 12, (3, 3), kwargs, device="cuda", dtype=torch.float64, seed=batch)
    assert_matches_reference(x, offset, (3, 3), kwargs, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_gradcheck(device):
    x, offset = make_inputs(2, 4, 7, 9, (3, 3), {"offset_groups": 2}, device=device, dtype=torch.float64, scale=2.0)
    assert torch.autograd.gradcheck(
        lambda a, b: deform_neighbourhood(a, b, 3, offset_groups=2),
        (x.requires_grad_(), offset.requires_grad_()),
        nondet_tol=1e-10,  # atomic additions in the CUDA gradient w.r.t. input
    )


@pytest.mark.parametrize("device", DEVICES)
def test_non_contiguous_inputs(device):
    kwargs = {"offset_groups": 3}
    x, offset = make_inputs(2, 6, 14, 14, (3, 3), kwargs, device=device, dtype=torch.float64)
    x_strided = x.to(memory_format=torch.channels_last)
    offset_strided = torch.stack([offset, offset], dim=-1)[..., 0]
    assert not x_strided.is_contiguous() and not offset_strided.is_contiguous()
    got = forward_backward(deform_neighbourhood, x_strided, offset_strided, (3, 3), kwargs)
    want = forward_backward(deform_neighbourhood, x, offset, (3, 3), kwargs)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("requires_grad", [(True, False), (False, True)])
def test_partial_gradients(device, requires_grad):
    x, offset = make_inputs(2, 4, 8, 8, (3, 3), {}, device=device, dtype=torch.float64)
    _, grad_x, grad_offset = forward_backward(deform_neighbourhood, x, offset, (3, 3), {})
    x.requires_grad_(requires_grad[0])
    offset.requires_grad_(requires_grad[1])
    out = deform_neighbourhood(x, offset, 3)
    out.backward(torch.randn(out.shape, generator=torch.Generator().manual_seed(1)).to(out))
    if requires_grad[0]:
        torch.testing.assert_close(x.grad, grad_x)
        assert offset.grad is None
    else:
        torch.testing.assert_close(offset.grad, grad_offset)
        assert x.grad is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, 4, 8, 8), (2, 0, 8, 8)])
def test_empty(device, shape):
    n, c, h, w = shape
    x = torch.randn(shape, device=device, requires_grad=True)
    offset = torch.randn(n, 18, h, w, device=device, requires_grad=True)
    out = deform_neighbourhood(x, offset, 3)
    assert out.shape == (n, c * 9, h, w)
    out.sum().backward()
    assert x.grad.shape == x.shape and offset.grad.shape == offset.shape
    assert not offset.grad.any()


@pytest.mark.parametrize("device", DEVICES)
def test_neighbourhood_grid_centres_the_samples(device):
    """Offsets equal to minus the neighbour grid move every neighbour onto its pixel: K copies of the input."""
    x = torch.randn(2, 3, 10, 12, device=device, dtype=torch.float64)
    for size, dilation in [((3, 3), 1), ((3, 5), (2, 1))]:
        grid = neighbourhood_grid(size, dilation=dilation, dtype=x.dtype, device=device)  # (K, 2)
        offset = (-grid).reshape(1, -1, 1, 1).expand(2, -1, 10, 12)
        out = deform_neighbourhood(x, offset, size, dilation=dilation)
        torch.testing.assert_close(out, x.repeat_interleave(size[0] * size[1], dim=1))


@pytest.mark.parametrize("device", DEVICES)
def test_semantics_on_known_values(device):
    """Integer offsets shift exactly, positions outside the image read zero, half-pixel offsets average."""
    x = torch.arange(1.0, 13.0, dtype=torch.float64, device=device).reshape(1, 1, 3, 4)
    zero = torch.zeros(1, 2, 3, 4, dtype=torch.float64, device=device)
    # 1 x 1 neighbourhood: offset (dy, dx) = (1, 0) reads the next row; the last row reads zeros
    down = zero.clone()
    down[:, 0] = 1
    want = torch.cat([x[:, :, 1:], torch.zeros_like(x[:, :, :1])], dim=2)
    torch.testing.assert_close(deform_neighbourhood(x, down, 1), want)
    right_half = zero.clone()
    right_half[:, 1] = 0.5
    want = torch.cat([(x[..., :-1] + x[..., 1:]) / 2, x[..., -1:] / 2], dim=3)
    torch.testing.assert_close(deform_neighbourhood(x, right_half, 1), want)
    # 3 x 3, default padding 1, zero offsets: neighbour k of pixel (y, x) is (y + i - 1, x + j - 1)
    out = deform_neighbourhood(x, torch.zeros(1, 18, 3, 4, dtype=torch.float64, device=device), 3)
    assert out[0, 0, 0, 0] == 0  # (-1, -1): outside
    assert out[0, 4, 1, 1] == x[0, 0, 1, 1] and out[0, 8, 0, 0] == x[0, 0, 1, 1]


@cuda
def test_torch_compile_fullgraph():
    kwargs = {"offset_groups": 2}
    x, offset = make_inputs(2, 4, 12, 12, (3, 3), kwargs, device="cuda")

    def fn(a, b, size, **kw):
        return deform_neighbourhood(a, b, size, **kw) * 2

    compiled = torch.compile(fn, fullgraph=True)
    for a, b in zip(forward_backward(compiled, x, offset, (3, 3), kwargs), forward_backward(fn, x, offset, (3, 3), kwargs)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


@cuda
def test_deterministic_algorithms():
    x, offset = make_inputs(1, 2, 8, 8, (3, 3), {}, device="cuda")
    try:
        torch.use_deterministic_algorithms(True)
        offset.requires_grad_()
        deform_neighbourhood(x, offset, 3).sum().backward()  # gradient w.r.t. the offsets only: deterministic
        x.requires_grad_()
        with pytest.raises(RuntimeError, match="deterministic"):
            deform_neighbourhood(x, offset, 3).sum().backward()
        torch.use_deterministic_algorithms(True, warn_only=True)
        with pytest.warns(UserWarning, match="deterministic"):
            deform_neighbourhood(x, offset, 3).sum().backward()
    finally:
        torch.use_deterministic_algorithms(False)


@pytest.mark.parametrize("device", DEVICES)
def test_no_double_backward(device):
    x, offset = make_inputs(1, 2, 6, 6, (3, 3), {}, device=device, dtype=torch.float64)
    x.requires_grad_()
    offset.requires_grad_()
    (grad,) = torch.autograd.grad(deform_neighbourhood(x, offset, 3).square().sum(), offset, create_graph=True)
    with pytest.raises(RuntimeError, match="double backward"):
        grad.sum().backward()


@pytest.mark.parametrize("device", DEVICES)
def test_argument_errors(device):
    x = torch.randn(1, 4, 8, 8, device=device)
    offset = torch.randn(1, 18, 8, 8, device=device)
    with pytest.raises(RuntimeError, match="channels"):
        deform_neighbourhood(x, offset, 3, offset_groups=2)
    with pytest.raises(RuntimeError, match="divisible"):
        deform_neighbourhood(x, torch.randn(1, 54, 8, 8, device=device), 3, offset_groups=3)
    with pytest.raises(RuntimeError, match="dtype"):
        deform_neighbourhood(x, offset.double(), 3)
    with pytest.raises(RuntimeError, match="spatially"):
        deform_neighbourhood(x, offset[..., :7], 3)


def special_offsets(device, dtype):
    """Offsets (2 groups) of a 3 x 3 neighbourhood on a 6 x 7 image (default padding 1) that put samples at integer
    positions (where bilinear interpolation has kinks), exactly on the borders -1 and W, beyond them, and at
    NaN/inf."""
    g = torch.Generator().manual_seed(3)
    offset = torch.randint(-3, 4, (2, 36, 6, 7), generator=g).to(dtype)
    offset[0, 0] = 0  # neighbour (0, 0) of row/column 0: exactly at (-1, -1)
    offset[0, 1, :, -1] = 1  # column W - 1 + 1 = W: exactly at the right border
    offset[1, 2:4] += 0.5
    offset[1, 4, 0, 0] = float("nan")
    offset[1, 5, 1, 1] = float("inf")
    offset[1, 6, 2, 2] = -float("inf")
    offset[1, 7, 3, 3] = 1e9
    return offset.to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_integer_boundary_and_non_finite_positions(device, dtype):
    """The kernels (CUDA, and the CPU backward) are the same function as the reference also where it is not
    differentiable; non-finite and far-away positions read zero and get zero gradients."""
    x = torch.randn(2, 4, 6, 7, generator=torch.Generator().manual_seed(4)).to(device, dtype)
    offset = special_offsets(device, dtype)
    got = forward_backward(deform_neighbourhood, x, offset, (3, 3), {"offset_groups": 2})
    want = forward_backward(deform_neighbourhood_reference, x, offset, (3, 3), {"offset_groups": 2})
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    for a, b in zip(got, want):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)
    nan_rows = offset[1, 4:8].isnan() | offset[1, 4:8].isinf() | (offset[1, 4:8].abs() > 1e6)
    assert not got[2][1, 4:8][nan_rows].any()


@pytest.mark.parametrize("offsets", ["random", "special"])
def test_cpu_backward_matches_autograd(offsets):
    """The explicit CPU backward (reference._backward) equals autograd through the reference forward."""
    if offsets == "random":
        x, offset = make_inputs(2, 4, 9, 11, (3, 5), {"offset_groups": 2}, device="cpu", dtype=torch.float64)
        size = (3, 5)
    else:
        x = torch.randn(2, 4, 6, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
        offset = special_offsets("cpu", torch.float64)
        size = (3, 3)
    got = forward_backward(deform_neighbourhood, x, offset, size, {"offset_groups": 2})
    want = forward_backward(deform_neighbourhood_reference, x, offset, size, {"offset_groups": 2})
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_size_errors(device):
    with pytest.raises(RuntimeError, match="non-empty spatial"):
        deform_neighbourhood(torch.randn(1, 2, 0, 4, device=device), torch.zeros(1, 2, 2, 6, device=device), 1, padding=1)
    # a 3 x 3 window does not fit a 2 x 2 input without padding (C++ division must not truncate -1 / 2 to 0)
    with pytest.raises(RuntimeError, match="empty"):
        deform_neighbourhood(torch.randn(1, 1, 2, 2, device=device), torch.zeros(1, 18, 1, 1, device=device), 3,
                             stride=2, padding=0)


@pytest.mark.parametrize("device", DEVICES)
def test_autocast(device):
    """Under autocast, a float32 input with 16-bit offsets runs in float32."""
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    x, offset = make_inputs(1, 4, 8, 8, (3, 3), {}, device=device)
    with torch.autocast(device, dtype=dtype):
        out = deform_neighbourhood(x, offset.to(dtype), 3)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, deform_neighbourhood(x, offset.to(dtype).float(), 3))


@cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 24 * 2**30,
    reason="requires a GPU with 24 GB",
)
def test_64bit_indexing():
    """An output above 2^31 elements switches the kernels to 64-bit indices. With one offset group the channels are
    independent, so the result must equal the one computed in chunks of channels (32-bit path)."""
    x = torch.randn(1, 64, 2048, 2048, device="cuda", dtype=torch.float16)  # output: 64 * 9 * 2048^2 > 2^31
    offset = torch.floor(3 * torch.randn(1, 18, 2048, 2048, device="cuda")) + 0.5
    x.requires_grad_()
    offset.requires_grad_()
    out = deform_neighbourhood(x, offset, 3)
    grad = torch.randn_like(out)
    grad_x, grad_offset = torch.autograd.grad(out, (x, offset), grad)
    want_grad_offset = torch.zeros_like(offset)
    for c in range(0, 64, 8):  # 8 channels: 8 * 9 * 2048^2 < 2^31
        out_c = deform_neighbourhood(x[:, c : c + 8], offset, 3)
        assert torch.equal(out[:, 9 * c : 9 * (c + 8)], out_c)
        grad_x_c, grad_offset_c = torch.autograd.grad(out_c, (x, offset), grad[:, 9 * c : 9 * (c + 8)])
        torch.testing.assert_close(grad_x[:, c : c + 8], grad_x_c[:, c : c + 8], rtol=1e-2, atol=1e-2)
        want_grad_offset += grad_offset_c
    torch.testing.assert_close(grad_offset, want_grad_offset, rtol=1e-4, atol=1e-2)


def loop_oracle(x, offset, args, grad_output):
    """Independent float64 Python-loop implementation of the operator (forward and analytic gradients), written from
    the docstring of deform_neighbourhood rather than from the kernels: (output, grad_input, grad_offset) on CPU."""
    kh, kw, sh, sw, ph, pw, dh, dw, groups = args
    x, offset, grad_output = (t.detach().double().cpu() for t in (x, offset, grad_output))
    n_, c_, h, w = x.shape
    out_h, out_w = offset.shape[2:]
    num_nbrs, group_channels = kh * kw, c_ // groups
    out = torch.zeros(n_, c_ * num_nbrs, out_h, out_w, dtype=torch.float64)
    grad_x, grad_offset = torch.zeros_like(x), torch.zeros_like(offset)
    xs, offs, gos = x.tolist(), offset.tolist(), grad_output.tolist()
    for n, g, k, oy, ox in itertools.product(range(n_), range(groups), range(num_nbrs), range(out_h), range(out_w)):
        i, j = divmod(k, kw)
        ch = g * 2 * num_nbrs + 2 * k
        y = oy * sh - ph + i * dh + offs[n][ch][oy][ox]
        xx = ox * sw - pw + j * dw + offs[n][ch + 1][oy][ox]
        if not (-1 < y < h and -1 < xx < w):
            continue
        y0, x0 = math.floor(y), math.floor(xx)
        ly, lx = y - y0, xx - x0
        # (row, column, weight, d weight / dy, d weight / dx) of the corners inside the image
        corners = [
            (y0 + a, x0 + b, (ly if a else 1 - ly) * (lx if b else 1 - lx),
             (1 if a else -1) * (lx if b else 1 - lx), (ly if a else 1 - ly) * (1 if b else -1))
            for a in (0, 1) for b in (0, 1) if 0 <= y0 + a < h and 0 <= x0 + b < w
        ]
        for c in range(g * group_channels, (g + 1) * group_channels):
            go = gos[n][c * num_nbrs + k][oy][ox]
            out[n, c * num_nbrs + k, oy, ox] = sum(wt * xs[n][c][r][q] for r, q, wt, _, _ in corners)
            for r, q, wt, wy, wx in corners:
                grad_x[n, c, r, q] += wt * go
                grad_offset[n, ch, oy, ox] += wy * xs[n][c][r][q] * go
                grad_offset[n, ch + 1, oy, ox] += wx * xs[n][c][r][q] * go
    return out, grad_x, grad_offset


# (N, C, H, W, neighbourhood_size, kwargs): kh != kw, even sizes, 1 x 1, H = 1, strides 1-3, dilations 1-2,
# paddings 0-2, groups 1..C
ORACLE_CONFIGS = [
    (1, 2, 5, 6, (2, 3), {"padding": 0}),
    (2, 4, 6, 5, (3, 2), {"offset_groups": 2, "stride": 2, "padding": 1, "dilation": (2, 1)}),
    (1, 3, 4, 4, (1, 1), {"offset_groups": 3, "padding": 0}),
    (1, 4, 7, 6, (3, 3), {"offset_groups": 4, "stride": (3, 2), "padding": 2, "dilation": 2}),
    (1, 2, 1, 6, (1, 3), {"offset_groups": 2, "stride": (1, 3), "padding": (0, 1)}),
]


def mixed_offsets(n, c, h, w, size, kwargs, seed):
    """Offsets whose sampling positions are random, integer, half-integer or on the boundaries -1, H - 1 and H (W
    for x), each with probability 1/4; built from the target positions minus the neighbour grid, so exact."""
    kh, kw, sh, sw, ph, pw, dh, dw, groups = op_arguments(size, kwargs)
    out_h = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    out_w = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    gen = torch.Generator().manual_seed(seed)
    shape = (n, groups, kh * kw, out_h, out_w)

    def targets(size_):
        kind = torch.randint(4, shape, generator=gen)
        random = -1.5 + (size_ + 2) * torch.rand(shape, generator=gen, dtype=torch.float64)
        integer = torch.randint(-2, size_ + 2, shape, generator=gen).double()
        boundary = torch.tensor([-1.0, size_ - 1, size_], dtype=torch.float64)[torch.randint(3, shape, generator=gen)]
        return torch.stack((random, integer, integer + 0.5, boundary)).gather(0, kind[None])[0]

    i, j = torch.arange(kh).repeat_interleave(kw), torch.arange(kw).repeat(kh)
    base_y = torch.arange(out_h)[None, :] * sh - ph + i[:, None] * dh  # (K, Ho)
    base_x = torch.arange(out_w)[None, :] * sw - pw + j[:, None] * dw  # (K, Wo)
    dy = targets(h) - base_y[:, :, None]
    dx = targets(w) - base_x[:, None, :]
    return torch.stack((dy, dx), dim=3).reshape(n, groups * kh * kw * 2, out_h, out_w)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("config", ORACLE_CONFIGS)
def test_matches_loop_oracle(device, config):
    """Kernels (CUDA, and the CPU reference) against an independent loop implementation, with positions at
    integers, half-integers and the borders: guards against a bug shared by the kernels and reference.py."""
    n, c, h, w, size, kwargs = config
    x = torch.randn(n, c, h, w, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    offset = mixed_offsets(n, c, h, w, size, kwargs, seed=6)
    got = forward_backward(deform_neighbourhood, x.to(device), offset.to(device), size, kwargs)
    grad = torch.randn(got[0].shape, generator=torch.Generator().manual_seed(1)).double()  # as forward_backward
    want = loop_oracle(x, offset, op_arguments(size, kwargs), grad)
    for a, b in zip(got, want):
        torch.testing.assert_close(a.cpu(), b, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_group_shifts(device):
    """Each offset group shifts its channels by its own integer displacement: the output is the shifted
    (zero-padded) input, built by slicing. Catches a group-to-channel, (dy, dx) or neighbour-order mistake that the
    kernels and the reference might share."""
    n, c, h, w, groups, (kh, kw) = 2, 6, 6, 7, 3, (3, 5)
    shifts = [(1, -2), (-1, 0), (2, 3)]
    x = torch.randn(n, c, h, w, dtype=torch.float64, generator=torch.Generator().manual_seed(7)).to(device)
    offset = torch.tensor(shifts, dtype=torch.float64, device=device)  # (G, 2)
    offset = offset[:, None, :, None, None].expand(groups, kh * kw, 2, h, w).reshape(1, -1, h, w).expand(n, -1, -1, -1)
    out = deform_neighbourhood(x, offset, (kh, kw), offset_groups=groups)  # default padding (1, 2)
    margin = 6
    padded = torch.nn.functional.pad(x, (margin,) * 4)
    want = torch.empty(n, c, kh * kw, h, w, dtype=x.dtype, device=device)
    for ch in range(c):
        dy, dx = shifts[ch // (c // groups)]
        for k in range(kh * kw):
            i, j = divmod(k, kw)
            top, left = margin + i - 1 + dy, margin + j - 2 + dx
            want[:, ch, k] = padded[:, ch, top : top + h, left : left + w]
    assert torch.equal(out, want.reshape(n, c * kh * kw, h, w))


@pytest.mark.parametrize("device", DEVICES)
def test_64bit_positions_small_tensors(device):
    """Huge padding and stride make the sampling coordinates overflow int32 with tiny tensors, which switches the
    CUDA kernels to 64-bit indices on any GPU (test_64bit_indexing needs 24 GB)."""
    pad, stride = 2**30, 2**31
    x = torch.randn(1, 2, 4, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(8))
    kwargs = {"stride": (stride, 1), "padding": (pad, 1)}
    offset = torch.zeros(1, 6, 2, 5, dtype=torch.float64)  # Ho = (4 + 2^31 - 1) // 2^31 + 1 = 2
    offset[:, 0::2, 0] = pad + 1.25  # row 0: base -2^30, y = 1.25
    offset[:, 0::2, 1] = pad - stride + 2.5  # row 1: base 2^30, y = 2.5
    offset[:, 1::2] = 0.3
    got = forward_backward(deform_neighbourhood, x.to(device), offset.to(device), (1, 3), kwargs)
    grad = torch.randn(got[0].shape, generator=torch.Generator().manual_seed(1)).double()  # as forward_backward
    want = loop_oracle(x, offset, op_arguments((1, 3), kwargs), grad)
    assert want[0].abs().max() > 0
    for a, b in zip(got, want):
        torch.testing.assert_close(a.cpu(), b, rtol=1e-12, atol=1e-12)


GRADCHECK_CONFIGS = [
    (1, 2, 6, 7, (1, 3), {"stride": 2, "padding": 0}),
    (1, 2, 7, 5, (3, 1), {"dilation": 2, "padding": 1}),
    (1, 2, 6, 6, (2, 3), {"padding": (1, 0)}),
    (1, 3, 1, 8, (1, 3), {"offset_groups": 3}),
    (1, 2, 6, 6, (3, 3), {"offset_groups": 2, "stride": (2, 1), "dilation": (1, 2), "padding": 3}),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("config", GRADCHECK_CONFIGS)
def test_gradcheck_geometries(device, config):
    """Analytic gradients against finite differences for strides, dilations, kh != kw, even sizes, odd and zero
    padding, one channel per group and H = 1."""
    n, c, h, w, size, kwargs = config
    x, offset = make_inputs(n, c, h, w, size, kwargs, device=device, dtype=torch.float64, scale=2.0)
    assert torch.autograd.gradcheck(
        lambda a, b: deform_neighbourhood(a, b, size, **kwargs),
        (x.requires_grad_(), offset.requires_grad_()),
        nondet_tol=1e-10,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype, offset_dtype", [(torch.float16, torch.float32), (torch.bfloat16, torch.bfloat16)])
@pytest.mark.parametrize("config", CONFIGS[:2])
def test_opcheck_16bit(device, dtype, offset_dtype, config):
    """Registrations (fake kernels, autograd) also for 16-bit inputs, with float32 or 16-bit offsets."""
    n, c, h, w, size, kwargs = config
    x, offset = make_inputs(n, c, h, w, size, kwargs, device=device, dtype=dtype, offset_dtype=offset_dtype)
    for requires_grad in [(True, True), (True, False), (False, True)]:
        opcheck(
            torch.ops.deform_neighbourhood_sampling.deform_neighbourhood.default,
            (x.clone().requires_grad_(requires_grad[0]), offset.clone().requires_grad_(requires_grad[1]),
             *op_arguments(size, kwargs)),
        )


@pytest.mark.parametrize(
    "device, dtype", [pytest.param("cuda", torch.float16, marks=cuda), pytest.param("cuda", torch.bfloat16, marks=cuda),
                      ("cpu", torch.bfloat16)]
)
def test_autocast_backward(device, dtype):
    """Under autocast, backward through a float32 input and 16-bit offsets works, returns gradients in the dtypes of
    the inputs, and matches the float32 computation."""
    kwargs = {"offset_groups": 2}
    x, offset = make_inputs(1, 4, 8, 8, (3, 3), kwargs, device=device)
    offset = offset.to(dtype)
    grad = torch.randn(1, 36, 8, 8, generator=torch.Generator().manual_seed(1)).to(device)
    x_ac, offset_ac = x.clone().requires_grad_(), offset.clone().requires_grad_()
    with torch.autocast(device, dtype=dtype):
        out = deform_neighbourhood(x_ac, offset_ac, 3, **kwargs)
    out.backward(grad)
    assert (x_ac.grad.dtype, offset_ac.grad.dtype) == (torch.float32, dtype)
    want = forward_backward(deform_neighbourhood, x, offset.float(), (3, 3), kwargs)
    torch.testing.assert_close(out.detach(), want[0])
    torch.testing.assert_close(x_ac.grad, want[1])
    torch.testing.assert_close(offset_ac.grad, want[2].to(dtype))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_non_finite_input_pixel_zero(device, value):
    """Corners outside the image are skipped, not multiplied by 0: an inf/NaN at pixel (0, 0) (where outside corners
    are clamped to) must not leak into samples that are fully or partly outside the image."""
    x = torch.ones(1, 1, 3, 4, dtype=torch.float64)
    x[0, 0, 0, 0] = value
    offset = torch.zeros(1, 2, 3, 4, dtype=torch.float64)
    offset[0, 0, 2, 3] = -3.5  # y = -1.5: fully outside
    offset[0, 0, 1, 3] = -1.5  # y = -0.5, x = 3: corners (0, 3) inside with weight 1/2, (-1, 3), (*, 4) outside
    results = {}
    for dev in {"cpu", device}:
        out, grad_x, grad_offset = forward_backward(deform_neighbourhood, x.to(dev), offset.to(dev), 1, {"padding": 0})
        results[dev] = out.cpu(), grad_x.cpu(), grad_offset.cpu()
    out, grad_x, grad_offset = results[device]
    want = torch.ones(1, 1, 3, 4, dtype=torch.float64)
    want[0, 0, 0, 0] = value
    want[0, 0, 2, 3] = 0
    want[0, 0, 1, 3] = 0.5
    torch.testing.assert_close(out, want, equal_nan=True, rtol=0, atol=0)
    assert torch.isfinite(grad_x).all()
    assert grad_offset[0, :, 2, 3].tolist() == [0, 0]
    grad = torch.randn(1, 1, 3, 4, generator=torch.Generator().manual_seed(1)).double()  # that of forward_backward
    assert grad_offset[0, 0, 1, 3] == grad[0, 0, 1, 3]  # d/dy of (y + 1) * x[0, 3] at y = -1/2 is x[0, 3] = 1
    for a, b in zip(results[device], results["cpu"]):
        torch.testing.assert_close(a, b, equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_backward_checks_grad_output(device):
    """The raw backward operator rejects a grad_output with the right number of elements but the wrong shape, or the
    wrong dtype (the CPU kernel used to reshape it silently)."""
    x = torch.randn(1, 2, 4, 5, dtype=torch.float64, device=device)
    offset = torch.randn(1, 18, 4, 5, dtype=torch.float64, device=device)
    backward = torch.ops.deform_neighbourhood_sampling.deform_neighbourhood_backward.default
    args = (*op_arguments(3, {}), True, True)
    backward(torch.randn(1, 18, 4, 5, dtype=torch.float64, device=device), x, offset, *args)
    with pytest.raises(RuntimeError, match="grad_output"):
        backward(torch.randn(1, 18, 5, 4, dtype=torch.float64, device=device), x, offset, *args)
    with pytest.raises(RuntimeError, match="grad_output"):
        backward(torch.randn(1, 18, 4, 5, dtype=torch.float32, device=device), x, offset, *args)


def test_pair_arguments():
    """Sizes accept ints, numpy integers and any length-2 sequence; strings, floats and other lengths raise."""
    x, offset = make_inputs(1, 2, 8, 8, (3, 3), {"stride": 2}, device="cpu", dtype=torch.float64)
    want = deform_neighbourhood(x, offset, 3, stride=2)
    torch.testing.assert_close(deform_neighbourhood(x, offset, np.int64(3), stride=[2, np.int32(2)]), want)
    torch.testing.assert_close(deform_neighbourhood(x, offset, [3, 3], stride=(2, 2), padding=[1, 1]), want)
    with pytest.raises(ValueError, match="neighbourhood_size"):
        deform_neighbourhood(x, offset, "33", stride=2)
    with pytest.raises(ValueError, match="stride"):
        deform_neighbourhood(x, offset, 3, stride=2.5)
    with pytest.raises(ValueError, match="dilation"):
        deform_neighbourhood(x, offset, 3, stride=2, dilation=[1, 1, 1])


@cuda
def test_torch_compile_dynamic_shapes():
    """torch.compile(fullgraph=True, dynamic=True) over several shapes, forward and backward, also with only the
    offsets requiring grad, equals eager."""
    kwargs = {"offset_groups": 2}

    def fn(a, b):
        return deform_neighbourhood(a, b, 3, **kwargs) * 2

    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    for i, (n, h, w) in enumerate([(2, 12, 12), (1, 9, 13), (3, 7, 10)]):
        x, offset = make_inputs(n, 4, h, w, (3, 3), kwargs, device="cuda", seed=i)
        got = forward_backward(lambda a, b, size: compiled(a, b), x, offset, 3, {})
        want = forward_backward(lambda a, b, size: fn(a, b), x, offset, 3, {})
        for a, b in zip(got, want):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
        offset_c, offset_e = offset.clone().requires_grad_(), offset.clone().requires_grad_()
        compiled(x, offset_c).square().sum().backward()
        fn(x, offset_e).square().sum().backward()
        torch.testing.assert_close(offset_c.grad, offset_e.grad, rtol=1e-5, atol=1e-4)
