"""Deformable neighbourhood sampling: a PyTorch custom operator (CUDA kernels on the LibTorch stable ABI, a
pure-PyTorch CPU implementation). See deform_neighbourhood for the semantics."""

from pathlib import Path

import torch

_library = Path(__file__).with_name("_C.abi3.so")
if not _library.is_file():
    raise ImportError(
        f"{_library} is missing: deform_neighbourhood_sampling was not built (see the README, Building from source)"
    )
torch.ops.load_library(str(_library))  # the operator schemas and their CUDA kernels

from .ops import deform_neighbourhood, neighbourhood_grid  # noqa: E402
from .reference import deform_neighbourhood_reference  # noqa: E402

__all__ = ["deform_neighbourhood", "deform_neighbourhood_reference", "neighbourhood_grid"]
