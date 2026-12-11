"""Builds the CUDA extension against the LibTorch stable ABI.

TORCH_TARGET_VERSION makes the binary run on every torch >= that version (and turns any include of a non-stable
torch header into a compile error), and py_limited_api gives one abi3 wheel for every CPython >= 3.10. Environment
variables:
- CUDA_HOME: the CUDA toolkit (its major version must match the one of the installed torch);
- TORCH_CUDA_ARCH_LIST: the GPU architectures (default below: every architecture CUDA 13 supports);
- MAX_JOBS: parallel compilation jobs;
- DEBUG=1: -O0 -g builds.
"""

import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

LIBRARY = "deform_neighbourhood_sampling"
TORCH_TARGET_VERSION = "0x020e000000000000"  # 2.14.0, the oldest torch tested (the code itself needs >= 2.13)
PY_LIMITED_API = "cp310"
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX")

debug = os.getenv("DEBUG", "0") == "1"
optimization = ["-O0", "-g"] if debug else ["-O3"]
defines = [f"-DTORCH_TARGET_VERSION={TORCH_TARGET_VERSION}", "-DUSE_CUDA"]
csrc = Path(LIBRARY) / "csrc"
sources = sorted(str(p) for p in [*csrc.glob("*.cpp"), *csrc.glob("cuda/*.cu")])

setup(
    ext_modules=[
        CUDAExtension(
            f"{LIBRARY}._C",
            sources,
            py_limited_api=True,
            extra_compile_args={
                "cxx": [*optimization, *defines, "-fdiagnostics-color=always"],
                "nvcc": [*optimization, *defines, "-lineinfo"],
            },
            extra_link_args=["-g"] if debug else [],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    options={"bdist_wheel": {"py_limited_api": PY_LIMITED_API}},
)
