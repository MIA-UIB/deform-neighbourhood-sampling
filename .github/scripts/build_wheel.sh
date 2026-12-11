#!/bin/bash
# Builds the abi3 manylinux wheel and the sdist, then tests the wheel on CPU (no GPU on CI runners: the CUDA tests
# are skipped; they run on real GPUs before a release). Runs inside pytorch/manylinux2_28-builder:cuda13.0 (see
# .github/workflows/wheels.yml), from the repository root.
set -euo pipefail

PYTHON=/opt/python/cp312-cp312/bin/python  # any CPython >= 3.10: the wheel is abi3 (cp310)
TORCH="torch==2.14.*"                      # the TORCH_TARGET_VERSION of setup.py: the oldest supported torch
export CUDA_HOME=/usr/local/cuda           # CUDA 13.0: the wheel then runs with every CUDA 13.x torch and driver
export TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX"
export MAX_JOBS=4

"$PYTHON" -m pip install --quiet --index-url https://download.pytorch.org/whl/cu130 "$TORCH"
"$PYTHON" -m pip install --quiet build setuptools wheel ninja auditwheel pytest expecttest numpy
nvcc --version | tail -n 2

rm -rf dist wheelhouse
# the sdist first, then the wheel built from it (so a file missing from the sdist fails the build)
"$PYTHON" -m build --no-isolation --outdir dist .
# torch and the CUDA runtime come from the user's torch installation: never vendor them into the wheel.
# --only-plat: exactly manylinux_2_28 (auditwheel would otherwise add the compatible manylinux_2_24 to the file name,
# and the download URLs in the README would change).
"$PYTHON" -m auditwheel repair --plat manylinux_2_28_x86_64 --only-plat \
    --exclude 'libc10*.so' --exclude 'libtorch*.so' --exclude 'libcudart.so.*' \
    --wheel-dir wheelhouse dist/*.whl
cp dist/*.tar.gz wheelhouse/
"$PYTHON" -m auditwheel show wheelhouse/*.whl
wheel=$(ls wheelhouse/*.whl)
case "$wheel" in
    *-cp310-abi3-manylinux_2_28_x86_64.whl) ;;
    *) echo "unexpected wheel tag: $wheel" >&2; exit 1 ;;
esac

# only stable C shims may be imported from torch (no C++ symbols of libtorch/libc10)
rm -rf /tmp/wheel && "$PYTHON" -m zipfile -e "$wheel" /tmp/wheel
so=$(find /tmp/wheel -name "_C.abi3.so")
if nm -D --undefined-only "$so" | awk '{print $2}' | grep '^_Z' | c++filt | grep -E '^(c10|at|torch)::'; then
    echo "non-stable torch symbols imported" >&2
    exit 1
fi

# the tests run on the installed wheel: from a folder without the sources (python -m puts the cwd on sys.path)
"$PYTHON" -m pip install --quiet "$wheel"
rm -rf /tmp/wheel-tests && mkdir /tmp/wheel-tests && cp -r tests /tmp/wheel-tests/
(cd /tmp/wheel-tests && "$PYTHON" -m pytest -q -p no:cacheprovider tests)
