// Schemas of the deform_neighbourhood_sampling operators (LibTorch stable ABI).
//
// The CUDA kernels are registered in cuda/deform_nbrhd_kernel.cu. The CPU implementation, the fake (meta) kernels
// for torch.compile and the autograd formula are registered in Python (ops.py).

#include <torch/csrc/stable/library.h>

STABLE_TORCH_LIBRARY(deform_neighbourhood_sampling, m) {
  m.def(
      "deform_neighbourhood(Tensor input, Tensor offset, int nbrhd_h, int nbrhd_w, int stride_h, int stride_w, "
      "int pad_h, int pad_w, int dilation_h, int dilation_w, int offset_groups) -> Tensor");
  // A gradient that is not requested is returned as an empty (0,) tensor.
  m.def(
      "deform_neighbourhood_backward(Tensor grad_output, Tensor input, Tensor offset, int nbrhd_h, int nbrhd_w, "
      "int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, int offset_groups, "
      "bool input_requires_grad, bool offset_requires_grad) -> (Tensor, Tensor)");
}
