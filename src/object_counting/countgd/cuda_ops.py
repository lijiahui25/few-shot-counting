"""Build the bundled CountGD multi-scale deformable attention kernels."""

from functools import cache
from pathlib import Path
from shutil import which

import torch


@cache
def load_cuda_ops():
    if not torch.cuda.is_available():
        raise RuntimeError("CountGD requires a visible NVIDIA GPU and CUDA-enabled PyTorch for --device cuda.")

    from torch.utils.cpp_extension import CUDA_HOME, load

    if not CUDA_HOME or not (Path(CUDA_HOME) / "bin" / "nvcc").is_file():
        raise RuntimeError(
            f"Install the CUDA toolkit matching PyTorch ({torch.version.cuda}) and set CUDA_HOME "
            "to the toolkit directory containing bin/nvcc."
        )
    if not which("ninja"):
        raise RuntimeError("Install Ninja with uv sync --extra countgd.")
    source = Path(__file__).resolve().parent / "csrc"
    return load(
        name="countgd_ms_deform_attn",
        sources=[str(source / "vision.cpp"), str(source / "ms_deform_attn_cuda.cu")],
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O2"],
        with_cuda=True,
    )


if __name__ == "__main__":
    from .model import ms_deform_attn

    # Exercise the same autograd wrapper used by both the encoder and decoder.
    extension = ms_deform_attn.load_cuda_ops()
    print(f"CountGD CUDA extension: {extension.__file__}", flush=True)
    torch.manual_seed(42)
    shapes = torch.tensor([[8, 8], [4, 4], [2, 2], [1, 1]], device="cuda")
    starts = torch.tensor([0, 64, 80, 84], device="cuda")
    value = torch.randn(2, 85, 8, 32, device="cuda", requires_grad=True)
    locations = torch.rand(2, 12, 8, 4, 4, 2, device="cuda", requires_grad=True)
    weights = torch.rand(2, 12, 8, 4, 4, device="cuda", requires_grad=True)
    actual = ms_deform_attn.MultiScaleDeformableAttnFunction.apply(
        value, shapes, starts, locations, weights, 64
    )
    expected = ms_deform_attn.multi_scale_deformable_attn_pytorch(value, shapes, locations, weights)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    inputs = (value, locations, weights)
    grad = torch.randn_like(expected)
    cuda_grads = torch.autograd.grad(actual, inputs, grad)
    reference_grads = torch.autograd.grad(expected, inputs, grad)
    torch.testing.assert_close(cuda_grads, reference_grads, atol=1e-4, rtol=1e-4)
    print(f"CountGD CUDA forward and backward passed on {torch.cuda.get_device_name()}.")
