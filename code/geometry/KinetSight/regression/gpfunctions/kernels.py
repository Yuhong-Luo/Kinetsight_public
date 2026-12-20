"""
@Date    : 2026-05-03
@Version : 0.4

"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
from gpytorch.kernels import (
    AdditiveKernel,
    Kernel,
    LinearKernel,
    PolynomialKernel,
    ProductKernel,
    RBFKernel,
    ScaleKernel,
)


# --------------------------------------------------------------------------- #
# Custom kernels that gpytorch does not ship natively                         #
# --------------------------------------------------------------------------- #


class LaplaceKernel(Kernel):


    has_lengthscale = True

    def forward(self, x1, x2, diag: bool = False, **params):
        ls = self.lengthscale  # (*, 1, d) or (*, 1, 1)
        x1_ = x1 / ls
        x2_ = x2 / ls
        if diag:
            # k(x, x) = exp(0) = 1
            return torch.ones(
                x1.shape[:-1], dtype=x1.dtype, device=x1.device
            )
        # pairwise L1 distance via broadcasting
        diff = x1_.unsqueeze(-2) - x2_.unsqueeze(-3)
        dist = diff.abs().sum(dim=-1)
        return torch.exp(-dist)


class ConstantKernel(Kernel):


    def __init__(self, constant: float = 1.0, eval_gradients: bool = False,
                 **kwargs):
        super().__init__(**kwargs)
        self.eval_gradients = bool(eval_gradients)
        self.register_parameter(
            "raw_constant", torch.nn.Parameter(torch.zeros(1))
        )
        with torch.no_grad():
            # softplus^{-1}(c) = log(exp(c) - 1)
            self.raw_constant.fill_(math.log(math.expm1(max(constant, 1e-8))))

    @property
    def constant(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_constant)

    def forward(self, x1, x2, diag: bool = False, **params):
        c = self.constant
        if diag:
            return c.expand(x1.shape[:-1])
        shape = (*x1.shape[:-1], x2.shape[-2])
        return c.expand(shape)


# --------------------------------------------------------------------------- #
# Dictionary-based builder                                                    #
# --------------------------------------------------------------------------- #


def _as_float(x):
    if isinstance(x, (list, tuple)):
        return float(x[0])
    if torch.is_tensor(x):
        return float(x.detach().cpu().reshape(-1)[0])
    return float(x)



_GRAD_COMPATIBLE = ("gaussian", "sqe", "scaled_sqe", "constant",
                    "noise_multi", "noise")


def build_kernel_from_dict(
    kdict: dict,
    n_dims: int,
    eval_gradients: bool = False,
) -> Kernel:

    ktype = kdict.get("type", "gaussian")

    if eval_gradients and ktype not in _GRAD_COMPATIBLE:
        raise ValueError(
            f"eval_gradients=True is only supported for kernel types "
            f"{_GRAD_COMPATIBLE}; got '{ktype}'. The gradient-augmented "
            "backend uses gpytorch.kernels.RBFKernelGrad which is "
            "squared-exponential only — exactly mirroring legacy implementation's "
            "original gaussian_kernel/sqe_kernel gradient routines."
        )

    # width / lengthscale handling --------------------------------------------
    def _lengthscale_tensor(width) -> torch.Tensor:
        if isinstance(width, (list, tuple)):
            w = torch.as_tensor(width, dtype=torch.double).reshape(-1)
            if w.numel() == 1:
                return w.expand(n_dims).clone()
            return w
        if torch.is_tensor(width):
            w = width.to(dtype=torch.double).reshape(-1)
            if w.numel() == 1:
                return w.expand(n_dims).clone()
            return w
        return torch.full((n_dims,), float(width), dtype=torch.double)

    scaling = _as_float(kdict.get("scaling", 1.0))

    if ktype in ("gaussian", "sqe"):
        width = kdict.get("width", 1.0)
        ls = _lengthscale_tensor(width)
        base = RBFKernel(ard_num_dims=n_dims)
        with torch.no_grad():
            base.lengthscale = ls.reshape(1, -1)
        k = ScaleKernel(base)
        with torch.no_grad():
            k.outputscale = scaling
        return k

    if ktype == "laplacian":
        base = LaplaceKernel(ard_num_dims=n_dims)
        width = kdict.get("width", 1.0)
        with torch.no_grad():
            base.lengthscale = _lengthscale_tensor(width).reshape(1, -1)
        k = ScaleKernel(base)
        with torch.no_grad():
            k.outputscale = scaling
        return k

    if ktype == "linear":
        # The legacy linear kernel uses a "constant" term as bias.
        return LinearKernel()

    if ktype == "quadratic":
        return PolynomialKernel(power=2)

    if ktype == "constant":
        return ConstantKernel(
            constant=scaling, eval_gradients=eval_gradients,
        )

    if ktype in ("noise_multi", "noise"):
        # Noise is handled by the GP's likelihood, not as a kernel.
        return None

    raise ValueError(f"Unknown kernel type: {ktype}")


def build_composite_kernel(
    kernel_list: List[dict],
    n_dims: int,
    eval_gradients: bool = False,
) -> Kernel:
    additive_parts: List[Kernel] = []
    product_chain: Optional[Kernel] = None

    for kdict in kernel_list:
        k = build_kernel_from_dict(
            kdict, n_dims, eval_gradients=eval_gradients,
        )
        if k is None:
            # noise kernels are absorbed into the likelihood
            continue
        op = kdict.get("operation", "addition")
        if op == "multiplication":
            product_chain = (
                k if product_chain is None else ProductKernel(product_chain, k)
            )
        else:
            if product_chain is not None:
                additive_parts.append(product_chain)
                product_chain = None
            additive_parts.append(k)

    if product_chain is not None:
        additive_parts.append(product_chain)

    if not additive_parts:
        raise ValueError(
            "build_composite_kernel: no usable kernels in kernel_list "
            "(did you pass only noise kernels?)"
        )
    if len(additive_parts) == 1:
        return additive_parts[0]
    return AdditiveKernel(*additive_parts)


__all__ = [
    "LaplaceKernel",
    "ConstantKernel",
    "build_kernel_from_dict",
    "build_composite_kernel",
]
