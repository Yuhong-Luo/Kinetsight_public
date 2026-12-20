"""
@Date    : 2026-05-03
@Version : 0.4

"""

from __future__ import annotations

import copy
import sys
import warnings
from contextlib import contextmanager
from typing import List, Optional

import numpy as np
import torch
import gpytorch
from gpytorch.constraints import GreaterThan, Interval
from gpytorch.distributions import MultivariateNormal, MultitaskMultivariateNormal
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood, MultitaskGaussianLikelihood
from gpytorch.means import ZeroMean
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.models import ExactGP

try:
    import linear_operator
except Exception:  # pragma: no cover
    linear_operator = None  # type: ignore

try:
    from botorch.models import SingleTaskGP
    from botorch.fit import fit_gpytorch_mll
    _HAS_BOTORCH = True
except Exception:  # pragma: no cover
    SingleTaskGP = None  # type: ignore
    fit_gpytorch_mll = None  # type: ignore
    _HAS_BOTORCH = False

try:
    from gpytorch.kernels import RBFKernelGrad
    _HAS_RBFGRAD = True
except Exception:  # pragma: no cover
    RBFKernelGrad = None  # type: ignore
    _HAS_RBFGRAD = False

try:
    from scipy.optimize import minimize
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    minimize = None  # type: ignore
    _HAS_SCIPY = False

from .gpfunctions.kernels import build_composite_kernel


# --------------------------------------------------------------------------- #
# Data scaling (inlined from gpfunctions/default_scale.py)                    #
# --------------------------------------------------------------------------- #


class _ScaleData:


    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_std_floor: Optional[float] = None,
        target_scale: Optional[float] = None,
    ):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        feature_std = X.std(axis=0)
        if feature_std_floor is None:
            feature_std = np.where(feature_std > 1e-12, feature_std, 1.0)
        else:
            feature_std = np.maximum(feature_std, float(feature_std_floor))
        self.feature_data = {
            "mean": X.mean(axis=0),
            "std": feature_std,
        }
        self.target_data = {
            "mean": float(y.mean()),
            "std": float(target_scale if target_scale is not None else
                         (y.std() if y.std() > 1e-12 else 1.0)),
        }

    def train(self, X: np.ndarray, y: np.ndarray):
        return self.scale_X(X), self.scale_y(y)

    def scale_X(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.feature_data["mean"]) / \
               self.feature_data["std"]

    def scale_y(self, y: np.ndarray) -> np.ndarray:
        return (np.asarray(y, dtype=float) - self.target_data["mean"]) / \
               self.target_data["std"]

    def rescale(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=float) * self.target_data["std"] + \
               self.target_data["mean"]


# --------------------------------------------------------------------------- #
# Custom ExactGP with gradient observations (value + gradient outputs)        #
# --------------------------------------------------------------------------- #


class _GradientGPModel(ExactGP):

    def __init__(
        self,
        train_x,
        train_y,
        likelihood,
        ard_num_dims: Optional[int],
        lengthscale_bounds: Optional[tuple] = None,
        outputscale_bounds: Optional[tuple] = None,
    ):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = ZeroMean()
        lengthscale_constraint = None
        if lengthscale_bounds is not None:
            lengthscale_constraint = Interval(
                float(lengthscale_bounds[0]), float(lengthscale_bounds[1])
            )
        if ard_num_dims is None:
            self.base_kernel = RBFKernelGrad(
                lengthscale_constraint=lengthscale_constraint
            )
        else:
            self.base_kernel = RBFKernelGrad(
                ard_num_dims=ard_num_dims,
                lengthscale_constraint=lengthscale_constraint,
            )
        outputscale_constraint = None
        if outputscale_bounds is not None:
            outputscale_constraint = Interval(
                float(outputscale_bounds[0]), float(outputscale_bounds[1])
            )
        self.covar_module = ScaleKernel(
            self.base_kernel,
            outputscale_constraint=outputscale_constraint,
        )

    def forward(self, x):
        covar_x = self.covar_module(x)
        d = x.size(-1)
        val_mean = self.mean_module(x)  # (*, n)
        mean_x = torch.zeros(*x.shape[:-1], d + 1, dtype=x.dtype, device=x.device)
        mean_x[..., 0] = val_mean
        return MultitaskMultivariateNormal(mean_x, covar_x)


# --------------------------------------------------------------------------- #
# The drop-in GaussianProcess class                                           #
# --------------------------------------------------------------------------- #


class GaussianProcess:

    eval_jac = False

    def __init__(
        self,
        train_fp=None,
        train_target=None,
        kernel_list: Optional[List[dict]] = None,
        regularization: float = 1e-3,
        regularization_bounds: Optional[tuple] = None,
        gradients=None,
        eval_gradients: bool = False,
        optimize_hyperparameters: bool = False,
        scale_data: bool = False,
        fix_width: bool = False,
        single_width: bool = False,
        feature_std_floor: Optional[float] = None,
        lengthscale_bounds: Optional[tuple] = None,
        freeze_hyperparameters: bool = False,
        max_cg_iterations: Optional[int] = 1000,
        optimizer: str = "adam",
        optimizer_max_iter: Optional[int] = 15000,
        compute_lml: bool = True,
        target_scale: Optional[float] = None,
        **kwargs,
    ):
        self.kernel_list = copy.deepcopy(kernel_list or [])
        self.regularization = float(regularization)
        self.regularization_bounds = regularization_bounds
        self.eval_gradients = bool(eval_gradients)
        self.scale_data = bool(scale_data)
        self.fix_width = bool(fix_width)
        self.single_width = bool(single_width)
        self.feature_std_floor = feature_std_floor
        self.target_scale = target_scale
        self.lengthscale_bounds = lengthscale_bounds
        self.freeze_hyperparameters = bool(freeze_hyperparameters)
        self.optimizer = str(optimizer).lower().replace("-", "_")
        if self.optimizer in ("l_bfgs", "l_bfgsb", "lbfgsb"):
            self.optimizer = "lbfgs"
        if self.optimizer in ("scipy_l_bfgs_b", "scipy_lbfgs_b", "scipy_lbfgsb"):
            self.optimizer = "scipy_lbfgsb"
        if self.optimizer not in ("adam", "lbfgs", "scipy_lbfgsb"):
            raise ValueError(
                "optimizer must be 'adam', 'lbfgs', or 'scipy_lbfgsb', "
                f"got {optimizer!r}"
            )
        if optimizer_max_iter is not None and int(optimizer_max_iter) <= 0:
            raise ValueError(
                "optimizer_max_iter must be a positive integer or None"
            )
        self.optimizer_max_iter = (
            None if optimizer_max_iter is None else int(optimizer_max_iter)
        )
        if max_cg_iterations is not None and int(max_cg_iterations) <= 0:
            raise ValueError(
                "max_cg_iterations must be a positive integer or None"
            )
        self.max_cg_iterations = (
            None if max_cg_iterations is None else int(max_cg_iterations)
        )
        self.force_single_lengthscale = self.fix_width or self.single_width
        self._use_grad_backend = (
            self.eval_gradients
            and gradients is not None
            and _HAS_RBFGRAD
        )

        # store raw arrays
        self._train_x_np = np.atleast_2d(np.asarray(train_fp, dtype=float))
        self._train_y_np = np.asarray(train_target, dtype=float).reshape(-1)
        self._train_grad_np = (
            np.asarray(gradients, dtype=float).reshape(
                self._train_x_np.shape[0], self._train_x_np.shape[1]
            )
            if gradients is not None else None
        )

        # scaling
        if self.scale_data:
            self.scaling = _ScaleData(
                self._train_x_np,
                self._train_y_np,
                feature_std_floor=self.feature_std_floor,
                target_scale=self.target_scale,
            )
        else:
            self.scaling = None

        # build model
        self._build_model()

        # hyperparameter optimisation (optional)
        if optimize_hyperparameters:
            self.optimize_hyperparameters()

        self.log_marginal_likelihood = self._compute_lml() if compute_lml else float("nan")

    # ----- construction helpers ------------------------------------------ #

    @contextmanager
    def _cg_context(self):
        if self.max_cg_iterations is None:
            with gpytorch.settings.max_cholesky_size(sys.maxsize):
                yield
            return
        if linear_operator is None:
            yield
            return
        with linear_operator.settings.max_cg_iterations(self.max_cg_iterations):
            yield

    def _t(self, a, dtype=torch.double) -> torch.Tensor:
        """Convert an array-like to a double tensor on CPU."""
        if isinstance(a, torch.Tensor):
            return a.to(dtype=dtype)
        return torch.as_tensor(np.asarray(a), dtype=dtype)

    def _scaled_train_x(self) -> np.ndarray:
        if self.scaling is None:
            return self._train_x_np
        return self.scaling.scale_X(self._train_x_np)

    def _scaled_train_y(self) -> np.ndarray:
        if self.scaling is None:
            return self._train_y_np
        return self.scaling.scale_y(self._train_y_np)

    def _build_model(self) -> None:
        X = self._t(self._scaled_train_x())
        n_dims = X.shape[-1]

        covar_module = build_composite_kernel(
            self.kernel_list, n_dims=n_dims,
            eval_gradients=self.eval_gradients,
        )

        # noise handling
        lo, hi = self._noise_bounds()
        # Floor for the noise variance: must be > 0 to avoid numerical issues
        # but LOW enough that users who want a ~1e-4 regularization aren't
        # forced off the floor. gpytorch's default is 1e-6; we drop it to 1e-12
        # so that regularization**2 for reg >= 1e-6 fits comfortably.
        _NOISE_FLOOR = 1e-12
        fixed_noise_val = None
        if lo is not None and hi is not None and abs(hi - lo) < 1e-12:
            # fixed noise
            lo_v = max(lo, _NOISE_FLOOR)
            hi_v = max(hi, _NOISE_FLOOR)
            # widen interval slightly to avoid boundary issues with inverse
            # softplus; init_noise sits in the middle.
            lo_b = lo_v * 0.99
            hi_b = hi_v * 1.01
            noise_constraint = Interval(lo_b, hi_b)
            freeze_noise = True
            fixed_noise_val = 0.5 * (lo_b + hi_b)
        elif lo is not None:
            noise_constraint = GreaterThan(max(lo, _NOISE_FLOOR))
            freeze_noise = False
        else:
            noise_constraint = GreaterThan(_NOISE_FLOOR)
            freeze_noise = False

        # Initial noise variance must lie strictly inside the constraint.
        if fixed_noise_val is not None:
            init_noise = fixed_noise_val
        else:
            init_noise = max(float(self.regularization) ** 2, _NOISE_FLOOR * 10)
            if lo is not None:
                init_noise = max(init_noise, float(lo) * 1.001)

        if self._use_grad_backend:
            # gradient-augmented GP
            n, d = self._train_x_np.shape
            y_val = self._scaled_train_y().reshape(n, 1)
            g_scale = (
                1.0 if self.scaling is None
                else self.scaling.target_data["std"]
            )
            if self.scaling is None:
                grads = self._train_grad_np / g_scale
            else:
                feature_std = np.asarray(
                    self.scaling.feature_data["std"], dtype=float
                ).reshape(1, d)
                grads = self._train_grad_np * feature_std / g_scale
            y = np.concatenate([y_val, grads], axis=1)  # (n, d+1)
            Y = self._t(y)
            noise_energy = float(self.regularization)
            noise_forces = float(self.regularization)
            noise_bounds = None
            for kdict in self.kernel_list:
                if kdict.get("type") == "noise_multi":
                    hp = kdict.get("hyperparameters", [])
                    if len(hp) >= 2:
                        noise_energy = float(hp[0])
                        noise_forces = float(hp[1])
                    elif len(hp) == 1:
                        noise_energy = noise_forces = float(hp[0])
                    noise_bounds = kdict.get("bounds")
                    break
            task_noise_constraint = self._task_noise_constraint(
                noise_bounds, d, _NOISE_FLOOR, X.dtype, X.device
            )
            likelihood = MultitaskGaussianLikelihood(
                num_tasks=d + 1,
                rank=0,
                has_global_noise=False,
                noise_constraint=GreaterThan(_NOISE_FLOOR),
            )
            if task_noise_constraint is not None:
                likelihood.register_constraint(
                    "raw_task_noises", task_noise_constraint
                )
            with torch.no_grad():
                task_noises = torch.full(
                    (d + 1,),
                    max(noise_forces ** 2, _NOISE_FLOOR * 1.01),
                    dtype=X.dtype,
                    device=X.device,
                )
                task_noises[0] = max(noise_energy ** 2, _NOISE_FLOOR * 1.01)
                if noise_bounds is not None and len(noise_bounds) >= 2:
                    e_lo, e_hi = noise_bounds[0]
                    f_lo, f_hi = noise_bounds[1]
                    task_noises[0] = self._inside_interval(
                        task_noises[0], float(e_lo) ** 2, float(e_hi) ** 2
                    )
                    task_noises[1:] = self._inside_interval(
                        task_noises[1:], float(f_lo) ** 2, float(f_hi) ** 2
                    )
                likelihood.task_noises = task_noises
            fixed_task_noise = self._fixed_noise_multi(noise_bounds)
            if fixed_task_noise:
                for p in likelihood.parameters():
                    p.requires_grad_(False)
            elif d > 1 and noise_bounds is not None:
                self._tie_force_task_noise_gradients(likelihood)
            signal_kdict = next(
                (k for k in self.kernel_list
                 if k.get("type") not in ("noise", "noise_multi")),
                {},
            )
            scaling_bounds, fixed_scaling = self._signal_scaling_bounds(
                signal_kdict
            )
            outputscale_bounds = None if fixed_scaling else scaling_bounds
            ard_num_dims = None if self.force_single_lengthscale else d
            self._model = _GradientGPModel(
                X, Y, likelihood, ard_num_dims=ard_num_dims,
                lengthscale_bounds=self.lengthscale_bounds,
                outputscale_bounds=outputscale_bounds,
            )

            with torch.no_grad():
                width = self._lengthscale_tensor(
                    signal_kdict.get("width", 1.0), d, X.dtype, X.device
                )
                scaling = float(signal_kdict.get("scaling", 1.0))
                if self.lengthscale_bounds is not None:
                    lo_ls, hi_ls = self.lengthscale_bounds
                    width = torch.clamp(width, min=float(lo_ls), max=float(hi_ls))
                if scaling_bounds is not None:
                    lo_s, hi_s = scaling_bounds
                    scaling = lo_s if fixed_scaling else min(
                        max(scaling, lo_s), hi_s
                    )
                if self.force_single_lengthscale:
                    self._model.base_kernel.lengthscale = width.reshape(1, 1)
                else:
                    self._model.base_kernel.lengthscale = width.reshape(1, d)
                self._model.covar_module.outputscale = scaling

            if fixed_scaling:
                self._model.covar_module.raw_outputscale.requires_grad_(False)
            if self.fix_width:
                for p in self._model.base_kernel.parameters():
                    p.requires_grad_(False)
            if self.freeze_hyperparameters:
                for module in (
                    self._model.base_kernel,
                    self._model.covar_module,
                    self._model.likelihood,
                ):
                    for p in module.parameters():
                        p.requires_grad_(False)

        else:
            Y = self._t(self._scaled_train_y()).reshape(-1, 1)
            likelihood = GaussianLikelihood(noise_constraint=noise_constraint)
            likelihood.noise = init_noise
            if freeze_noise:
                for p in likelihood.parameters():
                    p.requires_grad_(False)
            if _HAS_BOTORCH:
                self._model = SingleTaskGP(
                    train_X=X, train_Y=Y,
                    likelihood=likelihood,
                    covar_module=covar_module,
                    mean_module=ZeroMean(),
                    outcome_transform=None,
                )
            else:
                self._model = _ExactValueGP(
                    X, Y.reshape(-1), likelihood, covar_module
                )

        self._train_x = X
        self._train_y = Y
        self._energy_only_alpha = None

    def _noise_bounds(self):
        if self.regularization_bounds is None:
            return None, None
        a, b = self.regularization_bounds
        # treat bounds as in regularization space; we pass their squares as
        # variance bounds when they differ.
        if a == 0.0 and b == 0.0:
            return 0.0, 0.0
        return float(a) ** 2, float(b) ** 2

    @staticmethod
    def _signal_scaling_bounds(kdict):
        bounds = kdict.get("scaling_bounds")
        if bounds is None or len(bounds) == 0:
            return None, False
        lo, hi = bounds[0]
        lo = float(lo)
        hi = float(hi)
        return (lo, hi), abs(hi - lo) < 1e-12

    @staticmethod
    def _task_noise_constraint(bounds, n_dims, floor, dtype, device):
        if bounds is None or len(bounds) < 2:
            return GreaterThan(floor)
        e_lo, e_hi = bounds[0]
        f_lo, f_hi = bounds[1]
        if e_hi is None or f_hi is None:
            return GreaterThan(floor)
        def _variance_interval(lo, hi):
            lo_v = max(float(lo) ** 2, floor)
            hi_v = max(float(hi) ** 2, floor * 1.01)
            if hi_v <= lo_v:
                center = max(float(lo) ** 2, floor * 1.01)
                delta = max(abs(center) * 0.01, floor * 0.01)
                return max(center - delta, floor), center + delta
            return lo_v, hi_v

        f_lower, f_upper = _variance_interval(f_lo, f_hi)
        e_lower, e_upper = _variance_interval(e_lo, e_hi)
        lower = torch.full(
            (n_dims + 1,),
            f_lower,
            dtype=dtype,
            device=device,
        )
        upper = torch.full(
            (n_dims + 1,),
            f_upper,
            dtype=dtype,
            device=device,
        )
        lower[0] = e_lower
        upper[0] = e_upper
        return Interval(lower, upper)

    def _lengthscale_tensor(self, width, n_dims, dtype, device):
        if torch.is_tensor(width):
            values = width.to(dtype=dtype, device=device).reshape(-1)
        elif isinstance(width, (list, tuple, np.ndarray)):
            values = torch.as_tensor(width, dtype=dtype, device=device).reshape(-1)
        else:
            values = torch.full((1,), float(width), dtype=dtype, device=device)
        if self.force_single_lengthscale:
            return values[:1]
        if values.numel() == 1:
            return values.repeat(n_dims)
        if values.numel() != n_dims:
            raise ValueError(
                f"width has {values.numel()} entries but expected 1 or {n_dims}"
            )
        return values

    @staticmethod
    def _fixed_noise_multi(bounds):
        if bounds is None or len(bounds) < 2:
            return False
        for lo, hi in bounds[:2]:
            if hi is None or abs(float(hi) - float(lo)) >= 1e-12:
                return False
        return True

    def _noise_multi_bounds(self):
        for kdict in self.kernel_list:
            if kdict.get("type") == "noise_multi":
                return kdict.get("bounds")
        return None

    def _has_noise_kernel(self):
        return any(
            k.get("type") in ("noise", "noise_multi")
            for k in self.kernel_list
        )

    def _gradient_energy_only_mean(self, X_te: torch.Tensor) -> torch.Tensor:
        """Energy posterior mean for a gradient GP without materializing tasks.

        RBFKernelGrad returns value+gradient tasks for every test point. Finite
        difference force evaluation only needs the energy mean at x+h/x-h, so
        selecting the energy rows avoids carrying gradient test tasks through
        the whole prediction path.
        """
        if not self._use_grad_backend:
            raise RuntimeError("energy-only gradient prediction needs grad backend")

        self._model.eval()
        self._model.likelihood.eval()
        if self._energy_only_alpha is None:
            train_mvn = self._model.likelihood(self._model.forward(self._train_x))
            train_covar = train_mvn.lazy_covariance_matrix
            train_y = self._train_y.reshape(-1)
            try:
                self._energy_only_alpha = train_covar.solve(
                    train_y.unsqueeze(-1)
                ).squeeze(-1)
            except Exception:
                self._energy_only_alpha = torch.linalg.solve(
                    train_covar.to_dense(), train_y
                )

        energy_test_train = self._manual_energy_train_covar(X_te)
        mean = energy_test_train.matmul(self._energy_only_alpha)
        return mean.reshape(-1)

    def _manual_energy_train_covar(self, X_te: torch.Tensor) -> torch.Tensor:
        """Energy-task covariance rows against gradient-GP training tasks.

        This mirrors the energy rows of ``ScaleKernel(RBFKernelGrad)`` after
        RBFKernelGrad's multitask permutation, but avoids materializing the
        full value+gradient test task covariance for finite-difference force
        calls.
        """
        X_te = X_te.to(dtype=self._train_x.dtype, device=self._train_x.device)
        X_tr = self._train_x
        m, d = X_te.shape
        n = X_tr.shape[0]

        lengthscale = self._model.base_kernel.lengthscale.to(
            dtype=X_tr.dtype, device=X_tr.device,
        ).reshape(-1)
        if lengthscale.numel() == 1:
            lengthscale = lengthscale.repeat(d)
        outputscale = self._model.covar_module.outputscale.to(
            dtype=X_tr.dtype, device=X_tr.device,
        )

        diff = X_te[:, None, :] - X_tr[None, :, :]
        inv_l2 = 1.0 / lengthscale.pow(2)
        sqdist = (diff.pow(2) * inv_l2.reshape(1, 1, d)).sum(dim=-1)
        k_ee = outputscale * torch.exp(-0.5 * sqdist)
        k_eg = k_ee[:, :, None] * diff * inv_l2.reshape(1, 1, d)

        rows = torch.empty(
            m, n * (d + 1), dtype=X_tr.dtype, device=X_tr.device,
        )
        block = rows.reshape(m, n, d + 1)
        block[:, :, 0] = k_ee
        block[:, :, 1:] = k_eg
        return rows

    @staticmethod
    def _inside_interval(value, lo, hi):
        lo = float(lo)
        hi = float(hi)
        if hi <= lo:
            return torch.as_tensor(lo, dtype=value.dtype, device=value.device)
        margin = (hi - lo) * 1e-6
        return torch.clamp(value, min=lo + margin, max=hi - margin)

    @staticmethod
    def _tie_force_task_noise_gradients(likelihood):
        def _shared_force_noise_gradient(grad):
            if grad.numel() <= 2:
                return grad
            tied = grad.clone()
            tied[1:] = grad[1:].mean()
            return tied

        likelihood.raw_task_noises.register_hook(_shared_force_noise_gradient)

    def _compute_lml(self) -> float:
        try:
            mll = ExactMarginalLogLikelihood(
                self._model.likelihood, self._model
            )
            # mll must be computed in train mode
            self._model.train()
            self._model.likelihood.train()
            with self._cg_context():
                output = self._model(self._train_x)
                if self._use_grad_backend:
                    target = self._train_y.reshape(-1)
                else:
                    target = self._train_y.reshape(-1)
                loss = mll(output, target)
            return float(loss.detach().item())
        except Exception:
            return float("nan")
        finally:
            self._model.eval()
            self._model.likelihood.eval()

    # ----- public API ---------------------------------------------------- #

    def optimize_hyperparameters(self, global_opt: bool = False) -> None:
        if self.freeze_hyperparameters:
            self._model.eval()
            self._model.likelihood.eval()
            self.log_marginal_likelihood = self._compute_lml()
            self._sync_kernel_list()
            return

        self._model.train()
        self._model.likelihood.train()
        mll = ExactMarginalLogLikelihood(self._model.likelihood, self._model)
        fitted = False
        if self.optimizer == "scipy_lbfgsb":
            fitted = self._manual_scipy_lbfgsb_fit(
                mll, maxiter=self.optimizer_max_iter
            )
        if self.optimizer == "lbfgs" and not fitted:
            self._manual_lbfgs_fit(
                mll,
                iters=(
                    15000
                    if self.optimizer_max_iter is None
                    else self.optimizer_max_iter
                ),
            )
            fitted = True
        if _HAS_BOTORCH and not self._use_grad_backend and not fitted:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with self._cg_context():
                        fit_gpytorch_mll(mll)
                fitted = True
            except Exception:
                fitted = False
        if not fitted:
            # manual Adam fallback (also the path for the gradient-GP)
            self._manual_adam_fit(
                mll,
                iters=(
                    15000
                    if self.optimizer_max_iter is None
                    else self.optimizer_max_iter
                ),
            )
        self._model.eval()
        self._model.likelihood.eval()
        self._energy_only_alpha = None
        self.log_marginal_likelihood = self._compute_lml()
        self._sync_kernel_list()

    def _manual_adam_fit(self, mll, iters: int = 100, lr: float = 0.1):
        params = [p for p in self._model.parameters() if p.requires_grad]
        if not params:
            return
        opt = torch.optim.Adam(params, lr=lr)
        for _ in range(iters):
            opt.zero_grad()
            with self._cg_context():
                output = self._model(self._train_x)
                target = (
                    self._train_y if not self._use_grad_backend
                    else self._train_y.reshape(-1)
                )
                if not self._use_grad_backend:
                    target = self._train_y.reshape(-1)
                loss = -mll(output, target)
            loss.backward()
            opt.step()

    def _manual_lbfgs_fit(self, mll, iters: int = 50, lr: float = 0.5):
        params = [p for p in self._model.parameters() if p.requires_grad]
        if not params:
            return
        opt = torch.optim.LBFGS(
            params,
            lr=lr,
            max_iter=iters,
            line_search_fn="strong_wolfe",
        )

        def closure():
            opt.zero_grad()
            with self._cg_context():
                output = self._model(self._train_x)
                target = self._train_y.reshape(-1)
                loss = -mll(output, target)
            loss.backward()
            return loss

        opt.step(closure)

    def _manual_scipy_lbfgsb_fit(
        self,
        mll,
        maxiter: Optional[int] = 15000,
    ) -> bool:
        if not _HAS_SCIPY:
            warnings.warn(
                "scipy is not available; falling back to torch LBFGS/Adam",
                RuntimeWarning,
            )
            return False

        variables = []
        bounds = []
        lengthscale_indices = None
        lengthscale_shape = None
        outputscale_index = None
        energy_noise_index = None
        force_noise_index = None

        base = getattr(self._model, "base_kernel", None)
        if (
            base is not None
            and getattr(base, "raw_lengthscale", None) is not None
            and base.raw_lengthscale.requires_grad
        ):
            lengthscale = base.lengthscale.detach().reshape(-1).cpu().numpy()
            lengthscale_shape = tuple(base.lengthscale.shape)
            start = len(variables)
            variables.extend(float(v) for v in lengthscale)
            lengthscale_indices = slice(start, len(variables))
            if self.lengthscale_bounds is None:
                bounds.extend((1e-12, None) for _ in lengthscale)
            else:
                lo, hi = self.lengthscale_bounds
                bounds.extend((float(lo), float(hi)) for _ in lengthscale)

        scale_kernel = getattr(self._model, "covar_module", None)
        if (
            scale_kernel is not None
            and getattr(scale_kernel, "raw_outputscale", None) is not None
            and scale_kernel.raw_outputscale.requires_grad
        ):
            outputscale_index = len(variables)
            variables.append(float(scale_kernel.outputscale.detach().cpu()))
            scaling_bounds, _ = self._signal_scaling_bounds(
                next(
                    (
                        k for k in self.kernel_list
                        if k.get("type") not in ("noise", "noise_multi")
                    ),
                    {},
                )
            )
            if scaling_bounds is None:
                bounds.append((1e-12, None))
            else:
                lo, hi = scaling_bounds
                bounds.append((float(lo), float(hi)))

        noise_bounds = self._noise_multi_bounds()
        likelihood = getattr(self._model, "likelihood", None)
        if (
            self._use_grad_backend
            and likelihood is not None
            and hasattr(likelihood, "task_noises")
            and getattr(likelihood, "raw_task_noises", None) is not None
            and likelihood.raw_task_noises.requires_grad
            and noise_bounds is not None
            and len(noise_bounds) >= 2
        ):
            task_noises = likelihood.task_noises.detach().reshape(-1)
            e_lo, e_hi = noise_bounds[0]
            f_lo, f_hi = noise_bounds[1]
            energy_noise_index = len(variables)
            variables.append(float(torch.sqrt(task_noises[0]).cpu()))
            bounds.append((float(e_lo), float(e_hi)))
            if task_noises.numel() >= 2:
                force_noise_index = len(variables)
                variables.append(float(torch.sqrt(task_noises[1]).cpu()))
                bounds.append((float(f_lo), float(f_hi)))

        if not variables:
            return False

        x0 = np.asarray(variables, dtype=float)

        def set_params(values):
            values = np.asarray(values, dtype=float)
            clipped = []
            for value, (lower, upper) in zip(values, bounds):
                if lower is not None:
                    lower = float(lower)
                    margin = max(abs(lower) * 1e-7, 1e-12)
                    value = max(lower + margin, float(value))
                if upper is not None:
                    upper = float(upper)
                    margin = max(abs(upper) * 1e-7, 1e-12)
                    value = min(upper - margin, float(value))
                clipped.append(value)
            values = np.asarray(clipped, dtype=float)
            with torch.no_grad():
                if lengthscale_indices is not None:
                    ls = np.asarray(values[lengthscale_indices], dtype=float)
                    base.lengthscale = torch.as_tensor(
                        ls.reshape(lengthscale_shape),
                        dtype=self._train_x.dtype,
                        device=self._train_x.device,
                    )
                if outputscale_index is not None:
                    scale_kernel.outputscale = torch.as_tensor(
                        float(values[outputscale_index]),
                        dtype=self._train_x.dtype,
                        device=self._train_x.device,
                    )
                if energy_noise_index is not None:
                    task_noises = likelihood.task_noises.detach().clone()
                    e_val = float(values[energy_noise_index]) ** 2
                    task_noises[0] = e_val
                    if force_noise_index is not None and task_noises.numel() > 1:
                        f_val = float(values[force_noise_index]) ** 2
                        task_noises[1:] = f_val
                    likelihood.task_noises = task_noises

        def objective(values):
            set_params(values)
            try:
                with torch.no_grad(), self._cg_context():
                    output = self._model(self._train_x)
                    target = self._train_y.reshape(-1)
                    loss = -mll(output, target)
            except Exception:
                # During finite-difference L-BFGS-B, a trial set of GP
                # hyperparameters can make the gradient-GP covariance
                # numerically non-positive-definite.  It is simply an
                # infeasible point for the optimizer, not a failed NEB run.
                return np.finfo(float).max
            value = float(loss.detach().cpu())
            if not np.isfinite(value):
                return np.finfo(float).max
            return value

        options = {"eps": 1e-4}
        if maxiter is not None:
            options["maxiter"] = int(maxiter)
        previous_state = {
            name: value.detach().clone()
            for name, value in self._model.state_dict().items()
        }
        try:
            result = minimize(
                objective,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options=options,
            )
            final_loss = objective(result.x)
            if not np.isfinite(final_loss) or final_loss >= np.finfo(float).max:
                raise RuntimeError("L-BFGS-B ended at an infeasible GP point")
            set_params(result.x)
        except Exception as exc:
            # Preserve the known previous parameter set.  In particular, do
            # not fall through to Adam/LBFGS, which may repeat the same bad
            # covariance trial and abort a DFT-backed NEB calculation.
            self._model.load_state_dict(previous_state)
            warnings.warn(
                "GP hyperparameter optimization encountered an infeasible "
                f"covariance; retaining the previous parameters ({exc}).",
                RuntimeWarning,
            )
        return True

    def _sync_kernel_list(self) -> None:
        tree = self._covar_module_of_interest()
        scales = _collect_scale_kernels(tree)
        entries = [k for k in self.kernel_list
                   if k.get("type") not in ("noise_multi", "noise")]
        for kdict, sk in zip(entries, scales):
            if sk is None:
                continue
            base = sk.base_kernel
            try:
                ls = base.lengthscale.detach().cpu().numpy().reshape(-1).tolist()
                kdict["width"] = ls if len(ls) > 1 else ls[0]
            except AttributeError:
                pass
            try:
                kdict["scaling"] = float(sk.outputscale.detach().cpu().item())
            except AttributeError:
                pass
        if self._use_grad_backend:
            noise_kdict = next(
                (k for k in self.kernel_list if k.get("type") == "noise_multi"),
                None,
            )
            if noise_kdict is not None:
                try:
                    task_noises = (
                        self._model.likelihood.task_noises.detach()
                        .cpu()
                        .numpy()
                        .reshape(-1)
                    )
                    if task_noises.size >= 2:
                        noise_kdict["hyperparameters"] = [
                            float(np.sqrt(max(task_noises[0], 0.0))),
                            float(np.sqrt(max(task_noises[1], 0.0))),
                        ]
                except AttributeError:
                    pass

    def _covar_module_of_interest(self):
        if self._use_grad_backend:
            return self._model.covar_module
        return getattr(self._model, "covar_module", None)

    # ----- prediction ---------------------------------------------------- #

    def predict(
        self,
        test_fp,
        uncertainty: bool = False,
        get_validation_error: bool = False,
        get_training_error: bool = False,
        test_target=None,
        get_gradients: bool = False,
        energy_only: bool = False,
    ) -> dict:
        """Predict targets (and optionally uncertainty / gradient) 
        """
        X_te_np = np.atleast_2d(np.asarray(test_fp, dtype=float))
        if self.scaling is not None:
            X_te_np = self.scaling.scale_X(X_te_np)
        X_te = self._t(X_te_np)

        self._model.eval()
        self._model.likelihood.eval()

        gradient_np = None  # only filled in the gradient-backend path
        gradient_var_np = None

        with torch.no_grad(), gpytorch.settings.fast_pred_var(), self._cg_context():
            if self._use_grad_backend:
                if energy_only and not uncertainty and not get_gradients:
                    mu = self._gradient_energy_only_mean(X_te).cpu().numpy()
                    var = None
                else:
                    posterior = self._model(X_te)
                    d = self._train_x_np.shape[1]
                    m = X_te.shape[0]
                    mean_full = posterior.mean.reshape(m, d + 1)
                    mu = mean_full[:, 0].cpu().numpy()
                    if get_gradients:
                        gradient_np = mean_full[:, 1:].cpu().numpy()
                    if uncertainty:
                        # ONLY pay for the multitask variance when the caller
                        # actually wants it — see the perf note above.
                        var_full = posterior.variance.reshape(m, d + 1)
                        var = var_full[:, 0].cpu().numpy()
                        if get_gradients:
                            gradient_var_np = var_full[:, 1:].cpu().numpy()
                        if self._has_noise_kernel():
                            energy_noise = float(
                                self._model.likelihood.task_noises[0]
                                .detach()
                                .cpu()
                                .item()
                            )
                            var = var + energy_noise
                    else:
                        var = None
            else:
                posterior = self._model.posterior(X_te) if hasattr(
                    self._model, "posterior"
                ) else self._model.likelihood(self._model(X_te))
                if hasattr(posterior, "mean"):
                    mu_t = posterior.mean.reshape(-1)
                else:
                    mu_t = posterior.mean
                mu = mu_t.cpu().numpy()
                if uncertainty:
                    if hasattr(posterior, "variance"):
                        var_t = posterior.variance.reshape(-1)
                    else:
                        var_t = posterior.variance
                    var = var_t.cpu().numpy()
                else:
                    var = None

        # rescale targets
        if self.scaling is not None:
            mu = mu * self.scaling.target_data["std"] + \
                 self.scaling.target_data["mean"]
            if var is not None:
                var = var * (self.scaling.target_data["std"] ** 2)
            if gradient_np is not None:
                feature_std = np.asarray(
                    self.scaling.feature_data["std"], dtype=float
                ).reshape(1, -1)
                gradient_scale = self.scaling.target_data["std"] / feature_std
                gradient_np = gradient_np * gradient_scale
                if gradient_var_np is not None:
                    gradient_var_np = gradient_var_np * gradient_scale ** 2

        result = {"prediction": mu.reshape(-1, 1)}

        if uncertainty:
            std = np.sqrt(np.clip(var, 0.0, None))
            # Legacy behavior defines uncertainty_with_reg as posterior std plus the
            # regularization value, not quadrature with the noise variance.
            std_with_reg = std + self.regularization
            result["uncertainty"] = std
            result["uncertainty_with_reg"] = std_with_reg

        if gradient_np is not None:
            result["gradient"] = gradient_np
        if gradient_var_np is not None:
            result["gradient_std"] = np.sqrt(
                np.clip(gradient_var_np, 0.0, None)
            )

        if get_training_error:
            p_tr = self.predict(self._train_x_np, uncertainty=False)
            err = p_tr["prediction"].reshape(-1) - self._train_y_np
            result["training_rmse"] = float(np.sqrt((err ** 2).mean()))

        if get_validation_error and test_target is not None:
            t = np.asarray(test_target, dtype=float).reshape(-1)
            err = mu - t
            result["validation_rmse"] = float(np.sqrt((err ** 2).mean()))

        return result

    def update_data(
        self,
        train_fp,
        train_target,
        gradients=None,
        eval_gradients: Optional[bool] = None,
        **kwargs,
    ) -> None:
        self._train_x_np = np.atleast_2d(np.asarray(train_fp, dtype=float))
        self._train_y_np = np.asarray(train_target, dtype=float).reshape(-1)
        if gradients is not None:
            self._train_grad_np = np.asarray(gradients, dtype=float).reshape(
                self._train_x_np.shape[0], self._train_x_np.shape[1]
            )
        else:
            self._train_grad_np = None
        if eval_gradients is not None:
            self.eval_gradients = bool(eval_gradients)
        # Re-evaluate the backend toggle in case any of (eval_gradients,
        # gradients) just changed.
        self._use_grad_backend = (
            self.eval_gradients
            and self._train_grad_np is not None
            and _HAS_RBFGRAD
        )
        if self.scale_data:
            self.scaling = _ScaleData(self._train_x_np, self._train_y_np,
                                      self.feature_std_floor, self.target_scale)
        self._build_model()
        self.log_marginal_likelihood = self._compute_lml()

    def update_gp(self) -> None:
        """Recompute the GP with current data (no data change)."""
        self._build_model()
        self.log_marginal_likelihood = self._compute_lml()

    # ----- back-compat ---------------------------------------------------- #

    @property
    def train_fp(self) -> np.ndarray:
        return self._train_x.detach().cpu().numpy()

    @property
    def train_target(self) -> np.ndarray:
        return self._train_y.detach().cpu().numpy().reshape(-1, 1)

    @property
    def N_D(self) -> int:
        return int(self._train_x_np.shape[1])

    @property
    def cinv(self) -> np.ndarray:
        with torch.no_grad(), self._cg_context():
            C = self._model.likelihood(
                self._model.forward(self._train_x)
            ).covariance_matrix
            Cinv = torch.linalg.inv(C)
            return Cinv.detach().cpu().numpy()


# --------------------------------------------------------------------------- #
# Minimal botorch-free fallback ExactGP (only used when botorch missing)      #
# --------------------------------------------------------------------------- #


class _ExactValueGP(ExactGP):
    def __init__(self, train_x, train_y, likelihood, covar_module):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = ZeroMean()
        self.covar_module = covar_module

    def forward(self, x):
        return MultivariateNormal(self.mean_module(x), self.covar_module(x))


# --------------------------------------------------------------------------- #
# helpers                                                                     #
# --------------------------------------------------------------------------- #


def _collect_scale_kernels(kernel) -> list:
    out = []

    def visit(k):
        # AdditiveKernel/ProductKernel have .kernels attribute
        if hasattr(k, "kernels"):
            for sub in k.kernels:
                visit(sub)
            return
        if isinstance(k, ScaleKernel):
            out.append(k)
        else:
            out.append(None)

    visit(kernel)
    return out


__all__ = ["GaussianProcess"]
