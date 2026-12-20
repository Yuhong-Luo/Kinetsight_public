"""
@Date    : 2026-05-03
@Version : 0.4

"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


class RidgeRegression:
    

    def __init__(
        self,
        cv: Optional[str] = "loocv",
        W2: Optional[float] = None,
        Vh: Optional[np.ndarray] = None,
        rsteps: int = 3,
        seed: Optional[int] = None,
    ):
        self.cv = cv
        self._W2_init = W2
        self._Vh = Vh
        self.rsteps = int(rsteps)
        self.seed = seed

    # ------------------------------------------------------------------ #
    # Public API                                                         #
    # ------------------------------------------------------------------ #

    def find_optimal_regularization(
        self,
        X: np.ndarray,
        y: np.ndarray,
        p: float = 0.0,
    ) -> Dict[str, float]:
        """Search for the best ω (regularisation parameter).

        Returns a dict with the chosen ``omega2``, the resulting
        ``coefficients``, and any diagnostic values.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        n, d = X.shape

        # SVD of X.T @ X (legacy convention): V, W2, Vh
        V, W2, Vh = np.linalg.svd(X.T @ X)
        U, S, _ = np.linalg.svd(X, full_matrices=False)
        # singular values of X (not squared)

        # Seed the search with median(W2)
        w_init = float(np.median(W2)) if self._W2_init is None else float(self._W2_init)
        log_w = np.log10(max(w_init, 1e-12))

        best_omega2, best_score, best_coefs = None, np.inf, None
        window = 3.0  # log-decades to span
        for _ in range(self.rsteps):
            log_grid = np.linspace(log_w - window, log_w + window, 21)
            for lw in log_grid:
                omega2 = 10.0 ** lw
                coefs = self._solve(X, y, Vh, W2, omega2, p=p)
                score = self._score(X, y, U, S, Vh, W2, omega2, coefs)
                if score < best_score:
                    best_score = score
                    best_omega2 = omega2
                    best_coefs = coefs
            log_w = np.log10(best_omega2)
            window *= 0.3  # shrink

        return {
            "omega2": float(best_omega2),
            "coefficients": best_coefs,
            "score": float(best_score),
            "n_effective": float(np.sum(W2 / (W2 + best_omega2))),
        }

    # ------------------------------------------------------------------ #
    # Core solvers                                                       #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _solve(
        X: np.ndarray,
        y: np.ndarray,
        Vh: np.ndarray,
        W2: np.ndarray,
        omega2: float,
        p: float = 0.0,
    ) -> np.ndarray:
        """Closed-form ridge solution in the SVD basis.

        coefs = Vh^T @ diag(1/(W2+ω²)) @ Vh @ (X^T y + ω² p)
        """
        d = X.shape[1]
        inv = 1.0 / (W2 + omega2)
        rhs = X.T @ y + omega2 * (np.ones(d) * p if np.ndim(p) == 0 else p)
        return Vh.T @ (inv * (Vh @ rhs))

    def _score(
        self,
        X: np.ndarray,
        y: np.ndarray,
        U: np.ndarray,
        S: np.ndarray,
        Vh: np.ndarray,
        W2: np.ndarray,
        omega2: float,
        coefs: np.ndarray,
    ) -> float:
        """Return the model-selection score for a given ω."""
        resid = X @ coefs - y
        err_train = float(np.sqrt((resid ** 2).mean()))

        if self.cv == "loocv":
            # analytic leave-one-out:
            # P = I - U diag(W²/(W²+ω²)) Uᵀ ; LOOCV = yᵀ P diag(P)⁻² P y / n
            S2 = S ** 2
            dig1 = S2 / (S2 + omega2)
            P = np.eye(X.shape[0]) - U @ np.diag(dig1) @ U.T
            Py = P @ y
            diagP = np.clip(np.diag(P), 1e-12, None)
            loocv = float(np.sqrt((Py ** 2 / (diagP ** 2)).mean()))
            return loocv

        if self.cv == "bootstrap":
            # .632 bootstrap: EPE = sqrt(0.368 * err_train + 0.632 * err_boot)
            err_boot = self._bootstrap_err(X, y, Vh, W2, omega2)
            return float(np.sqrt(0.368 * err_train ** 2 + 0.632 * err_boot ** 2))

        # no CV: return training error only
        return err_train

    def _bootstrap_err(
        self,
        X: np.ndarray,
        y: np.ndarray,
        Vh: np.ndarray,
        W2: np.ndarray,
        omega2: float,
        n_samples: int = 30,
    ) -> float:
        rng = np.random.default_rng(self.seed)
        n = X.shape[0]
        errs = []
        for _ in range(n_samples):
            idx = rng.integers(0, n, size=n)  # was random_integers(0,n-1,...)
            mask = np.zeros(n, dtype=bool)
            mask[idx] = True
            oob = ~mask
            if oob.sum() == 0:
                continue
            Xb, yb = X[idx], y[idx]
            coefs = self._solve(Xb, yb, Vh, W2, omega2)
            pred_oob = X[oob] @ coefs
            errs.append(np.sqrt(((pred_oob - y[oob]) ** 2).mean()))
        return float(np.mean(errs)) if errs else 0.0


__all__ = ["RidgeRegression"]
