"""
@Date    : 2026-05-03
@Version : 0.4

"""
from __future__ import annotations

from typing import Dict, Iterable, Union

import numpy as np

try:
    import torch
    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


ArrayLike = Union[np.ndarray, Iterable, "torch.Tensor"]


def _to_numpy(x: ArrayLike) -> np.ndarray:
    """Coerce numpy arrays, lists, or torch tensors (CPU/GPU) into a flat
    numpy vector of floats."""
    if _HAS_TORCH and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().ravel().astype(float)
    return np.asarray(x, dtype=float).ravel()


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #


# Percentile set hard-coded in the legacy implementation, kept for compatibility.
_PERCENTILES = [99, 95, 75, 25, 5, 1]


def get_error(
    prediction: ArrayLike,
    target: ArrayLike,
    metrics: Iterable[str] = ("rmse", "absolute", "signed", "insensitive"),
    epsilon: float = 0.0,
    return_percentiles: bool = True,
) -> Dict[str, float]:
    
    p = _to_numpy(prediction)
    t = _to_numpy(target)
    if p.shape != t.shape:
        raise ValueError(
            f"prediction and target shape mismatch: {p.shape} vs {t.shape}"
        )
    diff = p - t
    result: Dict[str, float] = {}

    if "rmse" in metrics:
        sq = diff ** 2
        result["rmse_average"] = float(np.sqrt(sq.mean()))
        result["rmse_all"] = np.sqrt(sq)
        if return_percentiles:
            for pct in _PERCENTILES:
                result[f"rmse_percentile_{pct}"] = float(
                    np.percentile(np.sqrt(sq), pct)
                )

    if "absolute" in metrics:
        ab = np.abs(diff)
        result["absolute_average"] = float(ab.mean())
        result["absolute_all"] = ab
        if return_percentiles:
            for pct in _PERCENTILES:
                result[f"absolute_percentile_{pct}"] = float(
                    np.percentile(ab, pct)
                )

    if "signed" in metrics:
        result["signed_average"] = float(diff.mean())
        result["signed_all"] = diff
        if return_percentiles:
            for pct in _PERCENTILES:
                result[f"signed_percentile_{pct}"] = float(
                    np.percentile(diff, pct)
                )

    if "insensitive" in metrics:
        ins = np.maximum(np.abs(diff) - epsilon, 0.0)
        result["insensitive_average"] = float(ins.mean())
        result["insensitive_all"] = ins
        if return_percentiles:
            for pct in _PERCENTILES:
                result[f"insensitive_percentile_{pct}"] = float(
                    np.percentile(ins, pct)
                )

    return result


__all__ = ["get_error"]
