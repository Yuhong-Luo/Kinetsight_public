"""Acquisition functions for ML-NEB Bayesian optimisation.

All selector functions take ``e_interior`` and ``unc_interior``
(numpy arrays over images[1:-1]) and return a 0-based interior index.

The unified dispatcher :func:`pick_acquisition` maps an acquisition
name string to the appropriate selector and returns ``(interior_idx,
state_updates)`` where ``state_updates`` carries any mutable per-run
state (only used by ``unc_adaptive_ucb``).
"""
from __future__ import annotations

import numpy as np

try:
    from ase.parallel import parprint
except ImportError:  # pragma: no cover
    def parprint(*a, **kw):  # type: ignore
        print(*a, **kw)

# ---------------------------------------------------------------------------
# Human-readable descriptions (used in run() config banners)
# ---------------------------------------------------------------------------

ACQ_DESCRIPTIONS: dict[str, str] = {
    "uncertainty_parity": (
        "argmax(uncertainty) until max(uncertainty) < unc_convergence; then "
        "iter%2 alternation; if stationary_point_found, prefer "
        "argmax(uncertainty) within the low-uncertainty branch."
    ),
    "uncertainty_then_ucb": (
        "argmax(uncertainty) until max(uncertainty) < unc_convergence; "
        "then argmax(E + uncertainty)."
    ),
    "residual_then_ucb": (
        "Delta-learning rule: while max(uncertainty) >= unc_convergence, "
        "choose argmax(|E_corr - E_MLP|); then choose argmax(E + uncertainty)."
    ),
    "ucb": "μ + κ·σ  (Upper Confidence Bound).",
    "ucb_squared": "μ + κ·σ²  (UCB with squared uncertainty).",
    "ucb_power": "μ + κ·σ^γ  (UCB with configurable power of uncertainty).",
    "gp_ucb": "μ + C·√(log(t+1)/n)·σ  (GP-UCB, theoretically motivated).",
    "multi_objective": "w₁·μ_norm + w₂·fmax_norm + w₃·σ_norm  (multi-objective).",
    "multiplicative": "μ^α · σ^β · (1+fmax)^γ  (multiplicative combination).",
    "position_weighted": "μ + κ·σ·weight(position)  (position-weighted UCB).",
    "local_max": "UCB score boosted near local energy maxima along the path.",
    "residual_risk_ucb": (
        "Delta-learning risk UCB: μ_norm + κ·σ_norm + λ·curvature_norm, "
        "where curvature is a path-spike proxy for residual-model mismatch."
    ),
    "force_bottleneck_ucb": (
        "Delta-learning force bottleneck UCB: μ_norm + κ·σ_norm + λ·slope_norm, "
        "where slope is the forward path-energy gradient proxy."
    ),
    "unc_adaptive_ucb": (
        "UCB with sliding-window adaptive κ derived from target exploitation "
        "ratio (uncertainty-adaptive)."
    ),
    "ts_kg": (
        "Discrete barrier knowledge-gradient approximation: choose the point "
        "with largest expected reduction of TS/barrier uncertainty."
    ),
    "ts_local_kg": (
        "Alias of ts_kg for local TS/barrier knowledge-gradient benchmark runs."
    ),
}

# ---------------------------------------------------------------------------
# Built-in acquisition rules  (return 0-based interior index)
# ---------------------------------------------------------------------------


def _gradient_proxy(values: np.ndarray) -> np.ndarray:
    """Return |gradient|, with a zero proxy for single-image interiors."""
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return np.zeros_like(values)
    return np.abs(np.gradient(values))


def _forward_gradient_proxy(values: np.ndarray) -> np.ndarray:
    """Return the uphill/downhill segment magnitude starting at each image."""
    values = np.asarray(values, dtype=float)
    proxy = np.zeros_like(values)
    if values.size < 2:
        return proxy
    proxy[:-1] = np.abs(np.diff(values))
    return proxy


def _curvature_proxy(values: np.ndarray) -> np.ndarray:
    """Return a discrete second-difference proxy for path energy spikes."""
    values = np.asarray(values, dtype=float)
    proxy = np.zeros_like(values)
    if values.size < 3:
        return proxy
    proxy[1:-1] = np.abs(values[:-2] - 2.0 * values[1:-1] + values[2:])
    return proxy


def _norm01(values: np.ndarray) -> np.ndarray:
    """Normalize finite values to [0, 1], returning zeros for flat arrays."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    span = vmax - vmin
    if span < 1e-12:
        return np.zeros_like(values)
    return (values - vmin) / span


def uncertainty_parity(e_interior: np.ndarray, unc_interior: np.ndarray,
                       iter_idx: int, unc_convergence: float,
                       stationary_point_found: bool, **_) -> int:
    idx = int(np.argmax(unc_interior))
    if np.max(unc_interior) < unc_convergence:
        if iter_idx % 2 == 0:
            idx = int(np.argmax(unc_interior))
        else:
            idx = int(np.argmax(e_interior + unc_interior))
        if stationary_point_found:
            idx = int(np.argmax(unc_interior))
    return idx


def uncertainty_then_ucb(e_interior: np.ndarray, unc_interior: np.ndarray,
                         unc_convergence: float, **_) -> int:
    idx = int(np.argmax(unc_interior))
    if np.max(unc_interior) < unc_convergence:
        idx = int(np.argmax(e_interior + unc_interior))
    return idx


def residual_then_ucb(
    e_interior: np.ndarray,
    unc_interior: np.ndarray,
    delta_residual_interior: np.ndarray | None = None,
    unc_convergence: float = 0.05,
    **_,
) -> int:
    if np.max(unc_interior) < unc_convergence:
        return int(np.argmax(e_interior + unc_interior))
    if delta_residual_interior is None or len(delta_residual_interior) == 0:
        return int(np.argmax(unc_interior))
    residual = np.abs(np.asarray(delta_residual_interior, dtype=float))
    if residual.shape != e_interior.shape:
        return int(np.argmax(unc_interior))
    return int(np.argmax(residual))


# ---------------------------------------------------------------------------
# UCB-style acquisition functions
# ---------------------------------------------------------------------------


def ucb(e_interior: np.ndarray, unc_interior: np.ndarray,
        kappa: float, **_) -> int:
    """Standard UCB: argmax(μ + κ·σ)."""
    return int(np.argmax(e_interior + kappa * unc_interior))


def ucb_squared(e_interior: np.ndarray, unc_interior: np.ndarray,
                kappa: float, **_) -> int:
    """UCB with squared uncertainty: argmax(μ + κ·σ²)."""
    score = e_interior + kappa * unc_interior ** 2
    idx = int(np.argmax(score))
    parprint(f"[UCB-squared] max_score={score[idx]:.3e}")
    return idx


def ucb_power(e_interior: np.ndarray, unc_interior: np.ndarray,
              kappa: float, gamma: float = 1.0, **_) -> int:
    """UCB with configurable power: argmax(μ + κ·σ^γ)."""
    score = e_interior + kappa * unc_interior ** gamma
    idx = int(np.argmax(score))
    parprint(f"[UCB-power] gamma={gamma:.2f}, max_score={score[idx]:.3e}")
    return idx


def gp_ucb(e_interior: np.ndarray, unc_interior: np.ndarray,
           iter_idx: int, n_train: int, C: float = 2.0, **_) -> int:
    """GP-UCB: argmax(μ + C·√(log(t+1)/n)·σ).

    Theoretically motivated exploration bonus with decaying β_t.
    """
    beta_t = C * np.sqrt(np.log(iter_idx + 1) / (n_train + 1e-6))
    score = e_interior + beta_t * unc_interior
    idx = int(np.argmax(score))
    parprint(f"[GP-UCB] C={C:.2f}, beta_t={beta_t:.3e}, max_score={score[idx]:.3e}")
    return idx


def multi_objective(e_interior: np.ndarray, unc_interior: np.ndarray,
                    w1: float = 0.5, w2: float = 0.2, w3: float = 0.3,
                    **_) -> int:
    """Multi-objective: w1·μ_norm + w2·fmax_norm + w3·σ_norm."""
    f_proxy = _gradient_proxy(e_interior)
    eps = 1e-6

    def _norm(x: np.ndarray) -> np.ndarray:
        return (x - x.min()) / (x.max() - x.min() + eps)

    score = w1 * _norm(e_interior) + w2 * _norm(f_proxy) + w3 * _norm(unc_interior)
    idx = int(np.argmax(score))
    parprint(f"[Multi-obj] w=[{w1:.2f},{w2:.2f},{w3:.2f}], max_score={score[idx]:.3e}")
    return idx


def multiplicative(e_interior: np.ndarray, unc_interior: np.ndarray,
                   alpha_m: float = 1.0, beta_m: float = 1.0,
                   gamma_m: float = 0.5, **_) -> int:
    """Multiplicative: μ^α · σ^β · (1+fmax)^γ."""
    f_proxy = _gradient_proxy(e_interior)
    score = (
        (e_interior - e_interior.min() + 0.1) ** alpha_m
        * (unc_interior + 0.01) ** beta_m
        * (f_proxy + 1.0) ** gamma_m
    )
    idx = int(np.argmax(score))
    parprint(f"[Multiplicative] α={alpha_m:.2f}, β={beta_m:.2f}, γ={gamma_m:.2f}, "
             f"max_score={score[idx]:.3e}")
    return idx


def position_weighted(e_interior: np.ndarray, unc_interior: np.ndarray,
                      kappa: float, weight_type: str = "barrier", **_) -> int:
    """Position-weighted UCB: higher weight near the transition state region."""
    n = len(e_interior)
    if weight_type == "barrier":
        weights = (
            (e_interior - e_interior.min())
            / (e_interior.max() - e_interior.min() + 1e-6)
            + 0.5
        )
    elif weight_type == "center":
        center = n // 2
        weights = 1.0 - np.abs(np.arange(n) - center) / max(center, 1) + 0.5
    else:
        weights = np.ones(n)
    score = e_interior + kappa * unc_interior * weights
    idx = int(np.argmax(score))
    parprint(f"[Position-weighted] type={weight_type}, max_score={score[idx]:.3e}")
    return idx


def local_max(e_interior: np.ndarray, unc_interior: np.ndarray,
              kappa: float, window: int = 2, **_) -> int:
    """UCB with bonus score near local energy maxima along the path."""
    n = len(e_interior)
    is_local_max = np.zeros(n, dtype=bool)
    for i in range(n):
        lo, hi = max(0, i - window), min(n, i + window + 1)
        if e_interior[i] == np.max(e_interior[lo:hi]):
            is_local_max[i] = True

    score = e_interior + kappa * unc_interior
    bonus = np.zeros_like(score)
    for i in range(n):
        if is_local_max[i]:
            lo, hi = max(0, i - window), min(n, i + window + 1)
            bonus[lo:hi] += 0.5 * np.max(score)
    score = score + bonus
    idx = int(np.argmax(score))
    parprint(f"[Local-max] found {int(np.sum(is_local_max))} local maxima, "
             f"max_score={score[idx]:.3e}")
    return idx


def residual_risk_ucb(
    e_interior: np.ndarray,
    unc_interior: np.ndarray,
    kappa: float = 1.0,
    residual_weight: float = 1.0,
    **_,
) -> int:
    """UCB biased toward sharp delta-learning residual-risk regions.

    The acquisition interface currently receives only path energy and GP
    uncertainty.  A large discrete curvature is therefore used as the local
    residual-risk proxy: it marks spikes/kinks where the MLP prior plus delta
    GP is most likely to be locally inconsistent with a smooth reaction path.
    """
    curvature = _curvature_proxy(e_interior)
    score = (
        _norm01(e_interior)
        + float(kappa) * _norm01(unc_interior)
        + float(residual_weight) * _norm01(curvature)
    )
    idx = int(np.argmax(score))
    parprint(
        f"[Residual-risk-UCB] κ={kappa:.3g}, λ={residual_weight:.3g}, "
        f"max_curv={float(np.max(curvature)):.3e}, max_score={score[idx]:.3e}"
    )
    return idx


def force_bottleneck_ucb(
    e_interior: np.ndarray,
    unc_interior: np.ndarray,
    kappa: float = 1.0,
    force_weight: float = 1.0,
    **_,
) -> int:
    """UCB biased toward steep path-energy segments.

    This uses the forward finite-difference slope along the current path as a
    cheap bottleneck proxy.  In delta-learning runs it targets images just
    before locally steep corrected-energy changes.
    """
    slope = _forward_gradient_proxy(e_interior)
    score = (
        _norm01(e_interior)
        + float(kappa) * _norm01(unc_interior)
        + float(force_weight) * _norm01(slope)
    )
    idx = int(np.argmax(score))
    parprint(
        f"[Force-bottleneck-UCB] κ={kappa:.3g}, λ={force_weight:.3g}, "
        f"max_slope={float(np.max(slope)):.3e}, max_score={score[idx]:.3e}"
    )
    return idx


def _softmax_stable(values: np.ndarray, temperature: float) -> np.ndarray:
    """Return a numerically stable softmax over 1D values."""
    tau = max(float(temperature), 1e-12)
    shifted = (np.asarray(values, dtype=float) - float(np.max(values))) / tau
    exp_values = np.exp(shifted)
    return exp_values / (float(np.sum(exp_values)) + 1e-300)


def ts_kg(
    e_interior: np.ndarray,
    unc_interior: np.ndarray,
    ts_kg_temperature: float = 0.20,
    ts_kg_lengthscale: float = 1.0,
    ts_kg_noise: float = 1e-8,
    **_,
) -> int:
    """Discrete approximation to barrier knowledge-gradient acquisition.

    Let ``B = max_i E_i`` be the barrier random variable on the current
    discrete path.  We approximate ``P(i is TS)`` with a softmax over the
    posterior mean energies and approximate the path covariance with a
    squared-exponential kernel over image index distance:

    ``Cov(E_i, E_j) ≈ σ_i σ_j exp(-d(i,j)^2 / (2 l^2))``.

    The score for observing candidate ``j`` is then the TS-probability-weighted
    posterior variance reduction of the probable TS energies:

    ``a(j) = Σ_i P_TS(i) Cov(E_i,E_j)^2 / (Var(E_j)+noise)``.
    """
    n = len(e_interior)
    if n == 0:
        return 0

    sigma = np.maximum(np.asarray(unc_interior, dtype=float), 0.0)
    sigma2 = sigma ** 2
    if not np.any(sigma2 > 0.0):
        return int(np.argmax(e_interior))

    p_ts = _softmax_stable(e_interior, ts_kg_temperature)
    positions = np.arange(n, dtype=float)
    lengthscale = max(float(ts_kg_lengthscale), 1e-12)
    distance2 = (positions[:, None] - positions[None, :]) ** 2
    corr2 = np.exp(-distance2 / (lengthscale ** 2))

    numerator = (p_ts[:, None] * sigma2[:, None] * sigma2[None, :] * corr2).sum(axis=0)
    score = numerator / (sigma2 + max(float(ts_kg_noise), 1e-300))
    idx = int(np.argmax(score))
    parprint(
        f"[TS-KG] tau={ts_kg_temperature:.3g}, l={ts_kg_lengthscale:.3g}, "
        f"max_pTS={float(np.max(p_ts)):.3f}, max_score={score[idx]:.3e}"
    )
    return idx


def unc_adaptive_ucb(
    e_interior: np.ndarray,
    unc_interior: np.ndarray,
    iter_idx: int,
    unc_history_max: list,
    unc_history_min: list,
    unc_history_avg: list,
    global_greed: float = 0.45,
    sensitivity: float = 1.0,
    window_size: int = 3,
    **_,
) -> tuple[int, list, list, list]:
    """UCB with sliding-window adaptive κ derived from a target exploitation ratio.

    Returns ``(interior_idx, updated_unc_history_max,
    updated_unc_history_min, updated_unc_history_avg)`` so the caller
    can persist the window state across iterations.
    """
    max_unc = float(np.max(unc_interior))
    avg_unc = float(np.mean(unc_interior))
    std_unc = float(np.std(unc_interior))
    min_unc = float(np.min(unc_interior))

    # Update sliding window history (copy to avoid mutating caller's list).
    hist_max = list(unc_history_max) + [max_unc]
    hist_min = list(unc_history_min) + [min_unc]
    hist_avg = list(unc_history_avg) + [avg_unc]
    if len(hist_max) > window_size:
        hist_max = hist_max[-window_size:]
        hist_min = hist_min[-window_size:]
        hist_avg = hist_avg[-window_size:]

    unc_max_w = max(hist_max)
    unc_min_w = min(hist_min)
    unc_range = unc_max_w - unc_min_w
    mu_range = float(np.mean(e_interior - e_interior.min())) + 1e-6

    adj_max = adj_avg = adj_ratio = adj_cv = adjustment = 0.0
    max_unc_norm = avg_unc_norm = 0.0

    if unc_range < 1e-4:
        parprint(f"[Unc-Adaptive-UCB] WARNING: uncertainty range very small "
                 f"({unc_range:.2e}) — using high exploitation (r=0.80)")
        target_ratio = 0.80
        kappa_adaptive = (mu_range / (avg_unc + 1e-6)) * (1.0 / target_ratio - 1.0)
    else:
        max_unc_norm = (max_unc - unc_min_w) / unc_range
        avg_unc_norm = (avg_unc - unc_min_w) / unc_range
        unc_ratio = max_unc / (avg_unc + 1e-6)
        cv_unc = std_unc / (avg_unc + 1e-6)

        adj_max   = -0.25 * max_unc_norm
        adj_avg   = +0.20 * (1.0 - avg_unc_norm)
        adj_ratio = -0.15 * float(np.tanh((unc_ratio - 2.0) / 1.5))
        adj_cv    = -0.10 * float(np.tanh((cv_unc - 0.8) / 0.5))
        adjustment = sensitivity * (adj_max + adj_avg + adj_ratio + adj_cv)
        target_ratio = float(np.clip(global_greed + adjustment, 0.15, 0.95))

        if target_ratio >= 0.99:
            kappa_adaptive = 0.01
        elif target_ratio <= 0.01:
            kappa_adaptive = 999.0
        else:
            kappa_adaptive = (mu_range / avg_unc) * (1.0 / target_ratio - 1.0)

    score = e_interior + kappa_adaptive * unc_interior
    idx = int(np.argmax(score))

    actual_mu_share = mu_range
    actual_sig_share = kappa_adaptive * avg_unc
    actual_ratio = actual_mu_share / (actual_mu_share + actual_sig_share + 1e-6)

    parprint(f"\n{'='*70}")
    parprint(f"[Unc-Adaptive-UCB] Iteration {iter_idx}")
    parprint(f"{'-'*70}")
    parprint(f"Uncertainty Statistics:")
    parprint(f"  Current: max_σ={max_unc:.4f}, avg_σ={avg_unc:.4f}, "
             f"std_σ={std_unc:.4f}, min_σ={min_unc:.4f}")
    parprint(f"  Window ({len(hist_max)} iters): max={unc_max_w:.4f}, "
             f"min={unc_min_w:.4f}, range={unc_range:.4f}")
    if unc_range >= 1e-4:
        parprint(f"  Distribution: ratio(max/avg)={max_unc/(avg_unc+1e-6):.2f}, "
                 f"CV(std/avg)={std_unc/(avg_unc+1e-6):.2f}")
        parprint(f"\nNormalized (to window):")
        parprint(f"  max_σ_norm={max_unc_norm:.3f}, avg_σ_norm={avg_unc_norm:.3f}")
        parprint(f"\nAdjustments (sensitivity={sensitivity:.2f}):")
        parprint(f"  Δ_max={adj_max:+.3f}, Δ_avg={adj_avg:+.3f}, "
                 f"Δ_ratio={adj_ratio:+.3f}, Δ_CV={adj_cv:+.3f}")
        parprint(f"  Total adjustment: {adjustment:+.3f}")
    parprint(f"\nExploitation Control:")
    parprint(f"  global_greed={global_greed:.3f}, target_ratio={target_ratio:.3f} "
             f"({target_ratio*100:.1f}%)")
    parprint(f"  κ_adaptive={kappa_adaptive:.2f}, actual_ratio={actual_ratio:.3f} "
             f"({actual_ratio*100:.1f}%)")
    parprint(f"\nAll Candidate Images:")
    parprint(f"{'Image':<8} {'E (eV)':<12} {'σ (eV)':<12} "
             f"{'E_contrib':<12} {'σ_contrib':<12} {'Score':<12} {'Selected':<10}")
    parprint(f"{'-'*90}")
    for i in range(len(e_interior)):
        sel = " ← ***" if i == idx else ""
        parprint(f"{i+1:<8} {e_interior[i]:<12.4f} {unc_interior[i]:<12.6f} "
                 f"{e_interior[i]:<12.4f} {kappa_adaptive*unc_interior[i]:<12.6f} "
                 f"{score[i]:<12.4f} {sel}")
    parprint(f"\nSelection:")
    parprint(f"  Selected image {idx+1}/{len(e_interior)}: "
             f"E={e_interior[idx]:.4f} eV, σ={unc_interior[idx]:.4f} eV")
    parprint(f"  Score = {e_interior[idx]:.4f} + {kappa_adaptive:.2f}"
             f"×{unc_interior[idx]:.4f} = {score[idx]:.4f}")
    parprint(f"{'='*70}\n")

    return idx, hist_max, hist_min, hist_avg


# ---------------------------------------------------------------------------
# Kappa update helpers  (used by UCB variants in MLNEB_Combined)
# ---------------------------------------------------------------------------


def update_kappa(gp, list_train, list_targets, index_mask, max_target,
                 iter_idx: int, kappa0: float, alpha: float, beta: float,
                 eps: float = 1e-6) -> float:
    """Decay kappa based on GP training-set MAE.

    κ_t = kappa0 · exp(−α·t) · (1 + β·err_norm)
    """
    train_fp = np.asarray(list_train, dtype=float)
    if index_mask is not None:
        train_fp = train_fp[:, np.ravel(index_mask)]
    preds = gp.predict(test_fp=train_fp)["prediction"].flatten() + max_target
    y_true = np.asarray(list_targets).flatten()
    err = np.mean(np.abs(preds - y_true))
    err_norm = err / (np.max(np.abs(y_true)) + eps)
    kappa = kappa0 * np.exp(-alpha * iter_idx) * (1.0 + beta * err_norm)
    parprint(f"[kappa update] err_norm={err_norm:.3e}, kappa={kappa:.3e}")
    return float(kappa)


def update_kappa_cv(uncertainty_path: np.ndarray, kappa0: float,
                    eps: float = 1e-6) -> float:
    """Kappa from the coefficient of variation of the path uncertainties.

    κ = kappa0 · std(σ_path) / mean(σ_path)
    """
    sigma = np.asarray(uncertainty_path[1:-1])
    std_sigma = float(np.std(sigma))
    mean_sigma = float(np.mean(sigma)) + eps
    kappa = kappa0 * (std_sigma / mean_sigma)
    parprint(f"[kappa CV] std={std_sigma:.3e}, mean={mean_sigma:.3e}, kappa={kappa:.3e}")
    return float(kappa)


def apply_repeat_guard(
    selected_idx: int,
    uncertainty_path: np.ndarray,
    candidate_positions: list[np.ndarray],
    recent_positions: list[np.ndarray] | None,
    repeat_limit: int,
    rms_threshold: float,
) -> tuple[int, list[np.ndarray], bool]:
    """Redirect only genuinely repeated candidate structures.

    Image numbers are deliberately ignored: an image is only a changing slot
    on the current NEB path.  A proposal counts as repeated when its coordinate
    RMSD is within ``rms_threshold`` of each of the previous ``repeat_limit``
    selected structures.  The fallback is the highest-uncertainty candidate
    that is structurally distinct from those recent structures.
    """
    limit = int(repeat_limit)
    if limit < 1:
        raise ValueError("repeat_limit must be at least 1")
    threshold = float(rms_threshold)
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("rms_threshold must be a positive finite number")

    uncertainty = np.asarray(uncertainty_path[1:-1], dtype=float)
    candidates = [np.asarray(pos, dtype=float).reshape(-1) for pos in candidate_positions]
    if len(candidates) != len(uncertainty):
        raise ValueError(
            "candidate_positions must contain one structure per interior image"
        )
    idx = int(selected_idx)
    if idx < 0 or idx >= len(candidates):
        raise IndexError("selected_idx is outside the interior candidate range")
    history = [
        np.asarray(pos, dtype=float).reshape(-1).copy()
        for pos in (recent_positions or [])
    ][-limit:]

    def structure_rms(a: np.ndarray, b: np.ndarray) -> float:
        if a.shape != b.shape or a.size % 3 != 0:
            raise ValueError("candidate structures must have matching 3N coordinates")
        return float(np.linalg.norm(a - b) / np.sqrt(max(a.size // 3, 1)))

    selected_position = candidates[idx]
    should_redirect = (
        len(candidates) > 1
        and len(history) >= limit
        and all(
            structure_rms(selected_position, previous) <= threshold
            for previous in history[-limit:]
        )
    )

    triggered = False
    if should_redirect:
        for alternative_idx in np.argsort(-uncertainty, kind="stable"):
            alternative_idx = int(alternative_idx)
            if alternative_idx == idx:
                continue
            alternative_position = candidates[alternative_idx]
            if all(
                structure_rms(alternative_position, previous) > threshold
                for previous in history[-limit:]
            ):
                idx = alternative_idx
                selected_position = alternative_position
                triggered = True
                break

    history = (history + [selected_position.copy()])[-limit:]
    return idx, history, triggered


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------


def pick_acquisition(
    acq: str,
    e_path: np.ndarray,
    uncertainty_path: np.ndarray,
    iter_idx: int,
    unc_convergence: float,
    stationary_point_found: bool,
    *,
    kappa: float = 1.0,
    gamma: float = 1.0,
    C: float = 2.0,
    n_train: int = 0,
    w1: float = 0.5,
    w2: float = 0.2,
    w3: float = 0.3,
    alpha_m: float = 1.0,
    beta_m: float = 1.0,
    gamma_m: float = 0.5,
    weight_type: str = "barrier",
    window: int = 2,
    unc_history_max: list | None = None,
    unc_history_min: list | None = None,
    unc_history_avg: list | None = None,
    global_greed: float = 0.45,
    sensitivity: float = 1.0,
    window_size: int = 3,
    ts_kg_temperature: float = 0.20,
    ts_kg_lengthscale: float = 1.0,
    ts_kg_noise: float = 1e-8,
    residual_weight: float = 1.0,
    force_weight: float = 1.0,
    delta_residual_path: np.ndarray | None = None,
) -> tuple[int, dict]:
    """Select the next interior image index using acquisition function *acq*.

    Parameters
    ----------
    acq : str
        Acquisition function name.  One of the keys in :data:`ACQ_DESCRIPTIONS`.
    e_path : array
        Predicted energy along the full path (including endpoints).
    uncertainty_path : array
        GP 2-sigma uncertainty along the full path (including endpoints).
    iter_idx : int
        Current BO iteration counter.
    unc_convergence : float
        Uncertainty convergence threshold (eV).
    stationary_point_found : bool
        Whether a stationary point has been located so far.
    **kwargs
        Acquisition-specific hyperparameters (see individual functions).

    Returns
    -------
    interior_idx : int
        0-based index into ``images[1:-1]``.
    state_updates : dict
        Mutable per-run state updated this call.  Currently only non-empty
        for ``unc_adaptive_ucb`` (returns updated ``unc_history_*`` lists).
    """
    e_interior = np.asarray(e_path[1:-1], dtype=float)
    unc_interior = np.asarray(uncertainty_path[1:-1], dtype=float)
    if delta_residual_path is None:
        delta_residual_interior = None
    else:
        delta_residual_interior = np.asarray(delta_residual_path[1:-1], dtype=float)
    if len(unc_interior) == 0:
        return 0, {}

    acq_key = acq.lower()
    state_updates: dict = {}

    shared = dict(
        e_interior=e_interior,
        unc_interior=unc_interior,
        iter_idx=iter_idx,
        unc_convergence=unc_convergence,
        stationary_point_found=stationary_point_found,
        kappa=kappa,
        gamma=gamma,
        C=C,
        n_train=n_train,
        w1=w1, w2=w2, w3=w3,
        alpha_m=alpha_m, beta_m=beta_m, gamma_m=gamma_m,
        weight_type=weight_type,
        window=window,
        ts_kg_temperature=ts_kg_temperature,
        ts_kg_lengthscale=ts_kg_lengthscale,
        ts_kg_noise=ts_kg_noise,
        residual_weight=residual_weight,
        force_weight=force_weight,
        delta_residual_interior=delta_residual_interior,
    )

    _dispatch = {
        "uncertainty_parity": uncertainty_parity,
        "uncertainty_then_ucb": uncertainty_then_ucb,
        "residual_then_ucb": residual_then_ucb,
        "ucb": ucb,
        "ucb_squared": ucb_squared,
        "ucb_power": ucb_power,
        "gp_ucb": gp_ucb,
        "multi_objective": multi_objective,
        "multiplicative": multiplicative,
        "position_weighted": position_weighted,
        "local_max": local_max,
        "residual_risk_ucb": residual_risk_ucb,
        "force_bottleneck_ucb": force_bottleneck_ucb,
        "ts_kg": ts_kg,
        "ts_local_kg": ts_kg,
    }

    if acq_key in _dispatch:
        idx = _dispatch[acq_key](**shared)
    elif acq_key == "unc_adaptive_ucb":
        idx, hmax, hmin, havg = unc_adaptive_ucb(
            e_interior=e_interior,
            unc_interior=unc_interior,
            iter_idx=iter_idx,
            unc_history_max=unc_history_max or [],
            unc_history_min=unc_history_min or [],
            unc_history_avg=unc_history_avg or [],
            global_greed=global_greed,
            sensitivity=sensitivity,
            window_size=window_size,
        )
        state_updates = {
            "unc_history_max": hmax,
            "unc_history_min": hmin,
            "unc_history_avg": havg,
        }
    else:
        known = ", ".join(sorted(list(_dispatch) + ["unc_adaptive_ucb"]))
        raise ValueError(f"Unknown acquisition {acq!r}. Known acquisitions: {known}")

    return idx, state_updates


__all__ = [
    "ACQ_DESCRIPTIONS",
    "uncertainty_parity", "uncertainty_then_ucb", "residual_then_ucb",
    "ucb", "ucb_squared", "ucb_power", "gp_ucb",
    "multi_objective", "multiplicative", "position_weighted",
    "local_max", "residual_risk_ucb", "force_bottleneck_ucb",
    "unc_adaptive_ucb", "ts_kg",
    "update_kappa", "update_kappa_cv",
    "apply_repeat_guard", "pick_acquisition",
]
