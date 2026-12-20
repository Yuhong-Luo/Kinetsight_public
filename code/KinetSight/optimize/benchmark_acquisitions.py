"""Benchmark runner for ML-NEB acquisition functions.

Compares multiple acquisition strategies using the :class:`MLNEB` class
from ``mlneb.py``.  Each strategy runs in its own subdirectory so their
output files (``training_set.traj``, ``path_history.csv``, etc.)
do not collide.

Usage
-----
Import and call :func:`run_benchmark`, or run the file directly after
filling in the ``if __name__ == "__main__"`` block at the bottom.

Acquisition configs
-------------------
Each entry in ``acquisition_configs`` is a dict with:

  ``acquisition`` : str
      Name passed to ``MLNEB.run(acquisition=...)``.
      Supported names are listed in
      :mod:`KinetSight.optimize.acquisitions`, including ``"ucb"``,
      ``"ucb_squared"``, ``"ucb_power"``, ``"gp_ucb"``, ``"multi_objective"``,
      ``"multiplicative"``, ``"position_weighted"``, ``"local_max"``,
      ``"residual_risk_ucb"``, ``"force_bottleneck_ucb"``,
      ``"unc_adaptive_ucb"``, ``"ts_kg"``, ``"ts_local_kg"``.

  ``label`` : str (optional)
      Human-readable name for reports.  Defaults to ``acquisition``.

  ``init_kwargs`` : dict (optional)
      Extra keyword arguments forwarded to ``MLNEB.__init__``.
      E.g. ``{"n_images": 9, "mic": True}``.

  ``run_kwargs`` : dict (optional)
      Extra keyword arguments forwarded to ``MLNEB.run``.
      E.g. ``{"fmax": 0.05, "steps": 60}``.

  ``acquisition_kwargs`` : dict (optional)
      Acquisition-function hyperparameters forwarded via
      ``MLNEB.run(acquisition_kwargs=...)``.
      E.g. ``{"kappa": 1.5, "gamma": 1.5}`` for ``"ucb_power"``.
"""
from __future__ import annotations

import csv
import os
import time
from copy import deepcopy
from typing import Any, Dict, List, Optional

import numpy as np

from .mlneb import MLNEB
from .acquisitions import ACQ_DESCRIPTIONS

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_benchmark(
    initial_state,
    final_state,
    ase_calculator,
    acquisition_configs: List[Dict[str, Any]],
    *,
    n_images: int = 7,
    fmax: float = 0.05,
    unc_convergence: float = 0.05,
    steps: int = 120,
    ml_steps: int = 750,
    max_step: float = 0.25,
    dt: float = 0.025,
    mic: bool = False,
    interpolation: str = "linear",
    neb_method: str = "improvedtangent",
    output_dir: str = "benchmark_results",
    full_output: bool = False,
    diagnostics: bool = True,
) -> Dict[str, Any]:
    """Run ML-NEB with each acquisition config and collect statistics.

    Parameters
    ----------
    initial_state : str or Atoms
        Initial end-point of the NEB path.
    final_state : str or Atoms
        Final end-point of the NEB path.
    ase_calculator : ASE Calculator
        Calculator for real-landscape energy/force evaluations.
    acquisition_configs : list of dict
        Acquisition function configurations.  See module docstring for
        the expected keys (``acquisition``, ``label``, ``init_kwargs``,
        ``run_kwargs``, ``acquisition_kwargs``).
    n_images : int
        Default number of NEB images (can be overridden per config via
        ``init_kwargs``).
    fmax : float
        Default force convergence criterion (eV/Å).
    unc_convergence : float
        Default uncertainty convergence threshold (eV).
    steps : int
        Default maximum BO iterations.
    ml_steps : int
        Default max MDMin steps per inner NEB optimisation.
    max_step : float
        Default early-stop uncertainty ceiling (eV).
    dt : float
        Default MDMin time step.
    mic : bool
        Use minimum-image convention.
    interpolation : str
        NEB interpolation method (``"linear"`` or ``"idpp"``).
    neb_method : str
        NEB variant (``"improvedtangent"``, ``"aseneb"``, ``"eb"``).
    output_dir : str
        Parent directory for per-run subdirectories and the comparison CSV.
    full_output : bool
        Verbose MDMin / GP output.
    diagnostics : bool
        Per-iteration timing heartbeat.

    Returns
    -------
    results : dict
        Keyed by run label.  Each value is a dict with timing, convergence,
        and barrier data.
    """
    os.makedirs(output_dir, exist_ok=True)
    original_dir = os.getcwd()
    results: Dict[str, Any] = {}

    for idx, cfg in enumerate(acquisition_configs):
        acq_name = cfg.get("acquisition", "uncertainty_then_ucb")
        label = cfg.get("label", acq_name)
        run_tag = f"{idx+1:02d}_{label}"

        print(f"\n{'='*70}")
        print(f"  Benchmark {idx+1}/{len(acquisition_configs)}: {label}")
        print(f"  Acquisition : {acq_name}")
        desc = ACQ_DESCRIPTIONS.get(acq_name.lower(), "(see acquisitions.py)")
        print(f"  Description : {desc}")
        acq_kw = cfg.get("acquisition_kwargs", {})
        if acq_kw:
            print(f"  Acq kwargs  : {acq_kw}")
        print(f"{'='*70}\n")

        work_dir = os.path.join(output_dir, run_tag)
        os.makedirs(work_dir, exist_ok=True)
        os.chdir(work_dir)

        t_wall_start = time.perf_counter()
        try:
            init_kw = dict(cfg.get("init_kwargs", {}))
            init_kw.setdefault("n_images", n_images)
            init_kw.setdefault("mic", mic)
            init_kw.setdefault("interpolation", interpolation)
            init_kw.setdefault("neb_method", neb_method)
            init_kw.setdefault("restart", False)

            mlneb = MLNEB(
                start=initial_state,
                end=final_state,
                ase_calc=ase_calculator,
                **init_kw,
            )

            run_kw = dict(cfg.get("run_kwargs", {}))
            run_kw.setdefault("fmax", fmax)
            run_kw.setdefault("unc_convergence", unc_convergence)
            run_kw.setdefault("steps", steps)
            run_kw.setdefault("ml_steps", ml_steps)
            run_kw.setdefault("max_step", max_step)
            run_kw.setdefault("dt", dt)
            run_kw.setdefault("full_output", full_output)
            run_kw.setdefault("diagnostics", diagnostics)

            mlneb.run(
                acquisition=acq_name,
                acquisition_kwargs=cfg.get("acquisition_kwargs"),
                **run_kw,
            )

            wall_time = time.perf_counter() - t_wall_start
            n_evals = len(mlneb.list_targets) - 2  # subtract the 2 endpoints
            converged = bool(mlneb.max_abs_forces <= run_kw["fmax"])

            barrier_fwd = float(
                np.max(mlneb.e_path) - mlneb.e_path[0]
            ) if mlneb.e_path.size > 0 else float("nan")
            barrier_bwd = float(
                np.max(mlneb.e_path) - mlneb.e_path[-1]
            ) if mlneb.e_path.size > 0 else float("nan")
            max_unc = float(
                np.max(mlneb.uncertainty_path[1:-1])
            ) if mlneb.uncertainty_path.size > 2 else float("nan")

            results[label] = {
                "label": label,
                "acquisition": acq_name,
                "acquisition_kwargs": deepcopy(acq_kw),
                "config": deepcopy(cfg),
                "converged": converged,
                "n_bo_iters": mlneb.iter,
                "n_evals": n_evals,
                "final_fmax": float(mlneb.max_abs_forces),
                "max_uncertainty": max_unc,
                "barrier_forward_eV": barrier_fwd,
                "barrier_backward_eV": barrier_bwd,
                "wall_time_s": wall_time,
                "time_per_eval_s": wall_time / max(n_evals, 1),
                "success": True,
            }
            print(f"\n  [OK] {label}")
            print(f"       iters={mlneb.iter}  evals={n_evals}  "
                  f"converged={converged}  fmax={mlneb.max_abs_forces:.4f}  "
                  f"wall={wall_time:.1f}s")

        except Exception as exc:
            wall_time = time.perf_counter() - t_wall_start
            print(f"\n  [FAIL] {label}: {exc}")
            results[label] = {
                "label": label,
                "acquisition": acq_name,
                "acquisition_kwargs": deepcopy(acq_kw),
                "config": deepcopy(cfg),
                "error": str(exc),
                "wall_time_s": wall_time,
                "success": False,
            }
        finally:
            os.chdir(original_dir)

    _write_comparison_csv(results, output_dir)
    _print_summary_table(results)
    return results


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------


def _write_comparison_csv(results: Dict[str, Any], output_dir: str) -> None:
    report = os.path.join(output_dir, "benchmark_comparison.csv")
    fields = [
        "Label",
        "Acquisition",
        "Acq kwargs",
        "Converged",
        "BO iters",
        "Real evals",
        "Final fmax (eV/A)",
        "Max uncertainty (eV)",
        "Barrier fwd (eV)",
        "Barrier bwd (eV)",
        "Wall time (s)",
        "Time / eval (s)",
        "Error",
    ]
    with open(report, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in results.values():
            if not r["success"]:
                writer.writerow({
                    "Label": r["label"],
                    "Acquisition": r["acquisition"],
                    "Acq kwargs": str(r.get("acquisition_kwargs", {})),
                    "Converged": "FAILED",
                    "Error": r.get("error", ""),
                    "Wall time (s)": f"{r['wall_time_s']:.1f}",
                })
            else:
                writer.writerow({
                    "Label": r["label"],
                    "Acquisition": r["acquisition"],
                    "Acq kwargs": str(r.get("acquisition_kwargs", {})),
                    "Converged": "Yes" if r["converged"] else "No",
                    "BO iters": r["n_bo_iters"],
                    "Real evals": r["n_evals"],
                    "Final fmax (eV/A)": f"{r['final_fmax']:.4f}",
                    "Max uncertainty (eV)": f"{r['max_uncertainty']:.4f}",
                    "Barrier fwd (eV)": f"{r['barrier_forward_eV']:.4f}",
                    "Barrier bwd (eV)": f"{r['barrier_backward_eV']:.4f}",
                    "Wall time (s)": f"{r['wall_time_s']:.1f}",
                    "Time / eval (s)": f"{r['time_per_eval_s']:.1f}",
                    "Error": "",
                })
    print(f"\n  Comparison CSV saved → {report}")


def _print_summary_table(results: Dict[str, Any]) -> None:
    sep = "-" * 90
    header = (
        f"{'Label':<30} {'Acq':<18} {'Conv':<6} "
        f"{'Evals':>6} {'Fmax':>8} {'Barr→':>8} {'Wall(s)':>8}"
    )
    print(f"\n{'='*90}")
    print("  BENCHMARK SUMMARY")
    print(f"{'='*90}")
    print(f"  {header}")
    print(f"  {sep}")
    for r in results.values():
        if not r["success"]:
            print(f"  {r['label']:<30} {r['acquisition']:<18} {'FAIL':<6} "
                  f"{'---':>6} {'---':>8} {'---':>8} {r['wall_time_s']:>8.1f}")
        else:
            conv = "YES" if r["converged"] else "no"
            print(
                f"  {r['label']:<30} {r['acquisition']:<18} {conv:<6} "
                f"{r['n_evals']:>6} {r['final_fmax']:>8.4f} "
                f"{r['barrier_forward_eV']:>8.4f} {r['wall_time_s']:>8.1f}"
            )
    print(f"{'='*90}\n")


# ---------------------------------------------------------------------------
# Pre-built acquisition config library
# ---------------------------------------------------------------------------

#: Ready-made configs covering all acquisition functions in acquisitions.py.
#: Pass a subset (or all) to :func:`run_benchmark`.
DEFAULT_CONFIGS: List[Dict[str, Any]] = [
    # ── Built-in uncertainty-gated rules ────────────────────────────────────
    {
        "acquisition": "uncertainty_then_ucb",
        "label": "Uncertainty then UCB",
    },
    {
        "acquisition": "uncertainty_parity",
        "label": "Uncertainty parity",
    },
    # ── UCB variants ────────────────────────────────────────────────────────
    {
        "acquisition": "ucb",
        "label": "UCB κ=1.0",
        "acquisition_kwargs": {"kappa": 1.0},
    },
    {
        "acquisition": "ucb",
        "label": "UCB κ=2.0",
        "acquisition_kwargs": {"kappa": 2.0},
    },
    {
        "acquisition": "ucb_squared",
        "label": "UCB² κ=0.5",
        "acquisition_kwargs": {"kappa": 0.5},
    },
    {
        "acquisition": "ucb_power",
        "label": "UCB^γ κ=1.0 γ=1.5",
        "acquisition_kwargs": {"kappa": 1.0, "gamma": 1.5},
    },
    {
        "acquisition": "gp_ucb",
        "label": "GP-UCB C=2.0",
        "acquisition_kwargs": {"C": 2.0},
    },
    # ── Composite / weighted ────────────────────────────────────────────────
    {
        "acquisition": "multi_objective",
        "label": "Multi-obj w=(0.5,0.2,0.3)",
        "acquisition_kwargs": {"w1": 0.5, "w2": 0.2, "w3": 0.3},
    },
    {
        "acquisition": "multiplicative",
        "label": "Multiplicative α=β=1 γ=0.5",
        "acquisition_kwargs": {"alpha_m": 1.0, "beta_m": 1.0, "gamma_m": 0.5},
    },
    {
        "acquisition": "position_weighted",
        "label": "Pos-weighted κ=1.0 barrier",
        "acquisition_kwargs": {"kappa": 1.0, "weight_type": "barrier"},
    },
    {
        "acquisition": "local_max",
        "label": "Local-max κ=1.0 win=2",
        "acquisition_kwargs": {"kappa": 1.0, "window": 2},
    },
    # ── Delta-learning targeted variants ───────────────────────────────────
    {
        "acquisition": "residual_then_ucb",
        "label": "Residual then UCB",
    },
    {
        "acquisition": "residual_risk_ucb",
        "label": "Residual-risk UCB κ=1.0 λ=1.0",
        "acquisition_kwargs": {"kappa": 1.0, "residual_weight": 1.0},
    },
    {
        "acquisition": "force_bottleneck_ucb",
        "label": "Force-bottleneck UCB κ=1.0 λ=1.0",
        "acquisition_kwargs": {"kappa": 1.0, "force_weight": 1.0},
    },
    {
        "acquisition": "ts_local_kg",
        "label": "TS-local KG τ=0.20 l=1.0",
        "acquisition_kwargs": {
            "ts_kg_temperature": 0.20,
            "ts_kg_lengthscale": 1.0,
            "ts_kg_noise": 1e-8,
        },
    },
    # ── Adaptive UCB ────────────────────────────────────────────────────────
    {
        "acquisition": "unc_adaptive_ucb",
        "label": "Adaptive-UCB g=0.45 s=1.0",
        "acquisition_kwargs": {
            "global_greed": 0.45,
            "sensitivity": 1.0,
            "window_size": 3,
        },
    },
    {
        "acquisition": "unc_adaptive_ucb",
        "label": "Adaptive-UCB g=0.35 s=1.5",
        "acquisition_kwargs": {
            "global_greed": 0.35,
            "sensitivity": 1.5,
            "window_size": 3,
        },
    },
    {
        "acquisition": "unc_adaptive_ucb",
        "label": "Adaptive-UCB g=0.60 s=0.5",
        "acquisition_kwargs": {
            "global_greed": 0.60,
            "sensitivity": 0.5,
            "window_size": 5,
        },
    },
]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # -----------------------------------------------------------------------
    # Configure your system here, then run:
    #   python optimize/benchmark_acquisitions.py
    # -----------------------------------------------------------------------

    # --- 1. Load structures -------------------------------------------------
    # from ase.io import read
    # initial_state = read("initial.traj")
    # final_state   = read("final.traj")

    # --- 2. Set up ASE calculator -------------------------------------------
    # Example: EMT toy calculator for quick testing
    # from ase.calculators.emt import EMT
    # calc = EMT()

    # Example: VASP
    # from ase.calculators.vasp import Vasp
    # calc = Vasp(xc="PBE", encut=400, kpts=(3, 3, 1), ibrion=-1, nsw=0,
    #             lwave=False, lcharg=False)

    # --- 3. Choose which acquisition functions to benchmark -----------------
    # Use DEFAULT_CONFIGS for all, or hand-pick:
    selected_configs = [
        DEFAULT_CONFIGS[0],   # uncertainty_then_ucb baseline
        DEFAULT_CONFIGS[2],   # UCB κ=1.0
        DEFAULT_CONFIGS[6],   # GP-UCB
        DEFAULT_CONFIGS[15],  # Adaptive-UCB g=0.45
    ]

    # --- 4. Run benchmark ---------------------------------------------------
    print("=" * 70)
    print("ML-NEB Acquisition Function Benchmark")
    print("=" * 70)
    print("IMPORTANT: fill in initial_state, final_state, and calc above!")
    print("=" * 70)

    # Uncomment below when ready:
    # results = run_benchmark(
    #     initial_state=initial_state,
    #     final_state=final_state,
    #     ase_calculator=calc,
    #     acquisition_configs=selected_configs,
    #     n_images=9,
    #     fmax=0.05,
    #     unc_convergence=0.05,
    #     steps=60,
    #     output_dir="benchmark_results",
    # )
