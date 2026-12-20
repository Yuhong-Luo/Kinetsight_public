"""Active-learning helpers for TSASE solid-state NEB.

The functions here deliberately call TSASE's ``neb.ssneb`` instead of ASE's
``ase.mep.NEB``.  They are the control-plane pieces needed to combine a
cell-aware GP surrogate with the public Henkelman-group TSASE SSNEB
implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from ase import io
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io.trajectory import Trajectory

try:
    from .ssneb_gp import (
        CellAwareGPSurrogateCalculator,
        to_tsase_lower_triangular,
        train_cell_aware_gp,
        tsase_lower_triangular_fixstrain,
    )
except ImportError:  # pragma: no cover - direct file import in lightweight tests
    import importlib.util
    import sys
    from pathlib import Path

    _ssneb_gp_path = Path(__file__).with_name("ssneb_gp.py")
    _spec = importlib.util.spec_from_file_location(
        "ssneb_gp_direct", _ssneb_gp_path
    )
    _ssneb_gp = importlib.util.module_from_spec(_spec)
    assert _spec is not None and _spec.loader is not None
    sys.modules[_spec.name] = _ssneb_gp
    _spec.loader.exec_module(_ssneb_gp)
    CellAwareGPSurrogateCalculator = _ssneb_gp.CellAwareGPSurrogateCalculator
    to_tsase_lower_triangular = _ssneb_gp.to_tsase_lower_triangular
    train_cell_aware_gp = _ssneb_gp.train_cell_aware_gp
    tsase_lower_triangular_fixstrain = _ssneb_gp.tsase_lower_triangular_fixstrain


def _load_tsase_neb():
    try:
        from tsase import neb  # type: ignore
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
        raise ModuleNotFoundError(
            "TSASE is required for SSNEB. Install it from "
            "https://theory.cm.utexas.edu/tsase/ and put it on PYTHONPATH."
        ) from exc
    return neb


def build_tsase_ssneb_band(
    initial,
    final,
    surrogate_calc,
    *,
    tsase_neb=None,
    n_images: int = 7,
    k: float = 5.0,
    tangent: str = "new",
    method: str = "normal",
    onlyci: bool = False,
    weight: float = 1.0,
    external_stress: Optional[np.ndarray] = None,
    fixstrain: Optional[np.ndarray] = None,
    parallel: bool = False,
    ss: bool = True,
):
    """Construct a TSASE ``ssneb`` band using a GP surrogate calculator."""
    neb = _load_tsase_neb() if tsase_neb is None else tsase_neb
    p1 = to_tsase_lower_triangular(initial)
    p2 = to_tsase_lower_triangular(final)
    p1.calc = surrogate_calc
    p2.calc = surrogate_calc
    express = (
        np.zeros((3, 3), dtype=float)
        if external_stress is None
        else np.asarray(external_stress, dtype=float).reshape(3, 3)
    )
    strain_mask = (
        tsase_lower_triangular_fixstrain()
        if fixstrain is None
        else np.asarray(fixstrain, dtype=float).reshape(3, 3)
    )
    band = neb.ssneb(
        p1,
        p2,
        numImages=int(n_images),
        k=float(k),
        tangent=tangent,
        method=method,
        onlyci=bool(onlyci),
        weight=float(weight),
        parallel=bool(parallel),
        ss=bool(ss),
        express=express,
        fixstrain=strain_mask,
    )
    for image in getattr(band, "path", []):
        image.calc = surrogate_calc
    return band


def relax_tsase_ssneb_band(
    band,
    *,
    tsase_neb=None,
    force_converged: float = 0.01,
    max_iterations: int = 300,
    maxmove: float = 0.1,
    dtmax: float = 0.1,
    dt: float = 0.1,
    trajectory: str = "ssneb_surrogate_path.traj",
):
    """Run TSASE ``fire_ssneb`` on an existing band."""
    neb = _load_tsase_neb() if tsase_neb is None else tsase_neb
    opt = neb.fire_ssneb(
        band,
        maxmove=float(maxmove),
        dtmax=float(dtmax),
        dt=float(dt),
        trajectory=trajectory,
    )
    if _uses_tsase_minimizer(opt):
        _safe_minimize_tsase_ssneb(
            opt,
            force_converged=float(force_converged),
            max_iterations=int(max_iterations),
            trajectory=trajectory,
        )
        return opt
    opt.minimize(
        forceConverged=float(force_converged),
        maxIterations=int(max_iterations),
    )
    return opt


def _uses_tsase_minimizer(opt) -> bool:
    """Return True for the real TSASE minimizer, not lightweight test fakes."""
    return hasattr(opt, "step") and opt.__class__.__module__.startswith("tsase.")


def _safe_minimize_tsase_ssneb(
    opt,
    *,
    force_converged: float,
    max_iterations: int,
    trajectory: Optional[str],
) -> None:
    """Minimize TSASE SSNEB while avoiding a trajectory bug in TSASE.

    Some TSASE releases write ``traj.write(image)`` even when the local
    ``traj`` variable was not created in ``minimizer_ssneb.minimize``.  This
    local loop mirrors the public minimizer control flow but owns the trajectory
    object explicitly.
    """
    band = opt.band
    is_writer = (not getattr(band, "parallel", False)) or (
        getattr(band, "parallel", False) and getattr(band, "rank", 0) == 0
    )
    traj = Trajectory(trajectory, "w") if is_writer and trajectory else None
    feout = open("fe.out", "a") if is_writer else None
    try:
        if is_writer:
            print("Iteration       Total Force       Perp Force        MaxU       MaxI    Stress on CI    ")
            print("---------------------------------------------------------------------------------------")
            assert feout is not None
            feout.write("Iteration       Total Force       Perp Force        MaxU       MaxI    Stress on CI     \n")
            feout.write("------------------------------------------------------------  \n")

        fmax = np.inf
        iterations = 0
        while fmax > force_converged and iterations < max_iterations:
            with np.errstate(under="ignore"):
                opt.step()
            fmax = 0.0
            fperp_max = 0.0
            for i in range(1, band.numImages - 1):
                image = band.path[i]
                fi = float(np.linalg.norm(np.asarray(image.totalf, dtype=float)))
                fpi = float(np.linalg.norm(np.asarray(image.fPerp, dtype=float)))
                fmax = max(fmax, fi)
                fperp_max = max(fperp_max, fpi)
                if is_writer:
                    io.write(f"{i}.CON", image, format="vasp")

            max_i = int(band.Umaxi)
            stress_ci = float(np.linalg.norm(np.asarray(band.path[max_i].st, dtype=float)))
            output = (
                f"{iterations + 1}     {fmax}     {fperp_max}     "
                f"{band.Umax - band.path[0].u}     {band.Umaxi}     "
                f"{stress_ci}    {opt.dt}"
            )
            if is_writer:
                print("-------------------------SSNEB------------------------------")
                print(output)
                assert feout is not None
                feout.write(output + "\n")
                if traj is not None:
                    for image in band.path:
                        traj.write(image)
            iterations += 1
    finally:
        if traj is not None:
            traj.close()
        if feout is not None:
            feout.close()


def _image_uncertainty(image) -> float:
    calc = getattr(image, "calc", None)
    results = getattr(calc, "results", {}) or {}
    if "uncertainty" not in results:
        try:
            image.get_potential_energy()
        except Exception:
            return 0.0
        results = getattr(getattr(image, "calc", None), "results", {}) or {}
    return float(results.get("uncertainty", 0.0))


def select_ssneb_candidate(
    band,
    *,
    acquisition: str = "max_uncertainty",
) -> tuple[int, object]:
    """Pick the next true-evaluation image from a TSASE band."""
    path = list(getattr(band, "path", []))
    if len(path) <= 2:
        raise ValueError("TSASE band must contain at least one interior image")
    acq = acquisition.lower().replace("-", "_")
    candidates = []
    for idx, image in enumerate(path[1:-1], start=1):
        unc = _image_uncertainty(image)
        energy = float(image.get_potential_energy())
        if acq == "max_uncertainty":
            score = unc
        elif acq in ("energy_plus_uncertainty", "ucb"):
            score = energy + unc
        else:
            raise ValueError(
                "acquisition must be 'max_uncertainty' or "
                "'energy_plus_uncertainty'"
            )
        candidates.append((score, idx, image))
    _, idx, image = max(candidates, key=lambda item: item[0])
    return idx, image


def evaluate_ssneb_image(image, true_calculator):
    """Evaluate one SSNEB image with a true calculator and cache E/F/stress."""
    if true_calculator is None:
        raise ValueError("A true calculator is required to evaluate an SSNEB image")
    atoms = image.copy()
    atoms.calc = true_calculator
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    stress = np.asarray(atoms.get_stress(), dtype=float)
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=energy,
        forces=forces,
        stress=stress,
    )
    return atoms


@dataclass
class TSASESSNEBIterationResult:
    band: object
    candidate_index: int
    evaluated_image: object
    training_images: list
    gp_fit: object


@dataclass
class TSASESSNEBActiveLearner:
    """One-step active-learning loop for TSASE SSNEB.

    This class is intentionally small.  Repeated calls to
    :meth:`run_iteration` implement the loop:

    ``train cell-aware GP -> TSASE SSNEB on surrogate -> true evaluate image``.
    """

    initial: object
    final: object
    true_calculator: object = None
    training_images: Optional[Sequence] = None
    true_calculator_factory: Optional[Callable[[], object]] = None
    n_images: int = 7
    cell_scale: float = 1.0
    force_converged: float = 0.01
    max_iterations: int = 300
    acquisition: str = "max_uncertainty"
    method: str = "ci"
    weight: float = 1.0
    external_stress: Optional[np.ndarray] = None
    fixstrain: Optional[np.ndarray] = None
    tsase_neb: object = None
    gp_kwargs: Optional[dict] = None
    surrogate_trajectory: str = "ssneb_surrogate_path.traj"

    def run_iteration(self) -> TSASESSNEBIterationResult:
        if self.training_images is None:
            raise ValueError("training_images are required for SSNEB active learning")
        fixstrain = (
            tsase_lower_triangular_fixstrain()
            if self.fixstrain is None
            else np.asarray(self.fixstrain, dtype=float).reshape(3, 3)
        )
        gp_fit = train_cell_aware_gp(
            list(self.training_images),
            include_cell=True,
            cell_scale=self.cell_scale,
            external_stress=self.external_stress,
            fixstrain=fixstrain,
            optimize_hyperparameters=False,
            gp_kwargs=self.gp_kwargs,
        )
        surrogate = gp_fit.make_calculator(
            force_mode="auto",
            external_stress=self.external_stress,
            fixstrain=fixstrain,
        )
        band = build_tsase_ssneb_band(
            self.initial,
            self.final,
            surrogate,
            tsase_neb=self.tsase_neb,
            n_images=self.n_images,
            method=self.method,
            weight=self.weight,
            external_stress=self.external_stress,
            fixstrain=fixstrain,
            ss=True,
        )
        relax_tsase_ssneb_band(
            band,
            tsase_neb=self.tsase_neb,
            force_converged=self.force_converged,
            max_iterations=self.max_iterations,
            trajectory=self.surrogate_trajectory,
        )
        candidate_index, candidate = select_ssneb_candidate(
            band, acquisition=self.acquisition
        )
        true_calculator = (
            self.true_calculator_factory()
            if self.true_calculator_factory is not None
            else self.true_calculator
        )
        evaluated = evaluate_ssneb_image(candidate, true_calculator)
        new_training = list(self.training_images) + [evaluated]
        self.training_images = new_training
        return TSASESSNEBIterationResult(
            band=band,
            candidate_index=candidate_index,
            evaluated_image=evaluated,
            training_images=new_training,
            gp_fit=gp_fit,
        )


__all__ = [
    "TSASESSNEBActiveLearner",
    "TSASESSNEBIterationResult",
    "build_tsase_ssneb_band",
    "evaluate_ssneb_image",
    "relax_tsase_ssneb_band",
    "select_ssneb_candidate",
]
