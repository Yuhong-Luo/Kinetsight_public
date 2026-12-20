"""Local MLP + charge-quadratic + GP delta relaxation at fixed potential."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable, Sequence

import numpy as np
from ase.geometry import find_mic
from scipy.optimize import minimize

from .gp_coordinates import free_dofs
from .constant_potential import (
    ASECalculatorConstantPotentialBaseline,
    ConstantPotentialBaselinePrediction,
    ConstantPotentialGPSurrogate,
    ConstantPotentialSample,
    LocalChargeQuadraticModel,
    PotentialReference,
)


def audit_charge_ladder(
    samples: Sequence[ConstantPotentialSample],
    mu_tolerance: float = 0.3,
) -> LocalChargeQuadraticModel:
    """Accept only canonical, convex, fixed-geometry charge-response labels."""
    if len(samples) < 3:
        raise ValueError("three charge-ladder points are required")
    ordered = sorted(samples, key=lambda sample: sample.electron_number)
    positions = ordered[0].atoms.get_positions()
    if any(not np.allclose(item.atoms.get_positions(), positions, atol=1e-6, rtol=0)
           for item in ordered):
        raise ValueError("charge ladder must keep the geometry fixed")
    ne = np.asarray([item.electron_number for item in ordered])
    energies = np.asarray([item.energy for item in ordered])
    mu = np.asarray([item.mu_e_observation for item in ordered])
    if np.min(np.diff(ne)) < 1e-3:
        raise ValueError("charge-ladder electron numbers are not distinct")
    secants = np.diff(energies) / np.diff(ne)
    if np.max(np.abs(secants - 0.5 * (mu[:-1] + mu[1:]))) > mu_tolerance:
        raise ValueError("energy convention is not canonical for this VASP binary")
    model = LocalChargeQuadraticModel.fit(
        ne, energies, reference_ne=float(ne[len(ne) // 2]), chemical_potentials=mu
    )
    if not model.is_convex:
        raise ValueError("charge ladder has non-positive capacitance or a branch switch")
    if np.max(np.abs(np.array([model.mu(value) for value in ne]) - mu)) > mu_tolerance:
        raise ValueError("charge ladder is not one smooth quadratic branch")
    return model


class QuadraticMLPBaseline:
    """MACE geometry prior and measured convex charge response at the seed geometry."""

    def __init__(self, mlp_calculator, reference_atoms, charge_model):
        self.mlp = ASECalculatorConstantPotentialBaseline(mlp_calculator, reference_atoms)
        self.charge_model = charge_model
        self.reference_mlp_energy = self.mlp.evaluate(
            reference_atoms, charge_model.reference_ne
        ).energy

    def evaluate(self, atoms, electron_number) -> ConstantPotentialBaselinePrediction:
        mlp = self.mlp.evaluate(atoms, electron_number)
        return ConstantPotentialBaselinePrediction(
            energy=mlp.energy - self.reference_mlp_energy
            + self.charge_model.energy(electron_number),
            forces=mlp.forces,
            mu_e=self.charge_model.mu(electron_number),
        )


@dataclass(frozen=True)
class CPDeltaConfig:
    target_mu: float
    force_tolerance: float = 0.05
    voltage_tolerance: float = 0.02
    initial_charge_step: float = 0.25
    max_delta_ne: float = 0.25
    geometry_trust_radius: float = 0.06
    uncertainty_tolerance: float = 0.08
    force_uncertainty_tolerance: float = 0.12
    residual_energy_scale: float = 0.05  # eV, GP prior amplitude independent of seed residuals
    max_training_samples: int = 12
    max_true_points: int = 80
    gp_maxiter: int = 15
    min_geometry_step: float = 1e-3
    energy_acceptance_tol: float = 1e-4
    seed_charge_jump_limit: float | None = None  # e; None keeps the original controller


@dataclass
class CPDeltaResult:
    best: ConstantPotentialSample
    converged: bool
    vasp_calls: int
    history: list[dict] = field(default_factory=list)


def _free_fmax(sample: ConstantPotentialSample, free_indices: np.ndarray) -> float:
    forces = np.zeros(sample.forces.size)
    forces[free_indices] = sample.forces.reshape(-1)[free_indices]
    return float(np.linalg.norm(forces.reshape(-1, 3), axis=1).max(initial=0.0))


def seed_image(atoms, seed):
    """Local Cartesian chart for a fixed-cell relaxation, not a diffusion trajectory."""
    if not np.any(atoms.pbc):
        return atoms
    delta = atoms.positions - seed.positions
    mic, _ = find_mic(delta, seed.cell, seed.pbc)
    if np.allclose(mic, delta, atol=1e-10, rtol=0):
        return atoms
    aligned = atoms.copy()
    aligned.set_positions(seed.positions + mic, apply_constraint=False)
    return aligned


class CPDeltaRelaxer:
    """One true `(R,N)` point per iteration, with a local delta GP proposal."""

    def __init__(
        self,
        evaluate: Callable,
        mlp_calculator,
        config: CPDeltaConfig,
        reference: PotentialReference | None = None,
        on_sample: Callable[[ConstantPotentialSample], None] | None = None,
        prior_samples: Sequence[ConstantPotentialSample] = (),
        checkpoint: dict | None = None,
        save_checkpoint: Callable[[dict], None] | None = None,
    ):
        self.evaluate = evaluate
        self.mlp_calculator = mlp_calculator
        self.config = config
        self.reference = reference or PotentialReference(kind="VACUUM")
        self.on_sample = on_sample
        self.samples = []
        for sample in prior_samples:
            self.samples.append(self._in_seed_image(sample))
        self.proposal_filters = Counter()
        self.checkpoint = checkpoint
        self.save_checkpoint = save_checkpoint
        self.history: list[dict] = []

    @property
    def target_voltage(self) -> float:
        return self.reference.voltage_from_mu(self.config.target_mu)

    def _in_seed_image(self, sample):
        if not self.samples:
            return sample
        atoms = seed_image(sample.atoms, self.samples[0].atoms)
        return sample if atoms is sample.atoms else replace(sample, atoms=atoms)

    def _evaluate(self, atoms, ne, reason) -> ConstantPotentialSample:
        atoms = atoms.copy()
        atoms.info["cp_step"] = {"reason": reason, "filters": dict(self.proposal_filters)}
        item = self._in_seed_image(self.evaluate(atoms, float(ne)))
        if item.reference != self.reference:
            raise ValueError("real sample uses a different potential reference")
        self.samples.append(item)
        self.history.append({
            "reason": reason,
            "nelect": item.electron_number,
            "voltage_error": item.voltage - self.target_voltage,
            "fmax": _free_fmax(item, free_dofs(item.atoms)),
            "energy": item.energy,
        })
        if self.on_sample is not None:
            self.on_sample(item)
        return item

    def _converged(self, sample, indices) -> bool:
        return (
            _free_fmax(sample, indices) <= self.config.force_tolerance
            and abs(sample.voltage - self.target_voltage) <= self.config.voltage_tolerance
        )

    def _fit(self, baseline, indices):
        ladder = self.samples[:3]
        tail = self.samples[3:]
        budget = max(0, self.config.max_training_samples - len(ladder))
        training = ladder + (tail[-budget:] if budget else [])
        return ConstantPotentialGPSurrogate.from_samples(
            training,
            active_dof_indices=indices,
            baseline=baseline,
            reference_atoms=ladder[0].atoms,
            optimize_hyperparameters=False,
            scale_data=True,
            feature_std_floor=0.08,
            target_scale=self.config.residual_energy_scale,
            regularization=1e-4,
            compute_lml=False,
        )

    def _prediction_filter(self, surrogate, x):
        pred = surrogate.predict_vector(x)
        if pred.uncertainty > self.config.uncertainty_tolerance:
            return "energy_sigma"
        if surrogate.dudne(x) >= 0.0:
            return "charge_curvature"
        if not (pred.force_std_max <= self.config.force_uncertainty_tolerance):
            return "force_sigma"
        return None

    def _proposal(self, current, surrogate, indices, radius):
        self.proposal_filters.clear()
        x0 = np.r_[current.atoms.positions.reshape(-1)[indices], current.electron_number]
        bounds = [(v - radius, v + radius) for v in x0[:-1]]
        bounds.append((x0[-1] - self.config.max_delta_ne,
                       x0[-1] + self.config.max_delta_ne))
        nref = self.samples[0].electron_number
        points = [x0.copy()]

        def objective(x):
            pred = surrogate.predict_vector(x, uncertainty=False)
            energy = pred.energy - self.config.target_mu * (x[-1] - nref)
            gradient = np.r_[-pred.forces, pred.mu_e - self.config.target_mu]
            return energy, gradient

        def record(x):
            points.append(np.asarray(x, dtype=float).copy())

        result = minimize(
            objective, x0, jac=True, method="L-BFGS-B", bounds=bounds,
            callback=record, options={"maxiter": self.config.gp_maxiter, "maxls": 10},
        )
        if not np.array_equal(result.x, points[-1]) or len(points) == 1:
            points.append(result.x)
        initial_loss = objective(x0)[0]
        choices = []
        for x in points[1:]:
            delta = x[:-1] - x0[:-1]
            if np.max(np.abs(delta), initial=0.0) < self.config.min_geometry_step:
                self.proposal_filters["small_step"] += 1
                continue
            blocked = self._prediction_filter(surrogate, x)
            if blocked:
                self.proposal_filters[blocked] += 1
                continue
            loss = objective(x)[0]
            if loss < initial_loss - 1e-6:
                choices.append((loss, x))
            else:
                self.proposal_filters["no_descent"] += 1
        if not choices:
            return None
        x = min(choices, key=lambda pair: pair[0])[1]
        atoms = current.atoms.copy()
        positions = atoms.positions.reshape(-1).copy()
        positions[indices] = x[:-1]
        atoms.set_positions(positions.reshape(-1, 3))
        return atoms, float(x[-1]), "gp_joint"

    def _force_fallback(self, current, indices, radius):
        atoms = current.atoms.copy()
        step = np.zeros(atoms.positions.size)
        forces = current.forces.reshape(-1)[indices]
        force_max = np.max(np.abs(forces), initial=0.0)
        if force_max < 1e-12:
            return None
        step[indices] = min(radius, 0.015) * forces / force_max
        atoms.set_positions(atoms.positions + step.reshape(-1, 3))
        return atoms, current.electron_number, "true_force_fallback"

    def prepare_charge_ladder(self, initial_atoms, initial_nelect: float) -> LocalChargeQuadraticModel:
        if self.config.max_true_points < 3:
            raise ValueError("budget must cover the three-point charge ladder")
        step = self.config.initial_charge_step
        ladder_ne = [initial_nelect - step, initial_nelect, initial_nelect + step]
        for ne in ladder_ne[len(self.samples):]:
            self._evaluate(initial_atoms, ne, "charge_ladder")
        return audit_charge_ladder(self.samples[:3])

    def _seed_nelect(self, current, curvature):
        """Predict the initial fixed-geometry root, then correct against measured mu."""
        target = self.config.target_mu
        n, mu = current.electron_number, current.mu_e_observation
        limit = self.config.seed_charge_jump_limit
        if limit is None or not np.isfinite(limit) or limit <= 0:
            raise ValueError("seed_charge_jump_limit must be finite and positive")
        others = [s for s in self.samples if abs(s.electron_number - n) > 1e-6]
        across = [s for s in others if (s.mu_e_observation - target) * (mu - target) < 0]
        if across or len(self.samples) > 3:
            other = min(across or others, key=lambda s: abs(s.electron_number - n))
            slope = (other.mu_e_observation - mu) / (other.electron_number - n)
            if slope > 0:
                curvature = slope
            else:
                limit = min(limit, self.config.max_delta_ne)
        return n + float(np.clip((target - mu) / curvature, -limit, limit))

    def observe(self, state, i, indices):
        """Apply a measured frame to the trust-region state, also used for replay."""
        cfg = self.config
        trial = self.samples[i]
        current = self.samples[state["accepted"]]
        if abs(trial.voltage - self.target_voltage) > cfg.voltage_tolerance:
            state["pending"] = i
        else:
            state["pending"] = None
            delta_omega = (trial.energy - current.energy
                           - cfg.target_mu * (trial.electron_number - current.electron_number))
            if (abs(current.voltage - self.target_voltage) > cfg.voltage_tolerance
                    or self._converged(trial, indices)
                    or delta_omega < -cfg.energy_acceptance_tol
                    or _free_fmax(trial, indices) < _free_fmax(current, indices) - 1e-3):
                state.update(accepted=i, rejects=0, radius=cfg.geometry_trust_radius)
            else:
                state["rejects"] += 1
                state["radius"] *= 0.5
        state["count"] = i + 1

    def run(self, initial_atoms, initial_nelect: float) -> CPDeltaResult:
        cfg = self.config
        indices = free_dofs(initial_atoms)
        if indices.size == 0:
            raise ValueError("no free atomic coordinates")
        charge_model = self.prepare_charge_ladder(initial_atoms, initial_nelect)
        baseline = QuadraticMLPBaseline(self.mlp_calculator, initial_atoms, charge_model)
        def voltage_error(i):
            return abs(self.samples[i].voltage - self.target_voltage)

        def rank(i):
            fmax = _free_fmax(self.samples[i], indices)
            err = voltage_error(i)
            return (0, fmax, err) if err <= cfg.voltage_tolerance else (1, err, fmax)

        seed = min(range(3), key=rank)
        state = dict(count=3, accepted=seed, pending=None, radius=cfg.geometry_trust_radius,
                     rejects=0) if self.checkpoint is None else self.checkpoint.copy()
        if not 3 <= state["count"] <= len(self.samples):
            raise ValueError("checkpoint does not match trajectory length")

        # Replay any completed label written after the last atomic checkpoint.
        for i in range(state["count"], len(self.samples)):
            self.observe(state, i, indices)
        while True:
            if self.save_checkpoint:
                self.save_checkpoint(state.copy())
            best = self.samples[min(range(len(self.samples)), key=rank)]
            if self._converged(best, indices) or len(self.samples) >= cfg.max_true_points:
                break
            i = state["pending"] if state["pending"] is not None else state["accepted"]
            current = self.samples[i]
            self.proposal_filters.clear()
            if voltage_error(i) > cfg.voltage_tolerance:
                # Before the first accepted on-voltage point all observations share the seed geometry.
                if cfg.seed_charge_jump_limit is not None and voltage_error(state["accepted"]) > cfg.voltage_tolerance:
                    ne = self._seed_nelect(current, charge_model.curvature)
                else:
                    step = (cfg.target_mu - current.mu_e_observation) / charge_model.curvature
                    ne = current.electron_number + float(np.clip(step, -cfg.max_delta_ne, cfg.max_delta_ne))
                if abs(ne - current.electron_number) < 1e-5:
                    break
                candidate = current.atoms.copy(), ne, "charge_correction"
                candidate[0].info.pop("cp_force_forecast", None)
            else:
                surrogate = self._fit(baseline, indices)
                radius = state["radius"]
                if state["rejects"] >= 2:
                    self.proposal_filters["reject_limit"] += 1
                candidate = (self._proposal(current, surrogate, indices, radius)
                             if state["rejects"] < 2 else None)
                while True:
                    if candidate is None:
                        candidate = self._force_fallback(current, indices, radius)
                    if candidate is None or not any(
                        abs(s.electron_number - candidate[1]) < 1e-4 and
                        np.max(np.abs(s.atoms.positions - candidate[0].positions)) < 1e-4
                        for s in self.samples
                    ):
                        break
                    radius *= 0.5
                    self.proposal_filters["duplicate"] += 1
                    candidate = None
                    if radius < cfg.min_geometry_step:
                        break
                if candidate is None:
                    break
                atoms, ne, _ = candidate
                x = np.r_[atoms.positions.reshape(-1)[indices], ne]
                pred = surrogate.predict_vector(x)
                atoms.info["cp_force_forecast"] = {
                    "forces": pred.forces.tolist(), "sigma_max": pred.force_std_max,
                    "active_dofs": indices.tolist(),
                }
            self._evaluate(*candidate)
            self.observe(state, len(self.samples) - 1, indices)
        return CPDeltaResult(best, self._converged(best, indices), len(self.samples), self.history)
