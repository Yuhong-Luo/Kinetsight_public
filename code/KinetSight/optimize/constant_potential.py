"""Thermodynamically constrained GP utilities for constant-potential runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import os
from pathlib import Path
import re
import shlex
import shutil
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

try:
    from scipy.optimize import minimize
except Exception:  # pragma: no cover
    minimize = None  # type: ignore

from ..regression import GaussianProcess
from .gp_coordinates import (
    atoms_from_gp_vector,
    flatten_positions,
    max_force_norm,
)
from .vasp_inputs import update_incar_tag_text


@dataclass(frozen=True)
class PotentialReference:
    """Voltage reference used consistently across a constant-potential run."""

    kind: str = "SHE"
    pH: float = 0.0
    vacuum_vs_she: float = 4.44
    rhe_slope: float = 0.059159

    def normalized_kind(self) -> str:
        kind = str(self.kind).upper()
        if kind not in {"SHE", "RHE", "VACUUM"}:
            raise ValueError("reference kind must be 'SHE', 'RHE', or 'VACUUM'")
        return kind

    def to_she(self, voltage: float) -> float:
        """Convert a voltage in this reference to V vs SHE."""

        kind = self.normalized_kind()
        voltage = float(voltage)
        if kind == "SHE":
            return voltage
        if kind == "RHE":
            return voltage - float(self.rhe_slope) * float(self.pH)
        return voltage - float(self.vacuum_vs_she)

    def mu_target(self, voltage: float) -> float:
        """Return electron chemical potential in eV for a target voltage."""

        return -(self.to_she(voltage) + float(self.vacuum_vs_she))

    def voltage_from_mu(self, mu_e: float) -> float:
        """Convert an electron chemical potential in eV to this reference."""

        u_she = -float(mu_e) - float(self.vacuum_vs_she)
        kind = self.normalized_kind()
        if kind == "SHE":
            return u_she
        if kind == "RHE":
            return u_she + float(self.rhe_slope) * float(self.pH)
        return u_she + float(self.vacuum_vs_she)


@dataclass
class ConstantPotentialSample:
    """One real single-point calculation in the extended ``(R, N_e)`` space."""

    atoms: Any
    electron_number: float
    energy: float
    forces: np.ndarray
    voltage: float
    reference: PotentialReference = field(default_factory=PotentialReference)
    metadata: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        forces = np.asarray(self.forces, dtype=float)
        n_atoms = len(self.atoms)
        if forces.shape != (n_atoms, 3):
            raise ValueError(
                f"forces shape must be ({n_atoms}, 3), got {forces.shape}"
            )
        self.forces = forces
        self.electron_number = float(self.electron_number)
        self.energy = float(self.energy)
        self.voltage = float(self.voltage)

    @property
    def mu_e_observation(self) -> float:
        """Observed ``dE/dN_e`` inferred from the measured voltage."""

        return self.reference.mu_target(self.voltage)


@dataclass
class ArrayAtoms:
    """Small ASE-like position container used when ASE is not required."""

    positions: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float).reshape(-1, 3)

    def __len__(self) -> int:
        return int(self.positions.shape[0])

    def copy(self) -> "ArrayAtoms":
        return ArrayAtoms(self.positions.copy(), dict(self.info))

    def get_positions(self) -> np.ndarray:
        return self.positions.copy()

    def set_positions(self, positions: Sequence[Sequence[float]]) -> None:
        self.positions = np.asarray(positions, dtype=float).reshape(-1, 3)


@dataclass
class ConstantPotentialBaselinePrediction:
    """Deterministic baseline energy/force contribution for delta-learning."""

    energy: float
    forces: np.ndarray
    mu_e: float = 0.0
    metadata: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        self.energy = float(self.energy)
        self.forces = np.asarray(self.forces, dtype=float).reshape(-1, 3)
        self.mu_e = float(self.mu_e)


class ASECalculatorConstantPotentialBaseline:
    """Use an ASE calculator as the deterministic ``E_MLP(R)`` baseline.

    The baseline is independent of ``N_e`` by default, so the GP still learns
    the constant-potential charge response through the residual energy surface.
    A template ASE Atoms object can be supplied when training samples only carry
    positions, as is the case for compact VASP trajectory records.
    """

    def __init__(
        self,
        calculator: Any,
        template_atoms: Optional[Any] = None,
    ):
        self.calculator = calculator
        self.template_atoms = template_atoms
        self._cache: dict[tuple[float, ...], ConstantPotentialBaselinePrediction] = {}

    def _atoms_for_evaluation(self, atoms: Any) -> Any:
        if self.template_atoms is None:
            work_atoms = atoms.copy()
        else:
            work_atoms = self.template_atoms.copy()
            work_atoms.set_positions(np.asarray(atoms.get_positions(), dtype=float))
        return work_atoms

    def evaluate(
        self,
        atoms: Any,
        electron_number: float,
    ) -> ConstantPotentialBaselinePrediction:
        positions = np.asarray(atoms.get_positions(), dtype=float).reshape(-1)
        key = tuple(np.round(positions, 10).tolist()) + (round(float(electron_number), 10),)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        work_atoms = self._atoms_for_evaluation(atoms)
        work_atoms.calc = self.calculator
        prediction = ConstantPotentialBaselinePrediction(
            energy=float(work_atoms.get_potential_energy()),
            forces=np.asarray(work_atoms.get_forces(), dtype=float),
            mu_e=0.0,
        )
        self._cache[key] = prediction
        return prediction


@dataclass
class VaspConstantPotentialRecord:
    """Parsed VASPsol++ constant-potential diagnostics for one ionic record."""

    energy: float
    efermi: float
    efermi_ref: float
    electron_number: float
    suggested_electron_number: Optional[float] = None
    capacitance: Optional[float] = None
    positions: Optional[np.ndarray] = None
    forces: Optional[np.ndarray] = None
    active_dof_mask: Optional[np.ndarray] = None
    energy_sigma0: Optional[float] = None
    q_sol: Optional[float] = None
    q_mu: Optional[float] = None
    source: Optional[str] = None

    @property
    def voltage_error(self) -> float:
        """Return ``U - U_target`` from VASP's Fermi-level error."""

        return -(float(self.efermi) - float(self.efermi_ref))

    @property
    def max_force(self) -> float:
        if self.forces is None:
            return 0.0
        forces = np.asarray(self.forces, dtype=float).reshape(-1, 3)
        if self.active_dof_mask is not None:
            mask = np.asarray(self.active_dof_mask, dtype=bool)
            if mask.shape == forces.shape and np.any(mask):
                forces = np.where(mask, forces, 0.0)
            elif mask.shape != forces.shape:
                raise ValueError(
                    "active_dof_mask shape must match forces shape, "
                    f"got {mask.shape} and {forces.shape}"
                )
        return max_force_norm(forces)

    @property
    def raw_max_force(self) -> float:
        """Return the maximum force norm over all atoms, including fixed atoms."""

        if self.forces is None:
            return 0.0
        return max_force_norm(self.forces)

    def to_sample(
        self,
        reference: Optional[PotentialReference] = None,
        atoms: Optional[Any] = None,
        voltage: Optional[float] = None,
    ) -> ConstantPotentialSample:
        """Convert a parsed record into a training sample."""

        if self.forces is None:
            raise ValueError("record does not contain forces")
        if atoms is None:
            if self.positions is None:
                raise ValueError("record does not contain positions")
            atoms = ArrayAtoms(self.positions)
        ref = reference or PotentialReference(kind="VACUUM")
        voltage_value = (
            ref.voltage_from_mu(float(self.efermi))
            if voltage is None else float(voltage)
        )
        return ConstantPotentialSample(
            atoms=atoms,
            electron_number=float(self.electron_number),
            energy=float(self.energy),
            forces=np.asarray(self.forces, dtype=float),
            voltage=voltage_value,
            reference=ref,
            metadata={
                "efermi": self.efermi,
                "efermi_ref": self.efermi_ref,
                "voltage_error": self.voltage_error,
                "suggested_electron_number": self.suggested_electron_number,
                "capacitance": self.capacitance,
                "source": self.source,
            },
        )


@dataclass(frozen=True)
class PhysicalConstraintConfig:
    """Numerical thresholds for constant-potential physical constraints."""

    voltage_tolerance: float = 0.05
    force_tolerance: float = 0.05
    uncertainty_tolerance: float = 0.05
    min_capacitance: float = 1e-8
    max_capacitance: Optional[float] = None
    require_positive_capacitance: bool = True
    max_delta_ne: float = 0.25
    ne_bounds: Optional[tuple[float, float]] = None
    max_geometry_step: Optional[float] = 0.25
    max_training_distance: Optional[float] = None
    min_voltage_span_for_capacitance: float = 1e-4
    min_ne_span_for_capacitance: float = 1e-4

    def __post_init__(self) -> None:
        for name in (
            "voltage_tolerance",
            "force_tolerance",
            "uncertainty_tolerance",
            "min_capacitance",
            "max_delta_ne",
            "min_voltage_span_for_capacitance",
            "min_ne_span_for_capacitance",
        ):
            value = float(getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.max_capacitance is not None:
            if float(self.max_capacitance) <= float(self.min_capacitance):
                raise ValueError("max_capacitance must exceed min_capacitance")
        if self.ne_bounds is not None:
            lo, hi = self.ne_bounds
            if float(hi) <= float(lo):
                raise ValueError("ne_bounds upper value must exceed lower value")


@dataclass
class ConstraintReport:
    """Structured result for physical constraint checks."""

    ok: bool
    reasons: list[str]
    voltage_error: float
    max_force: float
    capacitance: Optional[float] = None
    uncertainty: Optional[float] = None
    dudne: Optional[float] = None


@dataclass
class CapacitanceEstimate:
    """Constrained capacitance estimate from VASPsol++ charge response."""

    value: float
    used_pairs: int
    rejected_pairs: int
    used_fallback: bool


@dataclass(frozen=True)
class DampedPotentiostatConfig:
    """Adaptive outer-loop controls for stabilizing VASPsol++ NELECT updates."""

    initial_damping: float = 0.5
    min_damping: float = 0.03125
    max_damping: float = 1.0
    damping_reduction: float = 0.5
    initial_max_delta_ne: float = 0.25
    min_max_delta_ne: float = 0.01
    step_reduction: float = 0.5
    fallback_capacitance: float = 1.0
    voltage_tolerance: float = 0.02
    oscillation_error_ratio: float = 0.8
    min_voltage_span_for_capacitance: float = 1e-4
    min_capacitance: float = 1e-8
    max_capacitance: Optional[float] = None
    history_window: int = 8
    ne_bounds: Optional[tuple[float, float]] = None
    min_ne_span_for_capacitance: float = 1e-4

    def __post_init__(self) -> None:
        positive_names = (
            "initial_damping",
            "min_damping",
            "max_damping",
            "damping_reduction",
            "initial_max_delta_ne",
            "min_max_delta_ne",
            "step_reduction",
            "fallback_capacitance",
            "voltage_tolerance",
            "oscillation_error_ratio",
            "min_voltage_span_for_capacitance",
            "min_capacitance",
            "min_ne_span_for_capacitance",
        )
        for name in positive_names:
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if float(self.min_damping) > float(self.max_damping):
            raise ValueError("min_damping must not exceed max_damping")
        if float(self.initial_damping) > float(self.max_damping):
            raise ValueError("initial_damping must not exceed max_damping")
        if float(self.initial_damping) < float(self.min_damping):
            raise ValueError("initial_damping must not be below min_damping")
        if float(self.min_max_delta_ne) > float(self.initial_max_delta_ne):
            raise ValueError("min_max_delta_ne must not exceed initial_max_delta_ne")
        if int(self.history_window) < 2:
            raise ValueError("history_window must be at least 2")
        if self.max_capacitance is not None:
            if float(self.max_capacitance) <= float(self.min_capacitance):
                raise ValueError("max_capacitance must exceed min_capacitance")
        if self.ne_bounds is not None:
            lo, hi = self.ne_bounds
            if float(hi) <= float(lo):
                raise ValueError("ne_bounds upper value must exceed lower value")


@dataclass
class PotentiostatStepProposal:
    """One adaptive NELECT proposal from the damped potentiostat controller."""

    next_nelect: float
    current_nelect: float
    voltage_error: float
    efermi_error: float
    capacitance: float
    damping: float
    max_delta_ne: Optional[float]
    raw_step: float
    clipped_step: float
    oscillation_detected: bool
    converged: bool
    used_fallback_capacitance: bool
    reason: str


@dataclass
class PotentiostatReplayReport:
    """Replay diagnostics for a historical VASPsol++ constant-potential run."""

    records: int
    native_sign_flips: int
    controller_oscillations: int
    first_converged_index: Optional[int]
    final_voltage_error: float
    final_damping: float
    final_max_delta_ne: float
    proposals: list[PotentiostatStepProposal]

    @property
    def last_proposal(self) -> Optional[PotentiostatStepProposal]:
        if not self.proposals:
            return None
        return self.proposals[-1]


class DampedPotentiostatController:
    """Adaptive controller that damps VASPsol++ EFERMI/NELECT oscillations."""

    def __init__(
        self,
        config: Optional[DampedPotentiostatConfig] = None,
    ) -> None:
        self.config = config or DampedPotentiostatConfig()
        self.damping = float(self.config.initial_damping)
        self.max_delta_ne = float(self.config.initial_max_delta_ne)
        self.records: list[VaspConstantPotentialRecord] = []
        self.oscillation_count = 0

    def update(
        self,
        record: VaspConstantPotentialRecord,
    ) -> PotentiostatStepProposal:
        self.records.append(record)
        if len(self.records) > int(self.config.history_window):
            self.records = self.records[-int(self.config.history_window):]
        oscillation = self._detect_latest_oscillation()
        if oscillation:
            self.oscillation_count += 1
            self.damping = max(
                float(self.config.min_damping),
                self.damping * float(self.config.damping_reduction),
            )
            self.max_delta_ne = max(
                float(self.config.min_max_delta_ne),
                self.max_delta_ne * float(self.config.step_reduction),
            )
        return self.propose_next_nelect(oscillation_detected=oscillation)

    def _detect_latest_oscillation(self) -> bool:
        if len(self.records) < 2:
            return False
        prev = float(self.records[-2].voltage_error)
        cur = float(self.records[-1].voltage_error)
        if (
            abs(prev) <= float(self.config.voltage_tolerance)
            or abs(cur) <= float(self.config.voltage_tolerance)
        ):
            return False
        sign_flip = prev * cur < 0.0
        not_decreasing = abs(cur) >= (
            float(self.config.oscillation_error_ratio) * abs(prev)
        )
        return bool(sign_flip and not_decreasing)

    def _capacitance(self) -> tuple[float, bool]:
        recent = self.records[-int(self.config.history_window):]
        physical_cfg = PhysicalConstraintConfig(
            min_capacitance=float(self.config.min_capacitance),
            max_capacitance=self.config.max_capacitance,
            min_voltage_span_for_capacitance=(
                float(self.config.min_voltage_span_for_capacitance)
            ),
            min_ne_span_for_capacitance=(
                float(self.config.min_ne_span_for_capacitance)
            ),
        )
        estimate = estimate_constrained_capacitance(
            recent,
            physical_cfg,
            fallback=float(self.config.fallback_capacitance),
        )
        if not estimate.used_fallback:
            return float(estimate.value), False
        for record in reversed(recent):
            cap = record.capacitance
            if cap is None or not np.isfinite(cap):
                continue
            cap = float(cap)
            if cap < float(self.config.min_capacitance):
                continue
            if (
                self.config.max_capacitance is not None
                and cap > float(self.config.max_capacitance)
            ):
                continue
            return cap, False
        return float(estimate.value), True

    def _bracketed_secant_nelect(self) -> Optional[float]:
        recent = self.records[-int(self.config.history_window):]
        if len(recent) < 2:
            return None
        candidates: list[tuple[tuple[int, float, float], float]] = []
        last_index = len(recent) - 1
        for i, previous in enumerate(recent[:-1]):
            for j, current in enumerate(recent[i + 1 :], start=i + 1):
                prev_error = float(previous.voltage_error)
                cur_error = float(current.voltage_error)
                if prev_error * cur_error >= 0.0:
                    continue
                prev_ne = float(previous.electron_number)
                cur_ne = float(current.electron_number)
                if abs(cur_ne - prev_ne) < float(
                    self.config.min_ne_span_for_capacitance
                ):
                    continue
                denom = cur_error - prev_error
                if abs(denom) < float(
                    self.config.min_voltage_span_for_capacitance
                ):
                    continue
                root = cur_ne - cur_error * (cur_ne - prev_ne) / denom
                lower = min(prev_ne, cur_ne)
                upper = max(prev_ne, cur_ne)
                if not (np.isfinite(root) and lower <= root <= upper):
                    continue
                includes_latest = int(j == last_index)
                score = (
                    -includes_latest,
                    max(abs(prev_error), abs(cur_error)),
                    last_index - j,
                )
                candidates.append((score, float(root)))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return float(candidates[0][1])
        return None

    def propose_next_nelect(
        self,
        oscillation_detected: bool = False,
    ) -> PotentiostatStepProposal:
        if not self.records:
            raise ValueError("at least one VASPsol++ record is required")
        record = self.records[-1]
        current = float(record.electron_number)
        voltage_error = float(record.voltage_error)
        efermi_error = float(record.efermi - record.efermi_ref)
        cap, used_fallback = self._capacitance()
        converged = abs(voltage_error) <= float(self.config.voltage_tolerance)
        if converged:
            raw_step = 0.0
            clipped_step = 0.0
            next_nelect = current
            reason = "voltage tolerance reached; keep NELECT fixed"
        else:
            bracketed = self._bracketed_secant_nelect()
            if bracketed is not None:
                next_nelect = float(bracketed)
                if self.config.ne_bounds is not None:
                    next_nelect = float(
                        np.clip(
                            next_nelect,
                            float(self.config.ne_bounds[0]),
                            float(self.config.ne_bounds[1]),
                        )
                    )
                raw_step = next_nelect - current
                clipped_step = raw_step
                reason = "bracketed secant voltage update"
            else:
                raw_step = self.damping * cap * voltage_error
                limit = abs(float(self.max_delta_ne))
                clipped_step = float(np.clip(raw_step, -limit, limit))
                next_nelect = current + clipped_step
                if self.config.ne_bounds is not None:
                    next_nelect = float(
                        np.clip(
                            next_nelect,
                            float(self.config.ne_bounds[0]),
                            float(self.config.ne_bounds[1]),
                        )
                    )
                    clipped_step = next_nelect - current
                if oscillation_detected:
                    reason = "oscillation detected; damping and max_delta_ne reduced"
                else:
                    reason = "damped capacitance update"
        return PotentiostatStepProposal(
            next_nelect=float(next_nelect),
            current_nelect=current,
            voltage_error=voltage_error,
            efermi_error=efermi_error,
            capacitance=float(cap),
            damping=float(self.damping),
            max_delta_ne=float(self.max_delta_ne),
            raw_step=float(raw_step),
            clipped_step=float(clipped_step),
            oscillation_detected=bool(oscillation_detected),
            converged=bool(converged),
            used_fallback_capacitance=bool(used_fallback),
            reason=reason,
        )


def _count_voltage_error_sign_flips(
    records: Sequence[VaspConstantPotentialRecord],
    tolerance: float,
) -> int:
    flips = 0
    previous: Optional[float] = None
    for record in records:
        error = float(record.voltage_error)
        if abs(error) <= float(tolerance):
            continue
        if previous is not None and previous * error < 0.0:
            flips += 1
        previous = error
    return flips


def replay_potentiostat_history(
    records: Sequence[VaspConstantPotentialRecord],
    config: Optional[DampedPotentiostatConfig] = None,
) -> PotentiostatReplayReport:
    """Replay historical VASPsol++ records through the adaptive controller."""

    if not records:
        raise ValueError("records must contain at least one VASPsol++ record")
    cfg = config or DampedPotentiostatConfig()
    controller = DampedPotentiostatController(cfg)
    proposals: list[PotentiostatStepProposal] = []
    first_converged: Optional[int] = None
    for index, record in enumerate(records):
        proposal = controller.update(record)
        proposals.append(proposal)
        if first_converged is None and proposal.converged:
            first_converged = index
    return PotentiostatReplayReport(
        records=len(records),
        native_sign_flips=_count_voltage_error_sign_flips(
            records,
            tolerance=cfg.voltage_tolerance,
        ),
        controller_oscillations=controller.oscillation_count,
        first_converged_index=first_converged,
        final_voltage_error=float(records[-1].voltage_error),
        final_damping=float(controller.damping),
        final_max_delta_ne=float(controller.max_delta_ne),
        proposals=proposals,
    )


@dataclass
class VaspConstantPotentialRunDecision:
    """Stop/restart decision for one parsed VASPsol++ constant-potential run."""

    converged: bool
    should_restart: bool
    reasons: list[str]
    constraint_report: ConstraintReport
    replay_report: PotentiostatReplayReport
    proposal: Optional[PotentiostatStepProposal]
    voltage_saved_records: int = 0


@dataclass
class VaspAccelerationAudit:
    """Quantitative acceleration diagnostics from a historical VASPsol++ run."""

    records: int
    native_sign_flips: int
    controller_oscillations: int
    first_voltage_converged_index: Optional[int]
    first_run_converged_index: Optional[int]
    voltage_feedback_records_saved: int
    full_convergence_records_saved: int
    records_per_voltage_convergence_speedup: Optional[float]
    records_per_full_convergence_speedup: Optional[float]
    final_voltage_error: float
    final_max_force: float
    final_converged: bool
    final_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        def finite_or_none(value: Optional[float]) -> Optional[float]:
            if value is None:
                return None
            value = float(value)
            if not np.isfinite(value):
                return None
            return value

        return {
            "records": self.records,
            "native_sign_flips": self.native_sign_flips,
            "controller_oscillations": self.controller_oscillations,
            "first_voltage_converged_index": self.first_voltage_converged_index,
            "first_run_converged_index": self.first_run_converged_index,
            "voltage_feedback_records_saved": (
                self.voltage_feedback_records_saved
            ),
            "full_convergence_records_saved": self.full_convergence_records_saved,
            "records_per_voltage_convergence_speedup": finite_or_none(
                self.records_per_voltage_convergence_speedup
            ),
            "records_per_full_convergence_speedup": finite_or_none(
                self.records_per_full_convergence_speedup
            ),
            "final_voltage_error": finite_or_none(self.final_voltage_error),
            "final_max_force": finite_or_none(self.final_max_force),
            "final_converged": self.final_converged,
            "final_reasons": list(self.final_reasons),
        }


def _first_converged_record_index(
    records: Sequence[VaspConstantPotentialRecord],
    config: PhysicalConstraintConfig,
    include_force: bool,
) -> Optional[int]:
    for index, record in enumerate(records):
        if abs(float(record.voltage_error)) > float(config.voltage_tolerance):
            continue
        if include_force and float(record.max_force) > float(config.force_tolerance):
            continue
        if include_force:
            report = validate_vasp_record(record, config)
            if not report.ok:
                continue
        return index
    return None


def _records_speedup(
    total_records: int,
    first_index: Optional[int],
) -> Optional[float]:
    if first_index is None:
        return None
    denominator = int(first_index) + 1
    if denominator <= 0:
        return None
    return float(total_records) / float(denominator)


def audit_vasp_constant_potential_acceleration(
    records: Sequence[VaspConstantPotentialRecord],
    physical_config: Optional[PhysicalConstraintConfig] = None,
    controller_config: Optional[DampedPotentiostatConfig] = None,
) -> VaspAccelerationAudit:
    """Quantify acceleration opportunities in a historical VASPsol++ run."""

    if not records:
        raise ValueError("records must contain at least one VASPsol++ record")
    pcfg = physical_config or PhysicalConstraintConfig()
    ccfg = controller_config or DampedPotentiostatConfig(
        voltage_tolerance=pcfg.voltage_tolerance,
        fallback_capacitance=max(pcfg.min_capacitance, 1.0),
        max_capacitance=pcfg.max_capacitance,
        ne_bounds=pcfg.ne_bounds,
    )
    replay = replay_potentiostat_history(records, ccfg)
    decision = decide_vasp_constant_potential_restart(records, pcfg, ccfg)
    first_voltage = _first_converged_record_index(
        records,
        pcfg,
        include_force=False,
    )
    first_full = _first_converged_record_index(
        records,
        pcfg,
        include_force=True,
    )
    total = len(records)
    voltage_saved = 0 if first_voltage is None else max(0, total - first_voltage - 1)
    full_saved = 0 if first_full is None else max(0, total - first_full - 1)
    return VaspAccelerationAudit(
        records=total,
        native_sign_flips=replay.native_sign_flips,
        controller_oscillations=replay.controller_oscillations,
        first_voltage_converged_index=first_voltage,
        first_run_converged_index=first_full,
        voltage_feedback_records_saved=voltage_saved,
        full_convergence_records_saved=full_saved,
        records_per_voltage_convergence_speedup=_records_speedup(
            total,
            first_voltage,
        ),
        records_per_full_convergence_speedup=_records_speedup(total, first_full),
        final_voltage_error=float(records[-1].voltage_error),
        final_max_force=float(records[-1].max_force),
        final_converged=bool(decision.converged),
        final_reasons=list(decision.reasons),
    )


def decide_vasp_constant_potential_restart(
    records: Sequence[VaspConstantPotentialRecord],
    physical_config: Optional[PhysicalConstraintConfig] = None,
    controller_config: Optional[DampedPotentiostatConfig] = None,
) -> VaspConstantPotentialRunDecision:
    """Decide whether a parsed VASPsol++ run should stop or restart."""

    if not records:
        raise ValueError("records must contain at least one VASPsol++ record")
    pcfg = physical_config or PhysicalConstraintConfig()
    ccfg = controller_config or DampedPotentiostatConfig(
        voltage_tolerance=pcfg.voltage_tolerance,
        fallback_capacitance=max(pcfg.min_capacitance, 1.0),
        max_capacitance=pcfg.max_capacitance,
        ne_bounds=pcfg.ne_bounds,
    )
    replay = replay_potentiostat_history(records, ccfg)
    last = records[-1]
    report = validate_vasp_record(last, pcfg)
    reasons = list(report.reasons)
    voltage_needs_restart = abs(float(report.voltage_error)) > float(
        pcfg.voltage_tolerance
    )
    if voltage_needs_restart:
        reasons.append("voltage error exceeds tolerance")
    force_needs_restart = float(report.max_force) > float(pcfg.force_tolerance)
    if force_needs_restart:
        reasons.append("max force exceeds tolerance")
    converged = len(reasons) == 0
    should_restart = bool(voltage_needs_restart or force_needs_restart)
    proposal = replay.last_proposal if should_restart else None
    saved = 0
    if replay.first_converged_index is not None:
        saved = max(0, int(replay.records) - int(replay.first_converged_index) - 1)
    return VaspConstantPotentialRunDecision(
        converged=bool(converged),
        should_restart=should_restart,
        reasons=reasons,
        constraint_report=report,
        replay_report=replay,
        proposal=proposal,
        voltage_saved_records=saved,
    )


@dataclass(frozen=True)
class VaspRestartPreparationConfig:
    """Options for preparing a damped VASPsol++ restart calculation."""

    copy_files: tuple[str, ...] = ("KPOINTS", "POTCAR")
    prefer_contcar: bool = True
    nelect_precision: int = 8
    report_filename: str = "potentiostat_report.json"
    overwrite: bool = False
    enforce_vaspsol_constant_potential: bool = True
    vaspsol_constant_potential_tags: tuple[tuple[str, str], ...] = (
        ("LSOL", ".TRUE."),
        ("LSOL_SCF", ".TRUE."),
    )
    reuse_wavefunction: bool = True
    wavefunction_files: tuple[str, ...] = ("CHGCAR", "WAVECAR")
    cleanup_source_wavefunction_files: bool = True
    reuse_icharg: int = 1
    fresh_icharg: int = 2
    reuse_istart: Optional[int] = 0
    fresh_istart: Optional[int] = 0
    reuse_lcharg: str = ".FALSE."
    fresh_lcharg: str = ".TRUE."
    enforce_single_point: bool = True
    single_point_nsw: int = 0
    single_point_ibrion: Optional[int] = -1

    def __post_init__(self) -> None:
        if int(self.nelect_precision) < 0:
            raise ValueError("nelect_precision must be non-negative")
        if not self.report_filename:
            raise ValueError("report_filename must be non-empty")
        if any(
            not str(tag).strip()
            for tag, _value in self.vaspsol_constant_potential_tags
        ):
            raise ValueError("VASPsol++ INCAR tag names must be non-empty")
        if any(not str(name).strip() for name in self.wavefunction_files):
            raise ValueError("wavefunction file names must be non-empty")
        for name in ("reuse_istart", "fresh_istart"):
            value = getattr(self, name)
            if value is not None and int(value) < 0:
                raise ValueError(f"{name} must be non-negative")
        if int(self.single_point_nsw) < 0:
            raise ValueError("single_point_nsw must be non-negative")


@dataclass(frozen=True)
class VaspGPGeometryProposalConfig:
    """Options for file-based GP proposals of geometry and electron number."""

    enabled: bool = False
    min_samples: int = 4
    max_training_samples: int = 8
    active_atom_indices: Optional[tuple[int, ...]] = None
    max_active_atoms: int = 4
    force_threshold: float = 0.03
    geometry_trust_radius: float = 0.15
    min_geometry_step: float = 0.0
    grand_potential_tolerance: float = 1e-4
    electron_trust_radius: float = 0.25
    max_uncertainty: Optional[float] = None
    path_uncertainty_stop: Optional[float] = None
    optimizer_maxiter: int = 40
    objective_lambda_voltage: float = 25.0
    objective_lambda_uncertainty: float = 0.1
    objective_lambda_capacitance: float = 100.0
    shared_training_loop_roots: tuple[str, ...] = ()
    max_shared_training_samples: int = 8
    restart_geometry_from_initial: bool = False
    reject_if_predicted_force_worse: bool = True
    max_predicted_force_ratio: float = 1.2
    mlp_baseline: Optional[Any] = None
    surrogate_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if int(self.min_samples) < 1:
            raise ValueError("min_samples must be positive")
        if int(self.max_training_samples) < int(self.min_samples):
            raise ValueError("max_training_samples must be at least min_samples")
        if int(self.max_active_atoms) < 1:
            raise ValueError("max_active_atoms must be positive")
        for name in (
            "force_threshold",
            "geometry_trust_radius",
            "min_geometry_step",
            "grand_potential_tolerance",
            "electron_trust_radius",
            "objective_lambda_voltage",
            "objective_lambda_uncertainty",
            "objective_lambda_capacitance",
            "max_predicted_force_ratio",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if int(self.optimizer_maxiter) <= 0:
            raise ValueError("optimizer_maxiter must be positive")
        if int(self.max_shared_training_samples) < 0:
            raise ValueError("max_shared_training_samples must be non-negative")
        if self.max_uncertainty is not None and float(self.max_uncertainty) < 0.0:
            raise ValueError("max_uncertainty must be non-negative")
        if (
            self.path_uncertainty_stop is not None
            and float(self.path_uncertainty_stop) < 0.0
        ):
            raise ValueError("path_uncertainty_stop must be non-negative")
        if self.active_atom_indices is not None:
            if any(int(index) < 0 for index in self.active_atom_indices):
                raise ValueError("active_atom_indices must be non-negative")
        if any(not str(path).strip() for path in self.shared_training_loop_roots):
            raise ValueError("shared_training_loop_roots paths must be non-empty")


@dataclass
class VaspRestartPreparation:
    """Files written for a damped VASPsol++ restart."""

    source_dir: Path
    target_dir: Path
    incar_path: Path
    poscar_path: Path
    report_path: Path
    next_nelect: float
    copied_files: list[str]
    used_contcar: bool


@dataclass
class VaspConstantPotentialWorkflowResult:
    """Result of one damped VASPsol++ outer-loop decision."""

    source_dir: Path
    outcar_path: Path
    target_dir: Path
    decision: VaspConstantPotentialRunDecision
    preparation: Optional[VaspRestartPreparation] = None


@dataclass
class VaspVoltageSweepPreparation:
    """Batch preparation result for transferred constant-potential voltages."""

    source_dir: Path
    output_root: Path
    manifest_path: Path
    preparations: list[VaspRestartPreparation]
    target_efermi_refs: list[float]


@dataclass
class VaspVoltageSweepLoopPreparation:
    """Batch loop roots and scripts for a transferred voltage sweep."""

    output_root: Path
    restart_preparation: VaspVoltageSweepPreparation
    loop_states: list[VaspConstantPotentialLoopState]
    loop_scripts: list[VaspConstantPotentialLoopScript]
    driver_script_path: Path
    manifest_path: Path
    max_parallel_loops: int = 1


@dataclass
class VaspConstantPotentialLoopState:
    """State for a file-based damped VASPsol++ outer loop."""

    loop_root: Path
    current_iteration: int
    current_dir: Path
    converged: bool
    next_dir: Optional[Path]
    state_path: Path
    history: list[dict[str, Any]]
    stopped: bool = False
    stop_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "loop_root": str(self.loop_root),
            "current_iteration": int(self.current_iteration),
            "current_dir": str(self.current_dir),
            "converged": bool(self.converged),
            "stopped": bool(self.stopped),
            "stop_reason": self.stop_reason,
            "next_dir": None if self.next_dir is None else str(self.next_dir),
            "state_path": str(self.state_path),
            "history": list(self.history),
        }


@dataclass(frozen=True)
class VaspConstantPotentialLoopScript:
    """Generated shell driver for a damped VASPsol++ outer loop."""

    path: Path
    loop_root: Path
    vasp_command: str
    advance_command: str
    max_iterations: int


def set_incar_nelect_text(
    text: str,
    nelect: float,
    precision: int = 8,
) -> str:
    """Return INCAR text with ``NELECT`` set to the requested electron number."""

    return update_incar_tag_text(
        text,
        "NELECT",
        f"{float(nelect):.{int(precision)}f}",
    )


def set_incar_efermi_ref_text(
    text: str,
    efermi_ref: float,
    precision: int = 8,
) -> str:
    """Return INCAR text with VASPsol++ ``EFERMI_ref`` set consistently."""

    return update_incar_tag_text(
        text,
        "EFERMI_ref",
        f"{float(efermi_ref):.{int(precision)}f}",
    )


def _apply_single_point_incar_controls(
    text: str,
    config: VaspRestartPreparationConfig,
) -> str:
    if not bool(config.enforce_single_point):
        return str(text)
    updated = update_incar_tag_text(text, "NSW", str(int(config.single_point_nsw)))
    if config.single_point_ibrion is not None:
        updated = update_incar_tag_text(
            updated,
            "IBRION",
            str(int(config.single_point_ibrion)),
        )
    return updated


def _apply_vaspsol_constant_potential_incar_controls(
    text: str,
    config: VaspRestartPreparationConfig,
) -> str:
    if not bool(config.enforce_vaspsol_constant_potential):
        return str(text)
    updated = str(text)
    for tag, value in config.vaspsol_constant_potential_tags:
        updated = update_incar_tag_text(updated, str(tag), str(value))
    return updated


def _copy_wavefunction_files(
    source: Path,
    target: Path,
    config: VaspRestartPreparationConfig,
) -> tuple[bool, list[str]]:
    if not bool(config.reuse_wavefunction):
        return False, []
    names = tuple(str(name) for name in config.wavefunction_files)
    source_has_chgcar = (source / "CHGCAR").exists()
    target_has_chgcar = (target / "CHGCAR").exists()
    if "CHGCAR" in names and not (source_has_chgcar or target_has_chgcar):
        return False, []
    copied: list[str] = []
    for name in names:
        src = source / name
        if not src.exists():
            continue
        dst = target / name
        if src.resolve() == dst.resolve():
            continue
        if dst.exists() and bool(config.overwrite):
            dst.unlink()
        if name == "CHGCAR":
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        else:
            shutil.copy2(src, dst)
        copied.append(name)
    return ("CHGCAR" in copied or (target / "CHGCAR").exists()), copied


def _remove_stale_wavefunction_files_without_chgcar(
    target: Path,
    config: VaspRestartPreparationConfig,
) -> None:
    if not bool(config.reuse_wavefunction):
        return
    if (target / "CHGCAR").exists():
        return
    for name in config.wavefunction_files:
        if str(name) == "CHGCAR":
            continue
        path = target / str(name)
        if path.exists():
            path.unlink()


def _cleanup_source_wavefunction_files(
    source: Path,
    target: Path,
    config: VaspRestartPreparationConfig,
) -> list[str]:
    """Remove restart-heavy files from a completed source after next exists."""

    if not bool(config.cleanup_source_wavefunction_files):
        return []
    if source.resolve() == target.resolve():
        return []
    removed: list[str] = []
    for name in config.wavefunction_files:
        path = source / str(name)
        if not path.exists():
            continue
        path.unlink()
        removed.append(str(name))
    return removed


def _apply_wavefunction_incar_controls(
    text: str,
    reused_wavefunction: bool,
    config: VaspRestartPreparationConfig,
) -> str:
    if not bool(config.reuse_wavefunction):
        return str(text)
    icharg = config.reuse_icharg if reused_wavefunction else config.fresh_icharg
    istart = config.reuse_istart if reused_wavefunction else config.fresh_istart
    lcharg = config.reuse_lcharg if reused_wavefunction else config.fresh_lcharg
    updated = update_incar_tag_text(text, "ICHARG", str(int(icharg)))
    if istart is not None:
        updated = update_incar_tag_text(updated, "ISTART", str(int(istart)))
    updated = update_incar_tag_text(updated, "LCHARG", str(lcharg))
    return updated


def propose_nelect_for_target_efermi_ref(
    record: VaspConstantPotentialRecord,
    target_efermi_ref: float,
    capacitance: Optional[float] = None,
    damping: float = 1.0,
    max_delta_ne: Optional[float] = None,
    bounds: Optional[tuple[float, float]] = None,
) -> float:
    """Transfer ``NELECT`` from one VASPsol++ voltage to another.

    Since ``U = -mu_e - const`` and stable branches obey
    ``dN_e = -C_eff dU``, changing the target Fermi reference gives
    ``dN_e = C_eff d(EFERMI_ref)``.
    """

    cap = record.capacitance if capacitance is None else capacitance
    if cap is None:
        raise ValueError("capacitance is required for voltage transfer")
    cap = float(cap)
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError("capacitance must be positive for voltage transfer")
    current = (
        float(record.suggested_electron_number)
        if record.suggested_electron_number is not None
        else float(record.electron_number)
    )
    raw_step = float(damping) * cap * (
        float(target_efermi_ref) - float(record.efermi_ref)
    )
    step = raw_step
    if max_delta_ne is not None:
        limit = abs(float(max_delta_ne))
        step = float(np.clip(step, -limit, limit))
    proposed = current + step
    if bounds is not None:
        proposed = float(np.clip(proposed, float(bounds[0]), float(bounds[1])))
    return float(proposed)


def prepare_damped_potentiostat_restart(
    source_dir: str | Path,
    target_dir: str | Path,
    proposal: PotentiostatStepProposal,
    config: Optional[VaspRestartPreparationConfig] = None,
) -> VaspRestartPreparation:
    """Create a VASPsol++ restart folder using a damped ``NELECT`` proposal."""

    cfg = config or VaspRestartPreparationConfig()
    source = Path(source_dir).expanduser()
    target = Path(target_dir).expanduser()
    if not source.is_dir():
        raise FileNotFoundError(f"source_dir does not exist: {source}")
    if target.exists() and not cfg.overwrite:
        raise FileExistsError(f"target_dir already exists: {target}")
    target.mkdir(parents=True, exist_ok=True)
    reused_wavefunction, wavefunction_files = _copy_wavefunction_files(
        source,
        target,
        cfg,
    )

    incar_source = source / "INCAR"
    if not incar_source.exists():
        raise FileNotFoundError(f"missing INCAR: {incar_source}")
    incar_text = incar_source.read_text(encoding="utf-8", errors="replace")
    incar_text = set_incar_nelect_text(
        incar_text,
        proposal.next_nelect,
        precision=cfg.nelect_precision,
    )
    incar_text = _apply_vaspsol_constant_potential_incar_controls(incar_text, cfg)
    incar_text = _apply_wavefunction_incar_controls(
        incar_text,
        reused_wavefunction,
        cfg,
    )
    incar_text = _apply_single_point_incar_controls(incar_text, cfg)
    incar_path = target / "INCAR"
    incar_path.write_text(incar_text, encoding="utf-8")

    used_contcar = False
    contcar_source = source / "CONTCAR"
    poscar_source = source / "POSCAR"
    if (
        cfg.prefer_contcar
        and contcar_source.exists()
        and contcar_source.stat().st_size > 0
    ):
        structure_source = contcar_source
        used_contcar = True
    elif poscar_source.exists():
        structure_source = poscar_source
    else:
        raise FileNotFoundError(f"missing POSCAR/CONTCAR in {source}")
    poscar_path = target / "POSCAR"
    shutil.copy2(structure_source, poscar_path)

    copied_files: list[str] = []
    for name in cfg.copy_files:
        src = source / name
        if not src.exists():
            continue
        dst = target / name
        if src.resolve() == dst.resolve():
            continue
        shutil.copy2(src, dst)
        copied_files.append(str(name))

    report_path = target / cfg.report_filename
    report = asdict(proposal)
    report.update(
        {
            "source_dir": str(source),
            "target_dir": str(target),
            "incar_path": str(incar_path),
            "poscar_path": str(poscar_path),
            "used_contcar": used_contcar,
            "copied_files": copied_files,
            "enforce_single_point": bool(cfg.enforce_single_point),
            "single_point_nsw": int(cfg.single_point_nsw),
            "single_point_ibrion": cfg.single_point_ibrion,
            "reuse_wavefunction": bool(cfg.reuse_wavefunction),
            "reused_wavefunction": bool(reused_wavefunction),
            "fresh_wavefunction": bool(
                cfg.reuse_wavefunction and not reused_wavefunction
            ),
            "wavefunction_files": wavefunction_files,
            "icharg": int(cfg.reuse_icharg if reused_wavefunction else cfg.fresh_icharg),
            "istart": (
                None
                if (
                    cfg.reuse_istart if reused_wavefunction else cfg.fresh_istart
                )
                is None
                else int(
                    cfg.reuse_istart if reused_wavefunction else cfg.fresh_istart
                )
            ),
            "lcharg": str(cfg.reuse_lcharg if reused_wavefunction else cfg.fresh_lcharg),
        }
    )
    report_path.write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return VaspRestartPreparation(
        source_dir=source,
        target_dir=target,
        incar_path=incar_path,
        poscar_path=poscar_path,
        report_path=report_path,
        next_nelect=float(proposal.next_nelect),
        copied_files=copied_files,
        used_contcar=used_contcar,
    )


def _poscar_counts(tokens: Sequence[str]) -> Optional[list[int]]:
    counts: list[int] = []
    for token in tokens:
        try:
            value = int(token)
        except ValueError:
            return None
        if value <= 0:
            return None
        counts.append(value)
    return counts or None


def _replace_poscar_positions_text(
    text: str,
    positions: Sequence[Sequence[float]],
) -> str:
    lines = str(text).splitlines()
    if len(lines) < 8:
        raise ValueError("POSCAR is too short to update positions")
    positions_arr = np.asarray(positions, dtype=float).reshape(-1, 3)
    try:
        scale = float(lines[1].split()[0])
    except (IndexError, ValueError) as exc:
        raise ValueError("POSCAR scale line is invalid") from exc
    lattice = np.asarray(
        [[float(value) for value in lines[index].split()[:3]] for index in range(2, 5)],
        dtype=float,
    )
    if scale > 0.0:
        lattice = lattice * scale
    counts_index = 5
    counts = _poscar_counts(lines[counts_index].split())
    if counts is None:
        counts_index = 6
        if len(lines) <= counts_index:
            raise ValueError("POSCAR is missing atom counts")
        counts = _poscar_counts(lines[counts_index].split())
    if counts is None:
        raise ValueError("POSCAR atom counts line is invalid")
    n_atoms = int(sum(counts))
    if positions_arr.shape[0] != n_atoms:
        raise ValueError(
            f"candidate has {positions_arr.shape[0]} atoms, POSCAR has {n_atoms}"
        )
    mode_index = counts_index + 1
    if mode_index < len(lines) and lines[mode_index].strip().lower().startswith("s"):
        mode_index += 1
    if mode_index >= len(lines):
        raise ValueError("POSCAR is missing coordinate mode")
    mode = lines[mode_index].strip().lower()
    coord_start = mode_index + 1
    if len(lines) < coord_start + n_atoms:
        raise ValueError("POSCAR is missing coordinate rows")
    if mode.startswith("d"):
        coord_values = np.linalg.solve(lattice.T, positions_arr.T).T
    else:
        coord_values = positions_arr / scale if scale > 0.0 else positions_arr
    updated = list(lines)
    for atom_index in range(n_atoms):
        old_parts = lines[coord_start + atom_index].split()
        suffix = old_parts[3:]
        xyz = coord_values[atom_index]
        row = f"{xyz[0]:16.10f} {xyz[1]:16.10f} {xyz[2]:16.10f}"
        if suffix:
            row += " " + " ".join(suffix)
        updated[coord_start + atom_index] = row
    trailing_newline = "\n" if str(text).endswith("\n") else ""
    return "\n".join(updated) + trailing_newline


def _replace_poscar_positions(
    path: Path,
    positions: Sequence[Sequence[float]],
) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    path.write_text(
        _replace_poscar_positions_text(text, positions),
        encoding="utf-8",
    )


def _records_to_gp_samples(
    records: Sequence[VaspConstantPotentialRecord],
    reference: PotentialReference,
) -> list[ConstantPotentialSample]:
    samples: list[ConstantPotentialSample] = []
    for record in records:
        if record.positions is None or record.forces is None:
            continue
        if not (
            np.isfinite(record.energy)
            and np.isfinite(record.efermi)
            and np.isfinite(record.electron_number)
        ):
            continue
        samples.append(
            record.to_sample(
                reference=reference,
                atoms=ArrayAtoms(np.asarray(record.positions, dtype=float)),
            )
        )
    return samples


def _active_dof_indices_from_records(
    records: Sequence[VaspConstantPotentialRecord],
    config: VaspGPGeometryProposalConfig,
) -> np.ndarray:
    last = next((record for record in reversed(records) if record.forces is not None), None)
    if last is None or last.positions is None or last.forces is None:
        raise ValueError("GP geometry proposal needs positions and forces")
    n_atoms = int(np.asarray(last.positions, dtype=float).reshape(-1, 3).shape[0])
    if config.active_atom_indices is not None:
        atoms = [int(index) for index in config.active_atom_indices]
    else:
        forces = np.asarray(last.forces, dtype=float).reshape(-1, 3)
        if last.active_dof_mask is not None:
            forces = np.where(last.active_dof_mask, forces, 0.0)
        norms = np.sqrt(np.sum(forces * forces, axis=1))
        selected = np.flatnonzero(norms >= float(config.force_threshold)).tolist()
        if not selected:
            order = np.argsort(norms)[::-1]
            selected = [int(index) for index in order[: int(config.max_active_atoms)]]
        selected = sorted(
            selected,
            key=lambda index: float(norms[index]),
            reverse=True,
        )[: int(config.max_active_atoms)]
        atoms = sorted(int(index) for index in selected)
    if any(index >= n_atoms for index in atoms):
        raise ValueError("active atom index exceeds atom count")
    dofs: list[int] = []
    for atom_index in atoms:
        atom_dofs = [3 * atom_index, 3 * atom_index + 1, 3 * atom_index + 2]
        if last.active_dof_mask is not None:
            atom_dofs = [
                dof for axis, dof in enumerate(atom_dofs)
                if last.active_dof_mask[atom_index, axis]
            ]
        dofs.extend(atom_dofs)
    return np.asarray(dofs, dtype=int)


def _gp_geometry_bounds(
    x0: np.ndarray,
    physical_config: PhysicalConstraintConfig,
    gp_config: VaspGPGeometryProposalConfig,
) -> list[tuple[float, float]]:
    geom_radius = float(gp_config.geometry_trust_radius)
    ne_radius = min(
        float(gp_config.electron_trust_radius),
        float(physical_config.max_delta_ne),
    )
    bounds = [
        (float(value - geom_radius), float(value + geom_radius))
        for value in x0[:-1]
    ]
    ne_lo = float(x0[-1] - ne_radius)
    ne_hi = float(x0[-1] + ne_radius)
    if physical_config.ne_bounds is not None:
        ne_lo = max(ne_lo, float(physical_config.ne_bounds[0]))
        ne_hi = min(ne_hi, float(physical_config.ne_bounds[1]))
    bounds.append((ne_lo, ne_hi))
    return bounds


def _gp_training_samples(
    records: Sequence[VaspConstantPotentialRecord],
    shared_records: Sequence[VaspConstantPotentialRecord],
    reference: PotentialReference,
    gp_config: VaspGPGeometryProposalConfig,
) -> tuple[
    list[ConstantPotentialSample],
    list[ConstantPotentialSample],
    list[ConstantPotentialSample],
    int,
]:
    current_samples = _records_to_gp_samples(records, reference)
    shared_samples = _records_to_gp_samples(shared_records, reference)

    def unique_points(
        values: Sequence[ConstantPotentialSample],
    ) -> list[ConstantPotentialSample]:
        unique: dict[tuple[bytes, float], ConstantPotentialSample] = {}
        for sample in values:
            key = (
                np.round(sample.atoms.get_positions(), 6).tobytes(),
                round(float(sample.electron_number), 6),
            )
            unique[key] = sample
        return list(unique.values())

    unique_current = unique_points(current_samples)
    unique_shared = unique_points(shared_samples)
    max_total = int(gp_config.max_training_samples)
    shared_budget = min(len(unique_shared), max_total // 2)
    current_budget = max_total - shared_budget
    selected_shared_samples = (
        unique_shared[-shared_budget:] if shared_budget > 0 else []
    )
    samples = [
        *selected_shared_samples,
        *unique_current[-current_budget:],
    ]
    return current_samples, shared_samples, samples, shared_budget


def _profile_grand_potential_samples(
    samples: Sequence[ConstantPotentialSample],
    target_mu: float,
    reference: PotentialReference,
) -> list[ConstantPotentialSample]:
    """Compress each geometry's charge ladder to its target-mu grand potential."""

    groups: dict[bytes, dict[float, ConstantPotentialSample]] = {}
    for sample in samples:
        geometry = np.round(sample.atoms.get_positions(), 6).tobytes()
        groups.setdefault(geometry, {})[
            round(float(sample.electron_number), 6)
        ] = sample

    profiled: list[ConstantPotentialSample] = []
    for charge_points in groups.values():
        points = list(charge_points.values())
        closest = min(
            points,
            key=lambda sample: abs(sample.mu_e_observation - float(target_mu)),
        )
        electron_number = float(closest.electron_number)
        energy = float(closest.energy)
        forces = np.asarray(closest.forces, dtype=float)
        model: Optional[LocalChargeQuadraticModel] = None
        if len(points) >= 2:
            ne = np.asarray([point.electron_number for point in points], dtype=float)
            model = LocalChargeQuadraticModel.fit(
                ne,
                [point.energy for point in points],
                chemical_potentials=[point.mu_e_observation for point in points],
            )
            if model.is_convex:
                electron_number = float(np.clip(
                    model.reference_ne
                    + (float(target_mu) - model.linear) / model.curvature,
                    np.min(ne),
                    np.max(ne),
                ))
                energy = model.energy(electron_number)
                dn = ne - float(np.mean(ne))
                force_values = np.asarray(
                    [point.forces for point in points], dtype=float
                ).reshape(len(points), -1)
                force_coeff, *_ = np.linalg.lstsq(
                    np.column_stack([np.ones_like(dn), dn]),
                    force_values,
                    rcond=None,
                )
                forces = (
                    force_coeff[0]
                    + force_coeff[1] * (electron_number - float(np.mean(ne)))
                ).reshape(np.asarray(closest.forces).shape)
        metadata = dict(closest.metadata or {})
        metadata.update({
            "profiled_nelect": electron_number,
            "profiled_charge_points": len(points),
            "profiled_charge_fit": bool(model is not None and model.is_convex),
        })
        profiled.append(ConstantPotentialSample(
            atoms=closest.atoms,
            electron_number=0.0,
            energy=float(energy - float(target_mu) * electron_number),
            forces=forces,
            voltage=0.0,
            reference=reference,
            metadata=metadata,
        ))
    return profiled


def _optimize_fixed_geometry_ne(
    optimizer: ConstantPotentialOptimizer,
    x0: np.ndarray,
    ne_bounds: tuple[float, float],
    maxiter: int,
) -> ConstantPotentialOptimizationResult:
    x_start = np.asarray(x0, dtype=float).reshape(-1)

    def x_with_ne(nelect: float) -> np.ndarray:
        x = x_start.copy()
        x[-1] = float(nelect)
        return x

    def objective(ne_values: Sequence[float]) -> float:
        return optimizer.loss_with_reference(x_with_ne(float(ne_values[0])), x_start)

    if minimize is not None:
        res = minimize(
            objective,
            np.asarray([float(x_start[-1])], dtype=float),
            method="L-BFGS-B",
            bounds=[(float(ne_bounds[0]), float(ne_bounds[1]))],
            options={"maxiter": int(maxiter)},
        )
        ne_best = float(np.clip(res.x[0], float(ne_bounds[0]), float(ne_bounds[1])))
        success = bool(res.success)
        message = str(res.message)
    else:
        grid = np.linspace(float(ne_bounds[0]), float(ne_bounds[1]), 41)
        losses = [objective([ne]) for ne in grid]
        ne_best = float(grid[int(np.argmin(losses))])
        success = False
        message = "scipy.optimize.minimize unavailable; used grid search"
    x_best = x_with_ne(ne_best)
    pred = optimizer.surrogate.predict_vector(x_best)
    pred.voltage_error = pred.voltage - optimizer.config.target_voltage
    return ConstantPotentialOptimizationResult(
        x=x_best,
        loss=optimizer.loss(x_best),
        prediction=pred,
        dudne=optimizer.surrogate.dudne(x_best),
        success=success,
        message=message,
    )


def _record_grand_potential(
    record: VaspConstantPotentialRecord,
    target_mu: float,
) -> float:
    return float(record.energy) - float(target_mu) * float(record.electron_number)


def _geometry_trust_anchor(
    records: Sequence[VaspConstantPotentialRecord],
    physical_config: PhysicalConstraintConfig,
    grand_potential_tolerance: float = 1e-4,
) -> Optional[VaspConstantPotentialRecord]:
    valid = [
        record
        for record in records
        if record.positions is not None
        and record.forces is not None
        and abs(float(record.voltage_error))
        <= float(physical_config.voltage_tolerance)
    ]
    if not valid:
        return None
    target_mu = float(valid[-1].efermi_ref)
    lowest = min(_record_grand_potential(record, target_mu) for record in valid)
    near_lowest = [
        record
        for record in valid
        if _record_grand_potential(record, target_mu)
        <= lowest + float(grand_potential_tolerance)
    ]
    return min(near_lowest, key=lambda record: float(record.max_force))


def _geometry_acceptance(
    records: Sequence[VaspConstantPotentialRecord],
    physical_config: PhysicalConstraintConfig,
    grand_potential_tolerance: float,
) -> Optional[dict[str, Any]]:
    valid = [
        record
        for record in records
        if record.positions is not None
        and record.forces is not None
        and abs(float(record.voltage_error))
        <= float(physical_config.voltage_tolerance)
    ]
    if len(valid) < 2:
        return None
    previous = _geometry_trust_anchor(
        valid[:-1], physical_config, grand_potential_tolerance
    )
    if previous is None:
        return None
    current = valid[-1]
    target_mu = float(current.efermi_ref)
    previous_omega = _record_grand_potential(previous, target_mu)
    current_omega = _record_grand_potential(current, target_mu)
    delta = current_omega - previous_omega
    tolerance = float(grand_potential_tolerance)
    accepted = delta < -tolerance or (
        abs(delta) <= tolerance
        and float(current.max_force) < float(previous.max_force)
    )
    return {
        "accepted": bool(accepted),
        "target_mu": target_mu,
        "grand_potential": current_omega,
        "anchor_grand_potential": previous_omega,
        "delta_grand_potential": delta,
        "max_force": float(current.max_force),
        "anchor_max_force": float(previous.max_force),
    }


def _repeats_real_point(
    records: Sequence[VaspConstantPotentialRecord],
    flat_positions: np.ndarray,
    electron_number: float,
) -> bool:
    return any(
        record.positions is not None
        and abs(float(record.electron_number) - float(electron_number)) <= 1e-8
        and np.max(
            np.abs(
                np.asarray(record.positions, dtype=float).reshape(-1)
                - np.asarray(flat_positions, dtype=float).reshape(-1)
            )
        )
        <= 1e-6
        for record in records
    )


def _geometry_trust_radius(
    records: Sequence[VaspConstantPotentialRecord],
    source_dir: Path,
    physical_config: PhysicalConstraintConfig,
    gp_config: VaspGPGeometryProposalConfig,
) -> float:
    base = float(gp_config.geometry_trust_radius)
    previous = base
    current_iteration = int(source_dir.name.split("_", 1)[1])
    for iteration in range(current_iteration, -1, -1):
        directory = _loop_iter_dir(source_dir.parent, iteration)
        report_path = directory / "potentiostat_report.json"
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        block = report.get("gp_geometry") or report.get("force_descent_geometry")
        if block:
            previous = float(
                block.get("trust_radius", block.get("geometry_step_norm", base))
            )
            break
    acceptance = _geometry_acceptance(
        records, physical_config, gp_config.grand_potential_tolerance
    )
    if acceptance is not None:
        base = (
            min(1.25 * base, 1.25 * previous)
            if acceptance["accepted"]
            else 0.5 * previous
        )
    if physical_config.max_geometry_step is not None:
        base = min(base, float(physical_config.max_geometry_step))
    return base


def _prepare_force_descent_geometry_restart(
    records: Sequence[VaspConstantPotentialRecord],
    source_dir: Path,
    target_dir: Path,
    physical_config: PhysicalConstraintConfig,
    gp_config: VaspGPGeometryProposalConfig,
    restart_config: Optional[VaspRestartPreparationConfig],
    fallback_charge_proposal: Optional[PotentiostatStepProposal] = None,
) -> Optional[VaspRestartPreparation]:
    """Move the best voltage-valid geometry along its real DFT force."""

    if not records:
        return None
    last_record = records[-1]
    anchor = _geometry_trust_anchor(
        records, physical_config, gp_config.grand_potential_tolerance
    )
    if anchor is None:
        return None
    forces = np.asarray(anchor.forces, dtype=float).reshape(-1, 3)
    if float(anchor.max_force) <= float(physical_config.force_tolerance):
        return None
    active_dof_indices = _active_dof_indices_from_records([anchor], gp_config)
    flat_positions = np.asarray(anchor.positions, dtype=float).reshape(-1)
    flat_forces = forces.reshape(-1)
    active_forces = flat_forces[active_dof_indices]
    force_norm = float(np.linalg.norm(active_forces))
    if force_norm <= 0.0:
        return None
    trust_radius = _geometry_trust_radius(
        records, source_dir, physical_config, gp_config
    )
    if trust_radius <= 0.0:
        return None
    if fallback_charge_proposal is not None:
        next_nelect = float(fallback_charge_proposal.next_nelect)
        capacitance = float(fallback_charge_proposal.capacitance)
    else:
        next_nelect = float(last_record.electron_number)
        capacitance = estimate_constrained_capacitance(
            records,
            physical_config,
            fallback=1.0,
        ).value
    min_step = max(1e-6, float(gp_config.min_geometry_step))
    for fraction in (1.0, 0.5, 0.25):
        step = active_forces / force_norm * trust_radius * fraction
        candidate_positions = flat_positions.copy()
        candidate_positions[active_dof_indices] += step
        if np.max(np.abs(step)) >= min_step and not _repeats_real_point(
            records, candidate_positions, next_nelect
        ):
            break
    else:
        return None
    candidate_atoms = ArrayAtoms(
        candidate_positions.reshape(np.asarray(anchor.positions).shape)
    )
    proposal = PotentiostatStepProposal(
        next_nelect=next_nelect,
        current_nelect=float(last_record.electron_number),
        voltage_error=float(last_record.voltage_error),
        efermi_error=float(last_record.efermi - last_record.efermi_ref),
        capacitance=float(capacitance),
        damping=1.0,
        max_delta_ne=float(physical_config.max_delta_ne),
        raw_step=float(next_nelect - last_record.electron_number),
        clipped_step=float(next_nelect - last_record.electron_number),
        oscillation_detected=False,
        converged=False,
        used_fallback_capacitance=False,
        reason="force-descent geometry fallback",
    )
    preparation = prepare_damped_potentiostat_restart(
        source_dir,
        target_dir,
        proposal,
        config=restart_config,
    )
    _replace_poscar_positions(
        preparation.poscar_path,
        candidate_atoms.get_positions(),
    )
    geometry_step_norm = float(np.linalg.norm(step))
    max_coordinate_step = float(np.max(np.abs(step))) if step.size else 0.0
    active_atoms = sorted({int(index // 3) for index in active_dof_indices})
    report = json.loads(preparation.report_path.read_text(encoding="utf-8"))
    report["force_descent_geometry"] = {
        "enabled": True,
        "geometry_anchor": "best_voltage_valid",
        "active_atom_indices": active_atoms,
        "active_dof_indices": [int(index) for index in active_dof_indices],
        "anchor_max_force": float(anchor.max_force),
        "current_max_force": float(last_record.max_force),
        "trust_radius": float(trust_radius),
        "geometry_step_norm": geometry_step_norm,
        "max_coordinate_step": max_coordinate_step,
        "voltage_error": float(anchor.voltage_error),
    }
    report["geometry_acceptance"] = _geometry_acceptance(
        records, physical_config, gp_config.grand_potential_tolerance
    )
    preparation.report_path.write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return preparation


def _prepare_gp_geometry_restart(
    records: Sequence[VaspConstantPotentialRecord],
    shared_records: Sequence[VaspConstantPotentialRecord],
    source_dir: Path,
    target_dir: Path,
    physical_config: PhysicalConstraintConfig,
    gp_config: VaspGPGeometryProposalConfig,
    restart_config: Optional[VaspRestartPreparationConfig],
    fallback_charge_proposal: Optional[PotentiostatStepProposal] = None,
) -> Optional[VaspRestartPreparation]:
    if not gp_config.enabled:
        return None
    reference = PotentialReference(kind="VACUUM")
    current_samples = _records_to_gp_samples(records, reference)
    shared_samples = _records_to_gp_samples(shared_records, reference)
    last_record = records[-1]
    if last_record.positions is None or last_record.forces is None:
        return None
    target_mu = float(last_record.efermi_ref)

    profiled_current = _profile_grand_potential_samples(
        current_samples, target_mu, reference
    )
    profiled_shared = _profile_grand_potential_samples(
        shared_samples, target_mu, reference
    )
    shared_budget = min(len(profiled_shared), int(gp_config.max_training_samples) // 2)
    current_budget = int(gp_config.max_training_samples) - shared_budget
    combined = [
        *(profiled_shared[-shared_budget:] if shared_budget else []),
        *profiled_current[-current_budget:],
    ]
    unique = {
        np.round(sample.atoms.get_positions(), 6).tobytes(): sample
        for sample in combined
    }
    samples = list(unique.values())
    if len(samples) < int(gp_config.min_samples):
        return None
    geometry_anchor_record = _geometry_trust_anchor(
        records, physical_config, gp_config.grand_potential_tolerance
    )
    if geometry_anchor_record is None:
        return None
    geometry_anchor_label = "best_voltage_valid"
    if bool(gp_config.restart_geometry_from_initial):
        first_record = records[0]
        if first_record.positions is not None and first_record.forces is not None:
            geometry_anchor_record = first_record
            geometry_anchor_label = "initial"
    active_dof_indices = _active_dof_indices_from_records(
        [geometry_anchor_record], gp_config
    )
    x0_geom = np.asarray(geometry_anchor_record.positions, dtype=float).reshape(-1)[
        active_dof_indices
    ]
    target_voltage = -float(last_record.efermi_ref)
    surrogate_kwargs = {
        "single_width": True,
        **dict(gp_config.surrogate_kwargs),
    }
    surrogate = ConstantPotentialGPSurrogate.from_samples(
        samples,
        active_dof_indices=active_dof_indices,
        baseline=gp_config.mlp_baseline,
        reference_atoms=ArrayAtoms(
            np.asarray(geometry_anchor_record.positions, dtype=float)
        ),
        **surrogate_kwargs,
    )
    def predict_geometry(geometry: Sequence[float]) -> ConstantPotentialPrediction:
        return surrogate.predict_vector(
            np.concatenate([np.asarray(geometry, dtype=float).reshape(-1), [0.0]])
        )

    radius = _geometry_trust_radius(records, source_dir, physical_config, gp_config)
    anchor_prediction = predict_geometry(x0_geom)
    direction = np.asarray(anchor_prediction.forces, dtype=float).reshape(-1)
    direction_norm = float(np.linalg.norm(direction))
    if radius <= 0.0 or direction_norm <= 0.0:
        return None
    direction /= direction_norm
    if fallback_charge_proposal is not None:
        next_nelect = float(fallback_charge_proposal.next_nelect)
        capacitance = float(fallback_charge_proposal.capacitance)
    else:
        next_nelect = float(last_record.electron_number)
        capacitance = estimate_constrained_capacitance(
            records, physical_config, fallback=1.0
        ).value
    trials = []
    for fraction in (0.25, 0.5, 1.0):
        trial_geometry = x0_geom + fraction * radius * direction
        trial_prediction = predict_geometry(trial_geometry)
        if (
            gp_config.max_uncertainty is not None
            and trial_prediction.uncertainty > float(gp_config.max_uncertainty)
        ) or (
            gp_config.path_uncertainty_stop is not None
            and trial_prediction.uncertainty
            > float(gp_config.path_uncertainty_stop) + 1e-12
        ):
            continue
        trial_atoms = _candidate_atoms_from_x(
            ArrayAtoms(np.asarray(geometry_anchor_record.positions, dtype=float)),
            np.concatenate([trial_geometry, [0.0]]),
            active_dof_indices=active_dof_indices,
        )
        if not _repeats_real_point(
            records, trial_atoms.get_positions().reshape(-1), next_nelect
        ):
            trials.append((trial_prediction.max_force, trial_prediction.uncertainty,
                           trial_geometry, trial_prediction, trial_atoms))
    if not trials:
        return None
    _, _, geometry, prediction, candidate_atoms = min(
        trials, key=lambda trial: (float(trial[0]), float(trial[1]))
    )
    geometry_delta = geometry - x0_geom
    allowed = max(
        float(physical_config.force_tolerance),
        float(gp_config.max_predicted_force_ratio)
        * float(geometry_anchor_record.max_force),
    )
    if bool(gp_config.reject_if_predicted_force_worse) and prediction.max_force > allowed:
        return None
    path_uncertainty_boundary = (
        gp_config.path_uncertainty_stop is not None
        and prediction.uncertainty
        >= float(gp_config.path_uncertainty_stop) - 1e-10
    )
    geometry_step_norm = float(np.linalg.norm(geometry_delta))
    max_coordinate_step = (
        float(np.max(np.abs(geometry_delta))) if geometry_delta.size else 0.0
    )
    if (
        max_coordinate_step < max(1e-4, float(gp_config.min_geometry_step))
        and float(geometry_anchor_record.max_force)
        > float(physical_config.force_tolerance)
    ):
        return None
    reason = (
        "GP grand-potential uncertainty-boundary update"
        if path_uncertainty_boundary
        else "GP profiled grand-potential geometry update"
    )
    electron_step = float(next_nelect - last_record.electron_number)
    proposal = PotentiostatStepProposal(
        next_nelect=float(next_nelect),
        current_nelect=float(last_record.electron_number),
        voltage_error=float(last_record.voltage_error),
        efermi_error=float(last_record.efermi - last_record.efermi_ref),
        capacitance=float(capacitance),
        damping=1.0,
        max_delta_ne=float(physical_config.max_delta_ne),
        raw_step=float(next_nelect - last_record.electron_number),
        clipped_step=float(next_nelect - last_record.electron_number),
        oscillation_detected=False,
        converged=False,
        used_fallback_capacitance=False,
        reason=reason,
    )
    preparation = prepare_damped_potentiostat_restart(
        source_dir,
        target_dir,
        proposal,
        config=restart_config,
    )
    _replace_poscar_positions(
        preparation.poscar_path,
        candidate_atoms.get_positions(),
    )
    report = json.loads(preparation.report_path.read_text(encoding="utf-8"))
    active_atoms = sorted({int(index // 3) for index in active_dof_indices})
    report["gp_geometry"] = {
        "enabled": True,
        "mlp_delta_baseline": bool(gp_config.mlp_baseline is not None),
        "active_atom_indices": active_atoms,
        "active_dof_indices": [int(index) for index in active_dof_indices],
        "target_voltage": float(target_voltage),
        "profiled_grand_potential": True,
        "predicted_voltage": None,
        "predicted_voltage_error": None,
        "predicted_max_force": float(prediction.max_force),
        "uncertainty": float(prediction.uncertainty),
        "path_uncertainty_stop": path_uncertainty_boundary,
        "path_uncertainty_stop_threshold": (
            None
            if gp_config.path_uncertainty_stop is None
            else float(gp_config.path_uncertainty_stop)
        ),
        "dudne": None,
        "capacitance": float(capacitance),
        "geometry_step_norm": geometry_step_norm,
        "max_coordinate_step": max_coordinate_step,
        "trust_radius": float(radius),
        "anchor_max_force": float(geometry_anchor_record.max_force),
        "electron_step": electron_step,
        "charge_fallback": True,
        "charge_fallback_reason": "electron number handled by physical potentiostat",
        "loss": float(prediction.energy),
        "optimizer_success": True,
        "optimizer_message": "three-point force trust region",
        "trust_region_trials": int(len(trials)),
        "training_samples": int(len(samples)),
        "current_training_records": int(len(current_samples)),
        "shared_training_records": int(len(shared_records)),
        "shared_training_samples": int(shared_budget),
        "shared_training_loop_roots": [
            str(path) for path in gp_config.shared_training_loop_roots
        ],
        "geometry_anchor": geometry_anchor_label,
    }
    report["geometry_acceptance"] = _geometry_acceptance(
        records, physical_config, gp_config.grand_potential_tolerance
    )
    preparation.report_path.write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return preparation


def _prepare_gp_charge_restart(
    records: Sequence[VaspConstantPotentialRecord],
    shared_records: Sequence[VaspConstantPotentialRecord],
    source_dir: Path,
    target_dir: Path,
    physical_config: PhysicalConstraintConfig,
    gp_config: VaspGPGeometryProposalConfig,
    restart_config: Optional[VaspRestartPreparationConfig],
    fallback_charge_proposal: Optional[PotentiostatStepProposal],
) -> Optional[VaspRestartPreparation]:
    if not gp_config.enabled or fallback_charge_proposal is None:
        return None
    reference = PotentialReference(kind="VACUUM")
    current_samples, _shared_samples, samples, shared_budget = _gp_training_samples(
        records,
        shared_records,
        reference,
        gp_config,
    )
    if len(samples) < int(gp_config.min_samples):
        return None
    last_record = records[-1]
    if last_record.positions is None or last_record.forces is None:
        return None
    active_dof_indices = _active_dof_indices_from_records(records, gp_config)
    x0_geom = np.asarray(last_record.positions, dtype=float).reshape(-1)[
        active_dof_indices
    ]
    x0 = np.concatenate([x0_geom, [float(last_record.electron_number)]])
    target_voltage = -float(last_record.efermi_ref)
    surrogate = ConstantPotentialGPSurrogate.from_samples(
        samples,
        active_dof_indices=active_dof_indices,
        baseline=gp_config.mlp_baseline,
        reference_atoms=ArrayAtoms(np.asarray(last_record.positions, dtype=float)),
        **dict(gp_config.surrogate_kwargs),
    )
    ne_bounds = _gp_geometry_bounds(x0, physical_config, gp_config)[-1]
    objective = ConstantPotentialObjectiveConfig(
        target_voltage=target_voltage,
        lambda_voltage=float(gp_config.objective_lambda_voltage),
        lambda_uncertainty=float(gp_config.objective_lambda_uncertainty),
        lambda_capacitance=float(gp_config.objective_lambda_capacitance),
        bounds=None,
        max_uncertainty=(
            float(gp_config.max_uncertainty)
            if gp_config.max_uncertainty is not None
            else float(physical_config.uncertainty_tolerance)
        ),
    )
    optimizer = ConstantPotentialOptimizer(
        surrogate,
        objective,
        physical_constraints=physical_config,
    )
    result = _optimize_fixed_geometry_ne(
        optimizer,
        x0,
        ne_bounds,
        maxiter=int(gp_config.optimizer_maxiter),
    )
    if not np.all(np.isfinite(result.x)):
        return None
    x_phys = x0.copy()
    x_phys[-1] = float(fallback_charge_proposal.next_nelect)
    physical_prediction = surrogate.predict_vector(x_phys)
    physical_voltage_error = float(physical_prediction.voltage - target_voltage)
    gp_voltage_error = float(result.prediction.voltage - target_voltage)
    uncertainty_limit = (
        float(gp_config.max_uncertainty)
        if gp_config.max_uncertainty is not None
        else float(physical_config.uncertainty_tolerance)
    )
    rejection_reasons: list[str] = []
    if result.dudne >= 0.0:
        rejection_reasons.append("non-negative GP dU/dN")
    if result.prediction.uncertainty > uncertainty_limit:
        rejection_reasons.append("GP uncertainty exceeds tolerance")
    if abs(gp_voltage_error) >= abs(float(last_record.voltage_error)):
        rejection_reasons.append("GP charge does not improve the latest voltage residual")
    if abs(gp_voltage_error) > abs(physical_voltage_error):
        rejection_reasons.append("physical charge proposal has lower GP-predicted residual")
    selected = len(rejection_reasons) == 0
    if selected:
        next_nelect = float(result.x[-1])
        capacitance = _capacitance_from_dudne(result.dudne)
        reason = "GP fixed-geometry charge update"
        raw_step = float(next_nelect - last_record.electron_number)
        used_fallback_capacitance = False
    else:
        next_nelect = float(fallback_charge_proposal.next_nelect)
        capacitance = float(fallback_charge_proposal.capacitance)
        reason = "physical charge update after GP charge rejection"
        raw_step = float(next_nelect - last_record.electron_number)
        used_fallback_capacitance = bool(
            fallback_charge_proposal.used_fallback_capacitance
        )
    proposal = PotentiostatStepProposal(
        next_nelect=float(next_nelect),
        current_nelect=float(last_record.electron_number),
        voltage_error=float(last_record.voltage_error),
        efermi_error=float(last_record.efermi - last_record.efermi_ref),
        capacitance=float(capacitance),
        damping=1.0 if selected else float(fallback_charge_proposal.damping),
        max_delta_ne=float(physical_config.max_delta_ne),
        raw_step=raw_step,
        clipped_step=raw_step,
        oscillation_detected=bool(
            False if selected else fallback_charge_proposal.oscillation_detected
        ),
        converged=False,
        used_fallback_capacitance=used_fallback_capacitance,
        reason=reason,
    )
    preparation = prepare_damped_potentiostat_restart(
        source_dir,
        target_dir,
        proposal,
        config=restart_config,
    )
    report = json.loads(preparation.report_path.read_text(encoding="utf-8"))
    active_atoms = sorted({int(index // 3) for index in active_dof_indices})
    report["gp_charge"] = {
        "enabled": True,
        "selected": bool(selected),
        "rejection_reasons": rejection_reasons,
        "active_atom_indices": active_atoms,
        "active_dof_indices": [int(index) for index in active_dof_indices],
        "target_voltage": float(target_voltage),
        "predicted_voltage": float(result.prediction.voltage),
        "predicted_voltage_error": gp_voltage_error,
        "predicted_max_force": float(result.prediction.max_force),
        "uncertainty": float(result.prediction.uncertainty),
        "dudne": float(result.dudne),
        "capacitance": _finite_or_none(_capacitance_from_dudne(result.dudne)),
        "electron_step": float(result.x[-1] - x0[-1]),
        "physical_next_nelect": float(fallback_charge_proposal.next_nelect),
        "physical_predicted_voltage_error": physical_voltage_error,
        "physical_reason": str(fallback_charge_proposal.reason),
        "loss": float(result.loss),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "training_samples": int(len(samples)),
        "current_training_records": int(len(current_samples)),
        "shared_training_records": int(len(shared_records)),
        "shared_training_samples": int(shared_budget),
        "shared_training_loop_roots": [
            str(path) for path in gp_config.shared_training_loop_roots
        ],
    }
    preparation.report_path.write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return preparation


def prepare_vasp_constant_potential_next_step(
    source_dir: str | Path,
    target_dir: str | Path,
    physical_config: Optional[PhysicalConstraintConfig] = None,
    controller_config: Optional[DampedPotentiostatConfig] = None,
    restart_config: Optional[VaspRestartPreparationConfig] = None,
    outcar_name: str = "OUTCAR",
    force_restart: bool = False,
) -> VaspConstantPotentialWorkflowResult:
    """Parse a VASPsol++ run and prepare the next damped restart if needed."""

    source = Path(source_dir).expanduser()
    target = Path(target_dir).expanduser()
    outcar = source / outcar_name if source.is_dir() else source
    actual_source = source if source.is_dir() else source.parent
    records = parse_vasp_constant_potential_outcar(outcar)
    if not records:
        raise RuntimeError(f"no constant-potential records found in {outcar}")
    decision = decide_vasp_constant_potential_restart(
        records,
        physical_config=physical_config,
        controller_config=controller_config,
    )
    if not decision.should_restart and not force_restart:
        return VaspConstantPotentialWorkflowResult(
            source_dir=actual_source,
            outcar_path=outcar,
            target_dir=target,
            decision=decision,
            preparation=None,
        )
    proposal = decision.proposal
    if proposal is None:
        proposal = decision.replay_report.last_proposal
    if proposal is None:
        raise RuntimeError("adaptive controller did not produce a NELECT proposal")
    preparation = prepare_damped_potentiostat_restart(
        actual_source,
        target,
        proposal,
        config=restart_config,
    )
    return VaspConstantPotentialWorkflowResult(
        source_dir=actual_source,
        outcar_path=outcar,
        target_dir=target,
        decision=decision,
        preparation=preparation,
    )


def _loop_iter_dir(loop_root: Path, iteration: int) -> Path:
    return loop_root / f"iter_{int(iteration):03d}"


def _parse_loop_constant_potential_records(
    loop_root: Path,
    current_iteration: int,
    outcar_name: str,
) -> list[VaspConstantPotentialRecord]:
    records: list[VaspConstantPotentialRecord] = []
    for iteration in range(int(current_iteration) + 1):
        iter_dir = _loop_iter_dir(loop_root, iteration)
        outcar = iter_dir / outcar_name
        if not outcar.exists():
            continue
        records.extend(
            _loop_iteration_constant_potential_records(iter_dir, outcar_name)
        )
    return records


def _read_incar_nelect(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        comment_positions = [
            pos for marker in ("!", "#") if (pos := line.find(marker)) >= 0
        ]
        clean = line if not comment_positions else line[: min(comment_positions)]
        match = _GLOBAL_NELECT_RE.search(clean)
        if match:
            return float(match.group("nelect"))
    return None


def _read_incar_efermi_ref(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    match = _GLOBAL_EFERMI_REF_RE.search(text)
    return None if match is None else float(match.group("ref"))


def _read_report_next_nelect(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        return None
    value = data.get("next_nelect")
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return value


def _loop_iteration_constant_potential_records(
    iter_dir: Path,
    outcar_name: str,
) -> list[VaspConstantPotentialRecord]:
    outcar = iter_dir / outcar_name
    records = parse_vasp_constant_potential_outcar(outcar)
    exact_nelect = _read_incar_nelect(iter_dir / "INCAR")
    if exact_nelect is None:
        exact_nelect = _read_report_next_nelect(
            iter_dir / "potentiostat_report.json",
        )
    if exact_nelect is None:
        return records
    corrected: list[VaspConstantPotentialRecord] = []
    for record in records:
        if record.suggested_electron_number is not None:
            corrected.append(record)
        else:
            corrected.append(replace(record, electron_number=float(exact_nelect)))
    return corrected


def _parse_available_loop_constant_potential_records(
    loop_root: Path,
    outcar_name: str,
) -> list[VaspConstantPotentialRecord]:
    direct_outcar = loop_root / outcar_name
    if direct_outcar.exists():
        return parse_vasp_constant_potential_outcar(direct_outcar)
    state_path = loop_root / "constant_potential_loop_state.json"
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            current_iteration = int(state.get("current_iteration", -1))
        except (json.JSONDecodeError, TypeError, ValueError):
            current_iteration = -1
        if current_iteration >= 0:
            return _parse_loop_constant_potential_records(
                loop_root,
                current_iteration,
                outcar_name,
            )
    iterations: list[int] = []
    for child in loop_root.glob("iter_*"):
        if not child.is_dir() or not (child / outcar_name).exists():
            continue
        try:
            iterations.append(int(child.name.split("_", 1)[1]))
        except (IndexError, ValueError):
            continue
    records: list[VaspConstantPotentialRecord] = []
    for iteration in sorted(iterations):
        records.extend(
            _loop_iteration_constant_potential_records(
                _loop_iter_dir(loop_root, iteration),
                outcar_name,
            )
        )
    return records


def _collect_shared_gp_training_records(
    loop_root: Path,
    gp_config: VaspGPGeometryProposalConfig,
    outcar_name: str,
) -> list[VaspConstantPotentialRecord]:
    max_per_loop = int(gp_config.max_shared_training_samples)
    if max_per_loop <= 0:
        return []
    current_resolved = loop_root.resolve()
    records: list[VaspConstantPotentialRecord] = []
    for root_value in gp_config.shared_training_loop_roots:
        shared_root = Path(str(root_value)).expanduser()
        if not shared_root.is_absolute():
            shared_root = (loop_root.parent / shared_root).resolve()
        if not shared_root.exists() or not shared_root.is_dir():
            continue
        if shared_root.resolve() == current_resolved:
            continue
        shared_records = _parse_available_loop_constant_potential_records(
            shared_root,
            outcar_name,
        )
        records.extend(shared_records[-max_per_loop:])
    return records


def _write_loop_state(state: VaspConstantPotentialLoopState) -> None:
    state.state_path.write_text(
        json.dumps(state.to_dict(), allow_nan=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def initialize_vasp_constant_potential_loop(
    initial_dir: str | Path,
    loop_root: str | Path,
    restart_config: Optional[VaspRestartPreparationConfig] = None,
) -> VaspConstantPotentialLoopState:
    """Create ``iter_000`` for a damped VASPsol++ outer-loop workflow."""

    source = Path(initial_dir).expanduser()
    root = Path(loop_root).expanduser()
    if not source.is_dir():
        raise FileNotFoundError(f"initial_dir does not exist: {source}")
    iter0 = _loop_iter_dir(root, 0)
    cfg = restart_config or VaspRestartPreparationConfig()
    if iter0.exists() and not cfg.overwrite:
        raise FileExistsError(f"loop iteration already exists: {iter0}")
    root.mkdir(parents=True, exist_ok=True)
    if iter0.exists():
        shutil.rmtree(iter0)
    shutil.copytree(source, iter0)
    _remove_stale_wavefunction_files_without_chgcar(iter0, cfg)
    incar_path = iter0 / "INCAR"
    if not incar_path.exists():
        raise FileNotFoundError(f"missing INCAR: {incar_path}")
    incar_text = incar_path.read_text(encoding="utf-8", errors="replace")
    incar_text = _apply_vaspsol_constant_potential_incar_controls(incar_text, cfg)
    reused_wavefunction = bool(cfg.reuse_wavefunction and (iter0 / "CHGCAR").exists())
    incar_text = _apply_wavefunction_incar_controls(
        incar_text,
        reused_wavefunction,
        cfg,
    )
    incar_path.write_text(
        _apply_single_point_incar_controls(incar_text, cfg),
        encoding="utf-8",
    )
    state = VaspConstantPotentialLoopState(
        loop_root=root,
        current_iteration=0,
        current_dir=iter0,
        converged=False,
        next_dir=iter0,
        state_path=root / "constant_potential_loop_state.json",
        history=[
            {
                "iteration": 0,
                "prepared_dir": str(iter0),
                "source_dir": str(source),
                "action": "initialized",
            }
        ],
    )
    _write_loop_state(state)
    return state


def advance_vasp_constant_potential_loop(
    loop_root: str | Path,
    physical_config: Optional[PhysicalConstraintConfig] = None,
    controller_config: Optional[DampedPotentiostatConfig] = None,
    restart_config: Optional[VaspRestartPreparationConfig] = None,
    gp_geometry_config: Optional[VaspGPGeometryProposalConfig] = None,
    outcar_name: str = "OUTCAR",
) -> VaspConstantPotentialLoopState:
    """Advance a damped VASPsol++ loop by inspecting the latest iteration."""

    root = Path(loop_root).expanduser()
    state_path = root / "constant_potential_loop_state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"missing loop state: {state_path}")
    data = json.loads(state_path.read_text(encoding="utf-8"))
    current_iteration = int(data["current_iteration"])
    current_dir = _loop_iter_dir(root, current_iteration)
    outcar = current_dir / outcar_name
    if not outcar.exists():
        raise FileNotFoundError(f"missing OUTCAR for current iteration: {outcar}")
    next_iteration = current_iteration + 1
    next_dir = _loop_iter_dir(root, next_iteration)
    records = _parse_loop_constant_potential_records(
        root,
        current_iteration,
        outcar_name,
    )
    if not records:
        raise RuntimeError(f"no constant-potential records found in {root}")
    pcfg = physical_config or PhysicalConstraintConfig()
    decision = decide_vasp_constant_potential_restart(
        records,
        physical_config=pcfg,
        controller_config=controller_config,
    )
    preparation: Optional[VaspRestartPreparation] = None
    gp_cfg = gp_geometry_config or VaspGPGeometryProposalConfig(enabled=False)
    force_needs_restart = float(decision.constraint_report.max_force) > float(
        pcfg.force_tolerance
    )
    voltage_needs_restart = (
        abs(float(decision.constraint_report.voltage_error))
        > float(pcfg.voltage_tolerance)
    )
    fallback_charge_proposal = decision.proposal
    if fallback_charge_proposal is None:
        fallback_charge_proposal = decision.replay_report.last_proposal
    if gp_cfg.enabled and force_needs_restart and not voltage_needs_restart:
        try:
            shared_records = _collect_shared_gp_training_records(
                root,
                gp_cfg,
                outcar_name,
            )
            preparation = _prepare_gp_geometry_restart(
                records,
                shared_records,
                current_dir,
                next_dir,
                pcfg,
                gp_cfg,
                restart_config,
                fallback_charge_proposal=fallback_charge_proposal,
            )
        except Exception:
            preparation = None
    if (
        preparation is None
        and gp_cfg.enabled
        and force_needs_restart
        and not voltage_needs_restart
    ):
        preparation = _prepare_force_descent_geometry_restart(
            records,
            current_dir,
            next_dir,
            pcfg,
            gp_cfg,
            restart_config,
            fallback_charge_proposal=fallback_charge_proposal,
        )
    if (
        preparation is None
        and gp_cfg.enabled
        and decision.should_restart
        and voltage_needs_restart
    ):
        try:
            shared_records = _collect_shared_gp_training_records(
                root,
                gp_cfg,
                outcar_name,
            )
            preparation = _prepare_gp_charge_restart(
                records,
                shared_records,
                current_dir,
                next_dir,
                pcfg,
                gp_cfg,
                restart_config,
                fallback_charge_proposal=fallback_charge_proposal,
            )
        except Exception:
            preparation = None
    geometry_stalled = bool(
        preparation is None
        and gp_cfg.enabled
        and force_needs_restart
        and not voltage_needs_restart
    )
    if preparation is None and decision.should_restart and not geometry_stalled:
        proposal = fallback_charge_proposal
        if proposal is None:
            raise RuntimeError("adaptive controller did not produce a NELECT proposal")
        preparation = prepare_damped_potentiostat_restart(
            current_dir,
            next_dir,
            proposal,
            config=restart_config,
        )
    history = list(data.get("history", []))
    if preparation is None:
        stopped = not bool(decision.converged)
        action = "stopped" if stopped else "converged"
        stop_reasons = [
            *decision.reasons,
            *(["geometry proposals stalled"] if geometry_stalled else []),
        ]
        stop_reason = (
            "; ".join(stop_reasons)
            if stopped
            else None
        )
        history.append(
            {
                "iteration": current_iteration,
                "source_dir": str(current_dir),
                "action": action,
                "prepared_dir": None,
                "reasons": stop_reasons,
            }
        )
        state = VaspConstantPotentialLoopState(
            loop_root=root,
            current_iteration=current_iteration,
            current_dir=current_dir,
            converged=bool(decision.converged),
            next_dir=None,
            state_path=state_path,
            history=history,
            stopped=stopped,
            stop_reason=stop_reason,
        )
    else:
        cleaned_wavefunction_files = _cleanup_source_wavefunction_files(
            current_dir,
            preparation.target_dir,
            restart_config or VaspRestartPreparationConfig(),
        )
        if cleaned_wavefunction_files:
            report_path = preparation.report_path
            if report_path.exists():
                report = json.loads(report_path.read_text(encoding="utf-8"))
                report["cleaned_source_wavefunction_files"] = list(
                    cleaned_wavefunction_files
                )
                report_path.write_text(
                    json.dumps(report, allow_nan=False, indent=2, sort_keys=True)
                    + "\n",
                    encoding="utf-8",
                )
        history.append(
            {
                "iteration": next_iteration,
                "source_dir": str(current_dir),
                "prepared_dir": str(preparation.target_dir),
                "action": "prepared_next",
                "next_nelect": float(preparation.next_nelect),
                "reasons": list(decision.reasons),
                "cleaned_source_wavefunction_files": list(
                    cleaned_wavefunction_files
                ),
            }
        )
        state = VaspConstantPotentialLoopState(
            loop_root=root,
            current_iteration=next_iteration,
            current_dir=preparation.target_dir,
            converged=False,
            next_dir=preparation.target_dir,
            state_path=state_path,
            history=history,
            stopped=False,
            stop_reason=None,
        )
    _write_loop_state(state)
    return state


def write_vasp_constant_potential_loop_script(
    loop_root: str | Path,
    script_path: str | Path,
    vasp_command: str,
    advance_command: str,
    max_iterations: int = 10,
) -> VaspConstantPotentialLoopScript:
    """Write an executable bash driver for repeated VASP -> loop-advance steps."""

    if int(max_iterations) <= 0:
        raise ValueError("max_iterations must be positive")
    if not str(vasp_command).strip():
        raise ValueError("vasp_command must be non-empty")
    if not str(advance_command).strip():
        raise ValueError("advance_command must be non-empty")
    root = Path(loop_root).expanduser()
    path = Path(script_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    root_q = shlex.quote(str(root))
    vasp_q = shlex.quote(str(vasp_command))
    advance_q = shlex.quote(str(advance_command))
    text = f"""#!/usr/bin/env bash
set -euo pipefail

LOOP_ROOT={root_q}
VASP_COMMAND={vasp_q}
ADVANCE_COMMAND={advance_q}
MAX_ITERATIONS={int(max_iterations)}
STATE_FILE="$LOOP_ROOT/constant_potential_loop_state.json"

read_state_field() {{
  python - "$STATE_FILE" "$1" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as handle:
    data = json.load(handle)
value = data.get(sys.argv[2])
if value is None:
    print("")
else:
    print(value)
PY
}}

archive_singlepoint() {{
  python - "$LOOP_ROOT" "$1" "$2" <<'PY'
import json
import re
import sys
from pathlib import Path

loop_root = Path(sys.argv[1])
run_dir = Path(sys.argv[2])
iteration = int(sys.argv[3])
outcar = run_dir / "OUTCAR"
if not outcar.exists():
    sys.exit(0)
text = outcar.read_text(errors="replace")
float_re = r"[-+]?(?:\\d+\\.\\d*|\\.\\d+|\\d+)(?:[Ee][-+]?\\d+)?"

def last_float(pattern):
    matches = list(re.finditer(pattern, text, re.IGNORECASE))
    if not matches:
        return None
    return float(matches[-1].group(1))

energy = last_float(r"free\\s+energy\\s+TOTEN\\s+=\\s+(%s)" % float_re)
elapsed = last_float(r"Elapsed\\s+time\\s+\\(sec\\)\\s*:\\s*(%s)" % float_re)
efermi_matches = list(
    re.finditer(
        r"EFERMI\\s+=\\s+(%s)\\s+EFERMI_ref\\s+=\\s+(%s)"
        % (float_re, float_re),
        text,
        re.IGNORECASE,
    )
)
nelect_matches = list(
    re.finditer(
        r"NELECT\\s+=\\s+(%s)\\s+new\\s+NELECT\\s+=\\s+(%s)"
        % (float_re, float_re),
        text,
        re.IGNORECASE,
    )
)
capacitance = last_float(r"capacitance\\s+=\\s+(%s)" % float_re)
max_force = None
raw_max_force = None
force_rows = []
lines = text.splitlines()

def selective_mask():
    for name in ("CONTCAR", "POSCAR"):
        path = run_dir / name
        if not path.exists() or path.stat().st_size == 0:
            continue
        poscar_lines = path.read_text(errors="replace").splitlines()
        if len(poscar_lines) < 8:
            continue
        idx = 5
        try:
            counts = [int(value) for value in poscar_lines[idx].split()]
        except ValueError:
            idx += 1
            if idx >= len(poscar_lines):
                continue
            try:
                counts = [int(value) for value in poscar_lines[idx].split()]
            except ValueError:
                continue
        natoms = sum(counts)
        dyn_idx = idx + 1
        if dyn_idx >= len(poscar_lines):
            continue
        if not poscar_lines[dyn_idx].strip().lower().startswith("s"):
            return None
        start = dyn_idx + 2
        if len(poscar_lines) < start + natoms:
            return None
        mask = []
        for row in poscar_lines[start : start + natoms]:
            parts = row.split()
            if len(parts) < 6:
                return None
            mask.append([part.upper().startswith("T") for part in parts[3:6]])
        return mask
    return None

for index, line in enumerate(lines):
    if "POSITION" not in line or "TOTAL-FORCE" not in line:
        continue
    rows = []
    for force_line in lines[index + 1:]:
        stripped = force_line.strip()
        if not stripped or set(stripped) <= {{"-"}}:
            if rows:
                break
            continue
        parts = stripped.split()
        if len(parts) < 6:
            break
        try:
            rows.append([float(value) for value in parts[:6]])
        except ValueError:
            break
    if rows:
        force_rows = rows
if force_rows:
    raw_max_force = max(
        (row[3] ** 2 + row[4] ** 2 + row[5] ** 2) ** 0.5
        for row in force_rows
    )
    mask = selective_mask()
    if mask is not None and len(mask) == len(force_rows) and any(any(row) for row in mask):
        max_force = max(
            sum((force_rows[i][3 + j] if mask[i][j] else 0.0) ** 2 for j in range(3)) ** 0.5
            for i in range(len(force_rows))
        )
    else:
        max_force = raw_max_force
efermi = efermi_ref = voltage_error = None
if efermi_matches:
    efermi = float(efermi_matches[-1].group(1))
    efermi_ref = float(efermi_matches[-1].group(2))
    voltage_error = -(efermi - efermi_ref)
electron_number = suggested_electron_number = None
if nelect_matches:
    electron_number = float(nelect_matches[-1].group(1))
    suggested_electron_number = float(nelect_matches[-1].group(2))
record = {{
    "iteration": iteration,
    "run_dir": str(run_dir),
    "outcar": str(outcar),
    "outcar_size_bytes": outcar.stat().st_size,
    "ionic_steps": text.count("TOTAL-FORCE"),
    "constant_potential_records": max(len(efermi_matches), len(nelect_matches)),
    "elapsed_time_s": elapsed,
    "energy": energy,
    "efermi": efermi,
    "efermi_ref": efermi_ref,
    "voltage_error": voltage_error,
    "max_force": max_force,
    "raw_max_force": raw_max_force,
    "electron_number": electron_number,
    "suggested_electron_number": suggested_electron_number,
    "capacitance": capacitance,
}}
traj = loop_root / "singlepoint_traj.jsonl"
with traj.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(record, sort_keys=True) + "\\n")
PY
}}

for ((ITER=0; ITER<MAX_ITERATIONS; ITER++)); do
  if [[ ! -f "$STATE_FILE" ]]; then
    echo "Missing loop state: $STATE_FILE" >&2
    exit 2
  fi
  STOPPED="$(read_state_field stopped)"
  if [[ "$STOPPED" == "True" || "$STOPPED" == "true" ]]; then
    STOP_REASON="$(read_state_field stop_reason)"
    echo "Loop stopped without physical convergence: $STOP_REASON" >&2
    exit 4
  fi
  CONVERGED="$(read_state_field converged)"
  if [[ "$CONVERGED" == "True" || "$CONVERGED" == "true" ]]; then
    echo "Loop already converged."
    exit 0
  fi
  CURRENT_DIR="$(read_state_field current_dir)"
  if [[ -z "$CURRENT_DIR" || ! -d "$CURRENT_DIR" ]]; then
    echo "Invalid current_dir in loop state: $CURRENT_DIR" >&2
    exit 2
  fi
  echo "Running VASP in $CURRENT_DIR"
  (
    cd "$CURRENT_DIR"
    eval "$VASP_COMMAND"
  )
  CURRENT_ITERATION="$(read_state_field current_iteration)"
  archive_singlepoint "$CURRENT_DIR" "$CURRENT_ITERATION"
  eval "$ADVANCE_COMMAND"
  STOPPED="$(read_state_field stopped)"
  if [[ "$STOPPED" == "True" || "$STOPPED" == "true" ]]; then
    STOP_REASON="$(read_state_field stop_reason)"
    echo "Loop stopped without physical convergence: $STOP_REASON" >&2
    exit 4
  fi
  CONVERGED="$(read_state_field converged)"
  if [[ "$CONVERGED" == "True" || "$CONVERGED" == "true" ]]; then
    echo "Loop converged."
    exit 0
  fi
done

echo "Reached MAX_ITERATIONS=$MAX_ITERATIONS without convergence." >&2
exit 3
"""
    path.write_text(text, encoding="utf-8")
    mode = path.stat().st_mode
    os.chmod(path, mode | 0o755)
    return VaspConstantPotentialLoopScript(
        path=path,
        loop_root=root,
        vasp_command=str(vasp_command),
        advance_command=str(advance_command),
        max_iterations=int(max_iterations),
    )


def write_vasp_constant_potential_simple_loop_script(
    loop_root: str | Path,
    script_path: str | Path,
    vasp_command: str,
    advance_command: str,
) -> VaspConstantPotentialLoopScript:
    """Write a short one-step VASP -> loop-advance helper script."""

    if not str(vasp_command).strip():
        raise ValueError("vasp_command must be non-empty")
    if not str(advance_command).strip():
        raise ValueError("advance_command must be non-empty")
    root = Path(loop_root).expanduser()
    path = Path(script_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    root_q = shlex.quote(str(root))
    vasp_q = shlex.quote(str(vasp_command))
    advance_q = shlex.quote(str(advance_command))
    text = f"""#!/usr/bin/env bash
set -euo pipefail

LOOP_ROOT={root_q}
VASP_COMMAND={vasp_q}
ADVANCE_COMMAND={advance_q}
STATE_FILE="$LOOP_ROOT/constant_potential_loop_state.json"

CURRENT_DIR="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["current_dir"])' "$STATE_FILE")"
echo "Running VASP in $CURRENT_DIR"
(
  cd "$CURRENT_DIR"
  eval "$VASP_COMMAND"
)

eval "$ADVANCE_COMMAND"
python -c 'import json,sys; s=json.load(open(sys.argv[1])); print("converged=", s.get("converged"), "stopped=", s.get("stopped"), "current_dir=", s.get("current_dir"))' "$STATE_FILE"
"""
    path.write_text(text, encoding="utf-8")
    mode = path.stat().st_mode
    os.chmod(path, mode | 0o755)
    return VaspConstantPotentialLoopScript(
        path=path,
        loop_root=root,
        vasp_command=str(vasp_command),
        advance_command=str(advance_command),
        max_iterations=1,
    )


def prepare_voltage_transfer_restart(
    source_dir: str | Path,
    target_dir: str | Path,
    target_efermi_ref: float,
    capacitance: Optional[float] = None,
    damping: float = 1.0,
    max_delta_ne: Optional[float] = None,
    bounds: Optional[tuple[float, float]] = None,
    restart_config: Optional[VaspRestartPreparationConfig] = None,
    outcar_name: str = "OUTCAR",
) -> VaspRestartPreparation:
    """Prepare a new voltage point using a local capacitance transfer guess."""

    source = Path(source_dir).expanduser()
    outcar = source / outcar_name if source.is_dir() else source
    actual_source = source if source.is_dir() else source.parent
    records = parse_vasp_constant_potential_outcar(outcar)
    if not records:
        raise RuntimeError(f"no constant-potential records found in {outcar}")
    last = records[-1]
    cap = (
        float(capacitance)
        if capacitance is not None
        else estimate_capacitance_from_records(
            records,
            fallback=last.capacitance or 1.0,
        )
    )
    current = (
        float(last.suggested_electron_number)
        if last.suggested_electron_number is not None
        else float(last.electron_number)
    )
    proposed = propose_nelect_for_target_efermi_ref(
        last,
        target_efermi_ref=target_efermi_ref,
        capacitance=cap,
        damping=damping,
        max_delta_ne=max_delta_ne,
        bounds=bounds,
    )
    raw_step = float(damping) * cap * (
        float(target_efermi_ref) - float(last.efermi_ref)
    )
    proposal = PotentiostatStepProposal(
        next_nelect=proposed,
        current_nelect=current,
        voltage_error=float(last.voltage_error),
        efermi_error=float(last.efermi - float(target_efermi_ref)),
        capacitance=cap,
        damping=float(damping),
        max_delta_ne=None if max_delta_ne is None else float(max_delta_ne),
        raw_step=float(raw_step),
        clipped_step=float(proposed - current),
        oscillation_detected=False,
        converged=False,
        used_fallback_capacitance=capacitance is None and last.capacitance is None,
        reason="voltage transfer from source EFERMI_ref",
    )
    prep = prepare_damped_potentiostat_restart(
        actual_source,
        target_dir,
        proposal,
        config=restart_config,
    )
    incar_text = prep.incar_path.read_text(encoding="utf-8", errors="replace")
    incar_text = set_incar_efermi_ref_text(
        incar_text,
        target_efermi_ref,
        precision=(restart_config or VaspRestartPreparationConfig()).nelect_precision,
    )
    prep.incar_path.write_text(incar_text, encoding="utf-8")

    report = json.loads(prep.report_path.read_text(encoding="utf-8"))
    report.update(
        {
            "source_efermi_ref": float(last.efermi_ref),
            "target_efermi_ref": float(target_efermi_ref),
            "transfer_delta_ne": float(proposed - current),
            "transfer_capacitance": cap,
            "transfer_source_outcar": str(outcar),
        }
    )
    prep.report_path.write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return prep


def _format_efermi_ref_dirname(value: float, prefix: str = "efermi_ref") -> str:
    rendered = f"{float(value):+.8f}"
    rendered = rendered.replace("+", "p").replace("-", "m").replace(".", "p")
    return f"{prefix}_{rendered}"


def prepare_voltage_sweep_restarts(
    source_dir: str | Path,
    output_root: str | Path,
    target_efermi_refs: Sequence[float],
    capacitance: Optional[float] = None,
    damping: float = 1.0,
    max_delta_ne: Optional[float] = None,
    bounds: Optional[tuple[float, float]] = None,
    restart_config: Optional[VaspRestartPreparationConfig] = None,
    outcar_name: str = "OUTCAR",
    manifest_filename: str = "voltage_sweep_manifest.json",
) -> VaspVoltageSweepPreparation:
    """Prepare transferred restart folders for a set of target voltages."""

    targets = [float(v) for v in target_efermi_refs]
    if not targets:
        raise ValueError("target_efermi_refs must contain at least one value")
    source = Path(source_dir).expanduser()
    outcar = source / outcar_name if source.is_dir() else source
    actual_source = source if source.is_dir() else source.parent
    transfer_source = actual_source if source.is_dir() else source
    root = Path(output_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    records = parse_vasp_constant_potential_outcar(outcar)
    if not records:
        raise RuntimeError(f"no constant-potential records found in {outcar}")
    last = records[-1]
    cap = (
        float(capacitance)
        if capacitance is not None
        else estimate_capacitance_from_records(
            records,
            fallback=last.capacitance or 1.0,
        )
    )
    cfg = restart_config or VaspRestartPreparationConfig()
    preparations: list[VaspRestartPreparation] = []
    manifest_targets: list[dict[str, Any]] = []
    used_names: set[str] = set()
    for target_ref in targets:
        name = _format_efermi_ref_dirname(target_ref)
        if name in used_names:
            raise ValueError(f"duplicate target directory name: {name}")
        used_names.add(name)
        target_dir = root / name
        prep = prepare_voltage_transfer_restart(
            transfer_source,
            target_dir,
            target_efermi_ref=target_ref,
            capacitance=cap,
            damping=damping,
            max_delta_ne=max_delta_ne,
            bounds=bounds,
            restart_config=cfg,
            outcar_name=outcar_name,
        )
        preparations.append(prep)
        manifest_targets.append(
            {
                "target_efermi_ref": target_ref,
                "target_dir": str(prep.target_dir),
                "next_nelect": float(prep.next_nelect),
                "incar_path": str(prep.incar_path),
                "poscar_path": str(prep.poscar_path),
                "report_path": str(prep.report_path),
            }
        )
    manifest_path = root / manifest_filename
    manifest = {
        "source_dir": str(actual_source),
        "source_outcar": str(outcar),
        "source_efermi_ref": float(last.efermi_ref),
        "source_nelect": (
            float(last.suggested_electron_number)
            if last.suggested_electron_number is not None
            else float(last.electron_number)
        ),
        "transfer_capacitance": cap,
        "damping": float(damping),
        "max_delta_ne": None if max_delta_ne is None else float(max_delta_ne),
        "targets": manifest_targets,
    }
    manifest_path.write_text(
        json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return VaspVoltageSweepPreparation(
        source_dir=actual_source,
        output_root=root,
        manifest_path=manifest_path,
        preparations=preparations,
        target_efermi_refs=targets,
    )


def _record_transfer_nelect(record: VaspConstantPotentialRecord) -> float:
    return float(
        record.suggested_electron_number
        if record.suggested_electron_number is not None
        else record.electron_number
    )


def generate_voltage_scan_targets(
    start: float,
    stop: float,
    step: float,
    precision: int = 8,
) -> list[float]:
    """Generate an inclusive voltage-scan target list."""

    start_value = float(start)
    stop_value = float(stop)
    step_value = float(step)
    if not np.isfinite(start_value) or not np.isfinite(stop_value):
        raise ValueError("start and stop must be finite")
    if not np.isfinite(step_value) or step_value == 0.0:
        raise ValueError("step must be a finite non-zero value")
    if int(precision) < 0:
        raise ValueError("precision must be non-negative")
    span = stop_value - start_value
    if span == 0.0:
        return [round(start_value, int(precision))]
    if span * step_value < 0.0:
        raise ValueError("step sign must move from start toward stop")

    tolerance = max(abs(step_value) * 1e-10, 10.0 ** (-(int(precision) + 2)))
    targets: list[float] = []
    value = start_value
    for _ in range(10001):
        if step_value > 0.0 and value > stop_value + tolerance:
            break
        if step_value < 0.0 and value < stop_value - tolerance:
            break
        rendered = round(value, int(precision))
        if not targets or rendered != targets[-1]:
            targets.append(rendered)
        value += step_value
    else:
        raise ValueError("voltage scan range produced too many targets")
    stop_rendered = round(stop_value, int(precision))
    if not targets or targets[-1] != stop_rendered:
        targets.append(stop_rendered)
    return targets


def _voltage_extrapolation_distance(
    target: float,
    source_min: float,
    source_max: float,
) -> float:
    target_value = float(target)
    if target_value < float(source_min):
        return float(source_min) - target_value
    if target_value > float(source_max):
        return target_value - float(source_max)
    return 0.0


def _finite_float_list(values: Sequence[float], name: str) -> list[float]:
    result = [float(value) for value in values]
    if any(not np.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _is_voltage_covered(
    target: float,
    completed: Sequence[float],
    tolerance: float,
) -> bool:
    return any(
        abs(float(target) - float(value)) <= float(tolerance)
        for value in completed
    )


def plan_progressive_voltage_sweep_targets(
    source_efermi_refs: Sequence[float],
    target_efermi_refs: Sequence[float],
    completed_tolerance: float = 1e-8,
) -> list[ProgressiveVoltageSweepStep]:
    """Order target voltages for nearest-neighbor progressive warm starts."""

    sources = _finite_float_list(source_efermi_refs, "source_efermi_refs")
    if not sources:
        raise ValueError("source_efermi_refs must contain at least one value")
    targets = _finite_float_list(target_efermi_refs, "target_efermi_refs")
    tolerance = abs(float(completed_tolerance))
    if not targets:
        return []

    seen_labels: set[str] = set()
    remaining: list[tuple[int, float]] = []
    for input_index, target in enumerate(targets):
        label = _format_efermi_ref_dirname(target)
        if label in seen_labels:
            raise ValueError(f"duplicate target directory name: {label}")
        seen_labels.add(label)
        if _is_voltage_covered(target, sources, tolerance):
            continue
        remaining.append((int(input_index), float(target)))

    completed = list(sources)
    steps: list[ProgressiveVoltageSweepStep] = []
    while remaining:
        span_min = min(completed)
        span_max = max(completed)

        def candidate_key(item: tuple[int, float]) -> tuple[float, float, int]:
            input_index, target = item
            distance = min(abs(float(target) - source) for source in completed)
            extrapolation = _voltage_extrapolation_distance(
                target,
                span_min,
                span_max,
            )
            return (
                round(float(distance), 12),
                round(float(extrapolation), 12),
                int(input_index),
            )

        input_index, target = min(remaining, key=candidate_key)
        remaining.remove((input_index, target))
        _nearest_index, nearest_source = min(
            enumerate(completed),
            key=lambda item: (round(abs(float(target) - item[1]), 12), item[0]),
        )
        distance = abs(float(target) - float(nearest_source))
        inside_span = _voltage_extrapolation_distance(target, span_min, span_max) == 0.0
        steps.append(
            ProgressiveVoltageSweepStep(
                step_index=len(steps),
                target_efermi_ref=float(target),
                source_efermi_ref=float(nearest_source),
                voltage_distance=float(distance),
                inside_completed_span=bool(inside_span),
                input_index=int(input_index),
                target_label=_format_efermi_ref_dirname(target),
            )
        )
        completed.append(float(target))

    return steps


def _charge_model_dict(model: LocalChargeQuadraticModel) -> dict[str, float]:
    return {
        "reference_ne": float(model.reference_ne),
        "intercept": float(model.intercept),
        "linear": float(model.linear),
        "curvature": float(model.curvature),
        "rmse": float(model.rmse),
        "capacitance": float(model.capacitance),
    }


def prepare_transfer_learning_voltage_sweep_restarts(
    source_dirs: Sequence[str | Path],
    output_root: str | Path,
    target_efermi_refs: Sequence[float],
    damping: float = 1.0,
    max_delta_ne: Optional[float] = None,
    bounds: Optional[tuple[float, float]] = None,
    restart_config: Optional[VaspRestartPreparationConfig] = None,
    outcar_name: str = "OUTCAR",
    manifest_filename: str = "voltage_sweep_manifest.json",
    max_quadratic_rmse: float = 1e-3,
    allow_branch_switch: bool = False,
    max_voltage_extrapolation: Optional[float] = 0.25,
) -> VaspVoltageSweepPreparation:
    """Prepare a voltage sweep from a shared quadratic charge ladder.

    The source directories are completed VASPsol++ runs for the same local
    structure branch. Their final ``E(N_e)`` points define a convex local
    parabola, giving a transferable ``NELECT`` guess for each new
    ``EFERMI_ref`` target.
    """

    sources = [Path(path).expanduser() for path in source_dirs]
    if len(sources) < 3:
        raise ValueError("at least three completed voltage points are required")
    targets = [float(v) for v in target_efermi_refs]
    if not targets:
        raise ValueError("target_efermi_refs must contain at least one value")
    if max_voltage_extrapolation is not None:
        if float(max_voltage_extrapolation) < 0.0:
            raise ValueError("max_voltage_extrapolation must be non-negative")

    source_points: list[dict[str, Any]] = []
    electron_numbers: list[float] = []
    energies: list[float] = []
    for source in sources:
        outcar = source / outcar_name if source.is_dir() else source
        actual_source = source if source.is_dir() else source.parent
        records = parse_vasp_constant_potential_outcar(outcar)
        if not records:
            raise RuntimeError(f"no constant-potential records found in {outcar}")
        last = records[-1]
        nelect = _record_transfer_nelect(last)
        electron_numbers.append(nelect)
        energies.append(float(last.energy))
        source_points.append(
            {
                "source_dir": str(actual_source),
                "source_outcar": str(outcar),
                "efermi_ref": float(last.efermi_ref),
                "efermi": float(last.efermi),
                "electron_number": nelect,
                "energy": float(last.energy),
                "voltage_error": float(last.voltage_error),
                "max_force": float(last.max_force),
                "capacitance": (
                    None if last.capacitance is None else float(last.capacitance)
                ),
            }
        )

    model, diagnostic = diagnose_charge_branch(
        electron_numbers,
        energies,
        max_quadratic_rmse=max_quadratic_rmse,
    )
    if diagnostic.branch_switch_suspected and not allow_branch_switch:
        reasons = ", ".join(diagnostic.reasons) or "unknown diagnostic failure"
        raise RuntimeError(
            "charge ladder is not a smooth convex branch: " + reasons
        )
    source_efermi_refs = [float(point["efermi_ref"]) for point in source_points]
    source_voltage_min = min(source_efermi_refs)
    source_voltage_max = max(source_efermi_refs)
    target_extrapolations = {
        float(target): _voltage_extrapolation_distance(
            float(target),
            source_voltage_min,
            source_voltage_max,
        )
        for target in targets
    }
    if max_voltage_extrapolation is not None:
        limit = float(max_voltage_extrapolation)
        for target_ref, distance in target_extrapolations.items():
            if distance > limit + 1e-12:
                raise RuntimeError(
                    "target EFERMI_ref "
                    f"{target_ref:.8f} is outside source voltage ladder "
                    f"by {distance:.8f} eV; max allowed extrapolation is "
                    f"{limit:.8f} eV"
                )

    root = Path(output_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    cfg = restart_config or VaspRestartPreparationConfig()
    preparations: list[VaspRestartPreparation] = []
    manifest_targets: list[dict[str, Any]] = []
    used_names: set[str] = set()

    for target_ref in targets:
        name = _format_efermi_ref_dirname(target_ref)
        if name in used_names:
            raise ValueError(f"duplicate target directory name: {name}")
        used_names.add(name)
        nearest = min(
            source_points,
            key=lambda point: abs(float(point["efermi_ref"]) - float(target_ref)),
        )
        quadratic_nelect = float(
            model.reference_ne
            + (float(target_ref) - float(model.linear)) / float(model.curvature)
        )
        current = float(nearest["electron_number"])
        step = quadratic_nelect - current
        if max_delta_ne is not None:
            step = float(
                np.clip(step, -abs(float(max_delta_ne)), abs(float(max_delta_ne)))
            )
        proposed = current + float(damping) * step
        if bounds is not None:
            proposed = float(np.clip(proposed, float(bounds[0]), float(bounds[1])))
        target_dir = root / name
        proposal = PotentiostatStepProposal(
            next_nelect=float(proposed),
            current_nelect=current,
            voltage_error=-(float(nearest["efermi"]) - float(target_ref)),
            efermi_error=float(nearest["efermi"]) - float(target_ref),
            capacitance=float(model.capacitance),
            damping=float(damping),
            max_delta_ne=None if max_delta_ne is None else float(max_delta_ne),
            raw_step=float(quadratic_nelect - current),
            clipped_step=float(proposed - current),
            oscillation_detected=False,
            converged=False,
            used_fallback_capacitance=False,
            reason="shared quadratic charge-ladder voltage transfer",
        )
        prep = prepare_damped_potentiostat_restart(
            nearest["source_dir"],
            target_dir,
            proposal,
            config=cfg,
        )
        incar_text = prep.incar_path.read_text(encoding="utf-8", errors="replace")
        incar_text = set_incar_efermi_ref_text(
            incar_text,
            target_ref,
            precision=cfg.nelect_precision,
        )
        prep.incar_path.write_text(incar_text, encoding="utf-8")
        report = json.loads(prep.report_path.read_text(encoding="utf-8"))
        report.update(
            {
                "transfer_model": "shared_quadratic_charge_ladder",
                "target_efermi_ref": float(target_ref),
                "source_efermi_ref": float(nearest["efermi_ref"]),
                "source_outcar": str(nearest["source_outcar"]),
                "quadratic_nelect": float(quadratic_nelect),
                "source_voltage_min": float(source_voltage_min),
                "source_voltage_max": float(source_voltage_max),
                "voltage_extrapolation": float(
                    target_extrapolations[float(target_ref)]
                ),
                "charge_model": _charge_model_dict(model),
                "branch_diagnostic": asdict(diagnostic),
            }
        )
        prep.report_path.write_text(
            json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        preparations.append(prep)
        manifest_targets.append(
            {
                "target_efermi_ref": float(target_ref),
                "target_dir": str(prep.target_dir),
                "source_dir": str(nearest["source_dir"]),
                "source_efermi_ref": float(nearest["efermi_ref"]),
                "quadratic_nelect": float(quadratic_nelect),
                "next_nelect": float(prep.next_nelect),
                "transfer_delta_ne": float(prep.next_nelect - current),
                "inside_source_voltage_span": bool(
                    target_extrapolations[float(target_ref)] == 0.0
                ),
                "voltage_extrapolation": float(
                    target_extrapolations[float(target_ref)]
                ),
                "incar_path": str(prep.incar_path),
                "poscar_path": str(prep.poscar_path),
                "report_path": str(prep.report_path),
            }
        )

    manifest_path = root / manifest_filename
    manifest = {
        "transfer_model": "shared_quadratic_charge_ladder",
        "source_points": source_points,
        "source_voltage_min": float(source_voltage_min),
        "source_voltage_max": float(source_voltage_max),
        "max_voltage_extrapolation": (
            None
            if max_voltage_extrapolation is None
            else float(max_voltage_extrapolation)
        ),
        "charge_model": _charge_model_dict(model),
        "branch_diagnostic": asdict(diagnostic),
        "damping": float(damping),
        "max_delta_ne": None if max_delta_ne is None else float(max_delta_ne),
        "targets": manifest_targets,
    }
    manifest_path.write_text(
        json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return VaspVoltageSweepPreparation(
        source_dir=sources[0] if sources[0].is_dir() else sources[0].parent,
        output_root=root,
        manifest_path=manifest_path,
        preparations=preparations,
        target_efermi_refs=targets,
    )


def _write_voltage_sweep_loop_driver_script(
    script_path: str | Path,
    loop_scripts: Sequence[VaspConstantPotentialLoopScript],
    max_parallel_loops: int = 1,
) -> Path:
    if int(max_parallel_loops) <= 0:
        raise ValueError("max_parallel_loops must be positive")
    path = Path(script_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"MAX_PARALLEL_LOOPS={int(max_parallel_loops)}",
        "FAILURES=0",
        "PIDS=()",
        "LOOP_SCRIPTS=(",
    ]
    for script in loop_scripts:
        script_path_q = shlex.quote(str(script.path))
        lines.extend(
            [
                f"  {script_path_q}",
            ]
        )
    lines.extend(
        [
            ")",
            "",
            "run_loop_script() {",
            "  local script_path=\"$1\"",
            "  echo \"Running $script_path\"",
            "  \"$script_path\"",
            "}",
            "",
            "wait_for_oldest() {",
            "  local pid=\"${PIDS[0]}\"",
            "  if ! wait \"$pid\"; then",
            "    FAILURES=1",
            "  fi",
            "  PIDS=(\"${PIDS[@]:1}\")",
            "}",
            "",
            "for script_path in \"${LOOP_SCRIPTS[@]}\"; do",
            "  run_loop_script \"$script_path\" &",
            "  PIDS+=(\"$!\")",
            "  if (( ${#PIDS[@]} >= MAX_PARALLEL_LOOPS )); then",
            "    wait_for_oldest",
            "  fi",
            "done",
            "",
            "while (( ${#PIDS[@]} > 0 )); do",
            "  wait_for_oldest",
            "done",
            "",
            "exit \"$FAILURES\"",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    mode = path.stat().st_mode
    os.chmod(path, mode | 0o755)
    return path


def prepare_transfer_learning_voltage_sweep_loops(
    source_dirs: Sequence[str | Path],
    output_root: str | Path,
    target_efermi_refs: Sequence[float],
    vasp_command: str,
    advance_command_template: str,
    max_loop_iterations: int = 10,
    damping: float = 1.0,
    max_delta_ne: Optional[float] = None,
    bounds: Optional[tuple[float, float]] = None,
    restart_config: Optional[VaspRestartPreparationConfig] = None,
    outcar_name: str = "OUTCAR",
    max_quadratic_rmse: float = 1e-3,
    allow_branch_switch: bool = False,
    loop_manifest_filename: str = "voltage_sweep_loop_manifest.json",
    driver_script_name: str = "run_all_loops.sh",
    max_parallel_loops: int = 1,
    max_voltage_extrapolation: Optional[float] = 0.25,
) -> VaspVoltageSweepLoopPreparation:
    """Prepare transferred voltage targets as executable damped loop roots."""

    if int(max_loop_iterations) <= 0:
        raise ValueError("max_loop_iterations must be positive")
    if int(max_parallel_loops) <= 0:
        raise ValueError("max_parallel_loops must be positive")
    if not str(vasp_command).strip():
        raise ValueError("vasp_command must be non-empty")
    if not str(advance_command_template).strip():
        raise ValueError("advance_command_template must be non-empty")

    root = Path(output_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    cfg = restart_config or VaspRestartPreparationConfig()
    restart_root = root / "initial_restarts"
    loops_root = root / "loops"
    restart_preparation = prepare_transfer_learning_voltage_sweep_restarts(
        source_dirs=source_dirs,
        output_root=restart_root,
        target_efermi_refs=target_efermi_refs,
        damping=damping,
        max_delta_ne=max_delta_ne,
        bounds=bounds,
        restart_config=cfg,
        outcar_name=outcar_name,
        max_quadratic_rmse=max_quadratic_rmse,
        allow_branch_switch=allow_branch_switch,
        max_voltage_extrapolation=max_voltage_extrapolation,
    )

    loop_states: list[VaspConstantPotentialLoopState] = []
    loop_scripts: list[VaspConstantPotentialLoopScript] = []
    manifest_loops: list[dict[str, Any]] = []
    loop_init_config = VaspRestartPreparationConfig(overwrite=cfg.overwrite)
    for target_ref, prep in zip(
        restart_preparation.target_efermi_refs,
        restart_preparation.preparations,
    ):
        loop_root = loops_root / prep.target_dir.name
        state = initialize_vasp_constant_potential_loop(
            prep.target_dir,
            loop_root,
            restart_config=loop_init_config,
        )
        advance_command = str(advance_command_template).format(
            loop_root=shlex.quote(str(loop_root))
        )
        script = write_vasp_constant_potential_loop_script(
            loop_root=loop_root,
            script_path=loop_root / "run_loop.sh",
            vasp_command=vasp_command,
            advance_command=advance_command,
            max_iterations=max_loop_iterations,
        )
        loop_states.append(state)
        loop_scripts.append(script)
        manifest_loops.append(
            {
                "target_efermi_ref": float(target_ref),
                "initial_restart_dir": str(prep.target_dir),
                "loop_root": str(loop_root),
                "state_path": str(state.state_path),
                "run_script": str(script.path),
                "next_nelect": float(prep.next_nelect),
            }
        )

    driver_script_path = _write_voltage_sweep_loop_driver_script(
        root / driver_script_name,
        loop_scripts,
        max_parallel_loops=max_parallel_loops,
    )
    manifest_path = root / loop_manifest_filename
    restart_manifest = json.loads(
        restart_preparation.manifest_path.read_text(encoding="utf-8")
    )
    manifest = {
        "transfer_model": "shared_quadratic_charge_ladder_loops",
        "output_root": str(root),
        "restart_manifest": str(restart_preparation.manifest_path),
        "driver_script": str(driver_script_path),
        "vasp_command": str(vasp_command),
        "max_loop_iterations": int(max_loop_iterations),
        "max_parallel_loops": int(max_parallel_loops),
        "max_voltage_extrapolation": (
            None
            if max_voltage_extrapolation is None
            else float(max_voltage_extrapolation)
        ),
        "charge_model": restart_manifest.get("charge_model"),
        "branch_diagnostic": restart_manifest.get("branch_diagnostic"),
        "loops": manifest_loops,
    }
    manifest_path.write_text(
        json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return VaspVoltageSweepLoopPreparation(
        output_root=root,
        restart_preparation=restart_preparation,
        loop_states=loop_states,
        loop_scripts=loop_scripts,
        driver_script_path=driver_script_path,
        manifest_path=manifest_path,
        max_parallel_loops=int(max_parallel_loops),
    )


@dataclass
class LocalChargeQuadraticModel:
    """Fixed-geometry local quadratic model for ``E(N_e)``."""

    reference_ne: float
    intercept: float
    linear: float
    curvature: float
    rmse: float

    @classmethod
    def fit(
        cls,
        electron_numbers: Sequence[float],
        energies: Sequence[float],
        reference_ne: Optional[float] = None,
        chemical_potentials: Optional[Sequence[float]] = None,
    ) -> "LocalChargeQuadraticModel":
        ne = np.asarray(electron_numbers, dtype=float).reshape(-1)
        y = np.asarray(energies, dtype=float).reshape(-1)
        if ne.size != y.size:
            raise ValueError("electron_numbers and energies must have same length")
        if chemical_potentials is None and ne.size < 3:
            raise ValueError("at least three charge points are required")
        if chemical_potentials is not None and ne.size < 2:
            raise ValueError("at least two charge points are required")
        n0 = float(np.mean(ne) if reference_ne is None else reference_ne)
        dn = ne - n0
        design = np.column_stack([np.ones_like(dn), dn, 0.5 * dn ** 2])
        energy_offset = float(np.mean(y))
        target = y - energy_offset
        if chemical_potentials is not None:
            mu = np.asarray(chemical_potentials, dtype=float).reshape(-1)
            if mu.size != ne.size:
                raise ValueError(
                    "chemical_potentials and electron_numbers must have same length"
                )
            design = np.vstack([
                design,
                np.column_stack([np.zeros_like(dn), np.ones_like(dn), dn]),
            ])
            target = np.concatenate([target, mu])
        coeff, *_ = np.linalg.lstsq(design, target, rcond=None)
        coeff[0] += energy_offset
        energy_design = np.column_stack([
            np.ones_like(dn), dn, 0.5 * dn ** 2
        ])
        pred = energy_design @ coeff
        return cls(
            reference_ne=n0,
            intercept=float(coeff[0]),
            linear=float(coeff[1]),
            curvature=float(coeff[2]),
            rmse=float(np.sqrt(np.mean((pred - y) ** 2))),
        )

    @property
    def is_convex(self) -> bool:
        return bool(np.isfinite(self.curvature) and self.curvature > 0.0)

    @property
    def capacitance(self) -> float:
        if not self.is_convex:
            return -np.inf
        return 1.0 / float(self.curvature)

    def energy(self, electron_number: float) -> float:
        dn = float(electron_number) - float(self.reference_ne)
        return float(
            self.intercept + self.linear * dn + 0.5 * self.curvature * dn ** 2
        )

    def mu(self, electron_number: float) -> float:
        return float(
            self.linear
            + self.curvature * (float(electron_number) - float(self.reference_ne))
        )

    def voltage_error(self, electron_number: float, target_mu: float) -> float:
        return float(-(self.mu(electron_number) - float(target_mu)))


@dataclass
class ChargeBranchDiagnostic:
    """Marcus-informed diagnostic for single-branch quadratic behavior."""

    smooth_branch: bool
    branch_switch_suspected: bool
    reasons: list[str]
    curvature: float
    rmse: float
    capacitance: float
    voltage_slope: float

    @classmethod
    def from_quadratic_model(
        cls,
        model: LocalChargeQuadraticModel,
        max_quadratic_rmse: float,
    ) -> "ChargeBranchDiagnostic":
        reasons: list[str] = []
        if not model.is_convex:
            reasons.append("charge curvature is non-positive")
        if model.rmse > float(max_quadratic_rmse):
            reasons.append("quadratic charge-response residual exceeds threshold")
        smooth = len(reasons) == 0
        return cls(
            smooth_branch=smooth,
            branch_switch_suspected=not smooth,
            reasons=reasons,
            curvature=float(model.curvature),
            rmse=float(model.rmse),
            capacitance=float(model.capacitance),
            voltage_slope=float(-model.curvature),
        )


@dataclass(frozen=True)
class VoltageSweepTarget:
    """One target voltage in a shared constant-potential sweep."""

    target_voltage: float
    label: Optional[str] = None
    weight: float = 1.0

    def mu_target(self, reference: PotentialReference) -> float:
        return reference.mu_target(float(self.target_voltage))


@dataclass
class VoltageSweepPrior:
    """Shared local charge-response prior for multiple target voltages."""

    reference: PotentialReference
    charge_model: LocalChargeQuadraticModel
    branch_diagnostic: Optional[ChargeBranchDiagnostic] = None

    @classmethod
    def from_charge_ladder(
        cls,
        electron_numbers: Sequence[float],
        energies: Sequence[float],
        reference: Optional[PotentialReference] = None,
        reference_ne: Optional[float] = None,
        max_quadratic_rmse: float = 1e-3,
    ) -> "VoltageSweepPrior":
        model, diagnostic = diagnose_charge_branch(
            electron_numbers,
            energies,
            reference_ne=reference_ne,
            max_quadratic_rmse=max_quadratic_rmse,
        )
        return cls(
            reference=reference or PotentialReference(),
            charge_model=model,
            branch_diagnostic=diagnostic,
        )

    def electron_number_for_mu(self, target_mu: float) -> float:
        if not self.charge_model.is_convex:
            raise ValueError("cannot map voltage using non-convex charge prior")
        return float(
            self.charge_model.reference_ne
            + (float(target_mu) - self.charge_model.linear)
            / self.charge_model.curvature
        )

    def electron_number_for_voltage(
        self,
        target_voltage: float,
        bounds: Optional[tuple[float, float]] = None,
    ) -> float:
        ne = self.electron_number_for_mu(
            self.reference.mu_target(float(target_voltage))
        )
        if bounds is not None:
            ne = float(np.clip(ne, float(bounds[0]), float(bounds[1])))
        return ne

    def grand_potential_at_voltage(self, target_voltage: float) -> float:
        mu = self.reference.mu_target(float(target_voltage))
        ne = self.electron_number_for_mu(mu)
        return float(self.charge_model.energy(ne) - mu * ne)


@dataclass
class VoltageSweepCandidate:
    """Initial or active-learning candidate for one voltage in a sweep."""

    target_voltage: float
    target_mu: float
    electron_number: float
    x: np.ndarray
    source: str = "local_quadratic_voltage_sweep"
    label: Optional[str] = None


@dataclass(frozen=True)
class VoltageSweepAcquisitionConfig:
    """Scoring weights for shared multi-target active-learning candidates."""

    voltage_weight: float = 2.0
    uncertainty_weight: float = 1.0
    distance_weight: float = 0.25
    coverage_weight: float = 0.1
    force_weight: float = 0.0
    min_capacitance: float = 1e-8
    require_positive_capacitance: bool = True
    max_distance: Optional[float] = None


def validate_vasp_record(
    record: VaspConstantPotentialRecord,
    config: PhysicalConstraintConfig,
) -> ConstraintReport:
    """Validate a parsed VASPsol++ constant-potential record."""

    reasons: list[str] = []
    if not np.isfinite(record.energy):
        reasons.append("energy is not finite")
    if not np.isfinite(record.efermi):
        reasons.append("efermi is not finite")
    if not np.isfinite(record.efermi_ref):
        reasons.append("efermi_ref is not finite")
    if not np.isfinite(record.electron_number):
        reasons.append("electron number is not finite")
    if record.positions is None:
        reasons.append("positions are missing")
    if record.forces is None:
        reasons.append("forces are missing")
    if record.positions is not None and record.forces is not None:
        if np.asarray(record.positions).shape != np.asarray(record.forces).shape:
            reasons.append("positions and forces shapes differ")
    cap = record.capacitance
    if config.require_positive_capacitance:
        if cap is not None and float(cap) < float(config.min_capacitance):
            reasons.append("capacitance is non-positive")
    if cap is not None and config.max_capacitance is not None:
        if float(cap) > float(config.max_capacitance):
            reasons.append("capacitance exceeds configured maximum")
    return ConstraintReport(
        ok=len(reasons) == 0,
        reasons=reasons,
        voltage_error=record.voltage_error,
        max_force=record.max_force,
        capacitance=cap,
    )


def propose_nelectron_from_quadratic(
    model: LocalChargeQuadraticModel,
    target_mu: float,
    current_nelect: float,
    damping: float = 1.0,
    max_delta_ne: Optional[float] = 0.25,
    bounds: Optional[tuple[float, float]] = None,
) -> float:
    """Newton update for electron number using fixed-geometry curvature."""

    if not model.is_convex:
        raise ValueError("cannot use non-convex charge model for Newton update")
    delta = (float(target_mu) - model.mu(current_nelect)) / float(model.curvature)
    if max_delta_ne is not None:
        delta = float(np.clip(delta, -abs(float(max_delta_ne)), abs(float(max_delta_ne))))
    proposed = float(current_nelect) + float(damping) * delta
    if bounds is not None:
        proposed = float(np.clip(proposed, float(bounds[0]), float(bounds[1])))
    return proposed


def diagnose_charge_branch(
    electron_numbers: Sequence[float],
    energies: Sequence[float],
    reference_ne: Optional[float] = None,
    max_quadratic_rmse: float = 1e-3,
) -> tuple[LocalChargeQuadraticModel, ChargeBranchDiagnostic]:
    """Fit local charge parabola and flag likely redox/PCET branch switching."""

    model = LocalChargeQuadraticModel.fit(
        electron_numbers,
        energies,
        reference_ne=reference_ne,
    )
    diagnostic = ChargeBranchDiagnostic.from_quadratic_model(
        model,
        max_quadratic_rmse=max_quadratic_rmse,
    )
    return model, diagnostic


def generate_voltage_sweep_initial_candidates(
    atoms: Any,
    targets: Sequence[VoltageSweepTarget | float],
    prior: VoltageSweepPrior,
    ne_bounds: Optional[tuple[float, float]] = None,
) -> list[VoltageSweepCandidate]:
    """Create shared-geometry initial candidates for a multi-voltage sweep."""

    positions = np.asarray(atoms.get_positions(), dtype=float).reshape(-1)
    candidates: list[VoltageSweepCandidate] = []
    for item in targets:
        target = (
            item if isinstance(item, VoltageSweepTarget)
            else VoltageSweepTarget(float(item))
        )
        ne = prior.electron_number_for_voltage(
            target.target_voltage,
            bounds=ne_bounds,
        )
        x = np.concatenate([positions.copy(), [ne]])
        candidates.append(
            VoltageSweepCandidate(
                target_voltage=float(target.target_voltage),
                target_mu=target.mu_target(prior.reference),
                electron_number=ne,
                x=x,
                label=target.label,
            )
        )
    return candidates


def rank_voltage_sweep_candidates(
    candidates: Sequence[Mapping[str, Any]],
    config: Optional[VoltageSweepAcquisitionConfig] = None,
) -> list[dict[str, Any]]:
    """Rank candidates across all target voltages for shared acquisition."""

    cfg = config or VoltageSweepAcquisitionConfig()
    ranked: list[dict[str, Any]] = []
    for candidate in candidates:
        c = dict(candidate)
        distance = float(c.get("distance", 0.0))
        capacitance = c.get("capacitance")
        invalid = False
        if cfg.max_distance is not None and distance > float(cfg.max_distance):
            invalid = True
        if cfg.require_positive_capacitance:
            if capacitance is None or float(capacitance) < float(cfg.min_capacitance):
                invalid = True
        if invalid:
            c["score"] = -np.inf
        else:
            c["score"] = float(
                cfg.uncertainty_weight * float(c.get("uncertainty", 0.0))
                + cfg.coverage_weight * float(c.get("coverage", 0.0))
                - cfg.voltage_weight * abs(float(c.get("voltage_error", 0.0)))
                - cfg.distance_weight * distance
                - cfg.force_weight * float(c.get("max_force", 0.0))
            )
        ranked.append(c)
    return sorted(ranked, key=lambda c: c["score"], reverse=True)


class ConstantPotentialTrainingSet:
    """Pack samples into energy-GP value and derivative observations."""

    def __init__(
        self,
        samples: Sequence[ConstantPotentialSample],
        active_dof_indices: Optional[Sequence[int]] = None,
        baseline: Optional[Any] = None,
    ):
        if not samples:
            raise ValueError("at least one constant-potential sample is required")
        self.samples = list(samples)
        self.active_dof_indices = (
            None
            if active_dof_indices is None
            else np.asarray(active_dof_indices, dtype=int).reshape(-1)
        )
        self.baseline = baseline
        self._validate_samples()

    def _validate_samples(self) -> None:
        first = self.samples[0]
        n_atoms = len(first.atoms)
        ref = first.reference
        for sample in self.samples:
            if len(sample.atoms) != n_atoms:
                raise ValueError("all samples must have the same atom count")
            if sample.reference != ref:
                raise ValueError("all samples must use the same voltage reference")
        n_dof = 3 * n_atoms
        if self.active_dof_indices is not None:
            if np.any(self.active_dof_indices < 0) or np.any(
                self.active_dof_indices >= n_dof
            ):
                raise ValueError("active_dof_indices contains an invalid DOF")

    def _flat_positions(self, atoms: Any) -> np.ndarray:
        return flatten_positions(atoms, self.active_dof_indices)

    def _flat_energy_gradient(
        self, sample: ConstantPotentialSample,
    ) -> np.ndarray:
        grad_r = -np.asarray(sample.forces, dtype=float).reshape(-1)
        mu_e = float(sample.mu_e_observation)
        if self.baseline is not None:
            baseline = self.baseline.evaluate(sample.atoms, sample.electron_number)
            if baseline.forces.shape != np.asarray(sample.forces).shape:
                raise ValueError(
                    "baseline force shape must match sample force shape"
                )
            grad_r = grad_r + np.asarray(baseline.forces, dtype=float).reshape(-1)
            mu_e -= float(baseline.mu_e)
        if self.active_dof_indices is not None:
            grad_r = grad_r[self.active_dof_indices]
        return np.concatenate([grad_r, [mu_e]])

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_rows: list[np.ndarray] = []
        y: list[float] = []
        grad_rows: list[np.ndarray] = []
        for sample in self.samples:
            x_r = self._flat_positions(sample.atoms)
            x_rows.append(np.concatenate([x_r, [sample.electron_number]]))
            energy = float(sample.energy)
            if self.baseline is not None:
                baseline = self.baseline.evaluate(sample.atoms, sample.electron_number)
                energy -= float(baseline.energy)
            y.append(energy)
            grad_rows.append(self._flat_energy_gradient(sample))
        return (
            np.asarray(x_rows, dtype=float),
            np.asarray(y, dtype=float),
            np.asarray(grad_rows, dtype=float),
        )

    @property
    def n_geometry_dof(self) -> int:
        x, _, _ = self.arrays()
        return int(x.shape[1] - 1)


@dataclass
class ConstantPotentialPrediction:
    x: np.ndarray
    energy: float
    forces: np.ndarray
    mu_e: float
    voltage: float
    uncertainty: float
    voltage_error: float = 0.0
    electron_std: float = np.inf
    force_std_max: float = np.inf

    @property
    def max_force(self) -> float:
        forces = np.asarray(self.forces, dtype=float).reshape(-1)
        if forces.size == 0:
            return 0.0
        return float(np.max(np.abs(forces)))


class ConstantPotentialGPSurrogate:
    """Energy GP whose derivatives define force and voltage observables."""

    def __init__(
        self,
        gp: GaussianProcess,
        reference: PotentialReference,
        n_geometry_dof: int,
        finite_ne_step: float = 1e-3,
        baseline: Optional[Any] = None,
        reference_atoms: Optional[Any] = None,
        active_dof_indices: Optional[Sequence[int]] = None,
    ):
        self.gp = gp
        self.reference = reference
        self.n_geometry_dof = int(n_geometry_dof)
        self.finite_ne_step = float(finite_ne_step)
        self.baseline = baseline
        self.reference_atoms = None if reference_atoms is None else reference_atoms.copy()
        self.active_dof_indices = (
            None
            if active_dof_indices is None
            else np.asarray(active_dof_indices, dtype=int).reshape(-1)
        )

    @classmethod
    def from_samples(
        cls,
        samples: Sequence[ConstantPotentialSample],
        active_dof_indices: Optional[Sequence[int]] = None,
        kernel_list: Optional[list[dict]] = None,
        finite_ne_step: float = 1e-3,
        baseline: Optional[Any] = None,
        reference_atoms: Optional[Any] = None,
        **gp_kwargs: Any,
    ) -> "ConstantPotentialGPSurrogate":
        training = ConstantPotentialTrainingSet(
            samples,
            active_dof_indices,
            baseline=baseline,
        )
        x, y, gradients = training.arrays()
        if kernel_list is None:
            kernel_list = [
                {"type": "gaussian", "width": 1.0, "scaling": 1.0},
                {"type": "noise_multi", "hyperparameters": [1e-3, 1e-2]},
            ]
        gp = GaussianProcess(
            train_fp=x,
            train_target=y,
            gradients=gradients,
            eval_gradients=True,
            kernel_list=kernel_list,
            scale_data=gp_kwargs.pop("scale_data", True),
            feature_std_floor=gp_kwargs.pop("feature_std_floor", 0.02),
            optimize_hyperparameters=gp_kwargs.pop(
                "optimize_hyperparameters", True,
            ),
            optimizer=gp_kwargs.pop("optimizer", "scipy_lbfgsb"),
            optimizer_max_iter=gp_kwargs.pop("optimizer_max_iter", 100),
            lengthscale_bounds=gp_kwargs.pop("lengthscale_bounds", (0.05, 50.0)),
            **gp_kwargs,
        )
        return cls(
            gp=gp,
            reference=samples[0].reference,
            n_geometry_dof=training.n_geometry_dof,
            finite_ne_step=finite_ne_step,
            baseline=baseline,
            reference_atoms=reference_atoms or samples[0].atoms,
            active_dof_indices=training.active_dof_indices,
        )

    def _candidate_atoms(self, x: np.ndarray) -> Any:
        if self.reference_atoms is None:
            return None
        geom = np.asarray(x[:-1], dtype=float).reshape(-1)
        return atoms_from_gp_vector(
            self.reference_atoms,
            geom,
            active_dof_indices=self.active_dof_indices,
        )

    def _baseline_prediction(
        self,
        x: np.ndarray,
    ) -> Optional[ConstantPotentialBaselinePrediction]:
        if self.baseline is None:
            return None
        atoms = self._candidate_atoms(x)
        if atoms is None:
            return None
        prediction = self.baseline.evaluate(atoms, float(x[-1]))
        if prediction.forces.shape[0] != len(atoms):
            raise ValueError("baseline force atom count must match reference atoms")
        return prediction

    def predict_vector(
        self, x: Sequence[float], uncertainty: bool = True,
    ) -> ConstantPotentialPrediction:
        x_arr = np.asarray(x, dtype=float).reshape(1, -1)
        out = self.gp.predict(x_arr, uncertainty=uncertainty, get_gradients=True)
        if "gradient" not in out:
            raise RuntimeError(
                "constant-potential observables require GP gradient output"
            )
        grad = np.asarray(out["gradient"], dtype=float).reshape(-1)
        mu_e = float(grad[-1])
        energy = float(np.asarray(out["prediction"], dtype=float).reshape(-1)[0])
        forces = -grad[: self.n_geometry_dof]
        baseline = self._baseline_prediction(x_arr.reshape(-1))
        if baseline is not None:
            energy += float(baseline.energy)
            mu_e += float(baseline.mu_e)
            baseline_forces = np.asarray(baseline.forces, dtype=float).reshape(-1)
            if self.active_dof_indices is not None:
                baseline_forces = baseline_forces[self.active_dof_indices]
            if baseline_forces.size != forces.size:
                raise ValueError(
                    "baseline force DOF count must match GP geometry DOFs"
                )
            forces = forces + baseline_forces
        uncertainty = float(
            np.asarray(out.get("uncertainty_with_reg", [0.0]), dtype=float)[0]
        )
        return ConstantPotentialPrediction(
            x=x_arr.reshape(-1).copy(),
            energy=energy,
            forces=forces,
            mu_e=mu_e,
            voltage=self.reference.voltage_from_mu(mu_e),
            uncertainty=uncertainty,
            force_std_max=(float(np.max(np.asarray(out["gradient_std"]).reshape(-1)[:-1], initial=0.0))
                           if "gradient_std" in out else np.inf),
        )

    def dudne(self, x: Sequence[float]) -> float:
        x_arr = np.asarray(x, dtype=float).reshape(-1)
        h = self.finite_ne_step
        xp = x_arr.copy()
        xm = x_arr.copy()
        xp[-1] += h
        xm[-1] -= h
        up = self.predict_vector(xp, uncertainty=False).voltage
        um = self.predict_vector(xm, uncertainty=False).voltage
        return float((up - um) / (2.0 * h))

    def d2edne2(self, x: Sequence[float]) -> float:
        """Return local charge curvature inferred from ``U = -dE/dN_e``."""

        return float(-self.dudne(x))

    def constraint_diagnostics(
        self,
        x: Sequence[float],
        config: PhysicalConstraintConfig,
    ) -> ConstraintReport:
        pred = self.predict_vector(x)
        dudne = self.dudne(pred.x)
        cap = _capacitance_from_dudne(dudne)
        reasons: list[str] = []
        if config.require_positive_capacitance:
            if not (cap >= float(config.min_capacitance)):
                reasons.append("GP predicts non-positive capacitance")
        if config.max_capacitance is not None and cap > float(config.max_capacitance):
            reasons.append("GP capacitance exceeds configured maximum")
        if pred.uncertainty > float(config.uncertainty_tolerance):
            reasons.append("GP uncertainty exceeds tolerance")
        return ConstraintReport(
            ok=len(reasons) == 0,
            reasons=reasons,
            voltage_error=pred.voltage_error,
            max_force=pred.max_force,
            capacitance=cap,
            uncertainty=pred.uncertainty,
            dudne=dudne,
        )


def _capacitance_from_dudne(dudne: float) -> float:
    if float(dudne) >= 0.0:
        return -np.inf
    return float(-1.0 / float(dudne))


@dataclass
class ConstantPotentialObjectiveConfig:
    target_voltage: float
    lambda_voltage: float = 10.0
    lambda_uncertainty: float = 1.0
    lambda_capacitance: float = 100.0
    max_uncertainty: float = 0.05
    path_uncertainty_stop: Optional[float] = None
    bounds: Optional[list[tuple[float, float]]] = None
    max_step: Optional[float] = None


@dataclass
class ConstantPotentialOptimizationResult:
    x: np.ndarray
    loss: float
    prediction: ConstantPotentialPrediction
    dudne: float
    success: bool
    message: str
    stopped_by_uncertainty: bool = False


def _clip_to_bounds(
    x: Sequence[float],
    bounds: Optional[Sequence[tuple[float, float]]],
) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    if bounds is None:
        return x_arr
    lo = np.asarray([b[0] for b in bounds], dtype=float)
    hi = np.asarray([b[1] for b in bounds], dtype=float)
    return np.clip(x_arr, lo, hi)


class _GPPathUncertaintyStop(RuntimeError):
    def __init__(
        self,
        x: np.ndarray,
        prediction: ConstantPotentialPrediction,
        dudne: float,
    ):
        super().__init__("GP path uncertainty exceeded stop threshold")
        self.x = np.asarray(x, dtype=float).reshape(-1)
        self.prediction = prediction
        self.dudne = float(dudne)


class ConstantPotentialOptimizer:
    """Optimize GP grand potential under constant-voltage constraints."""

    def __init__(
        self,
        surrogate: ConstantPotentialGPSurrogate,
        config: ConstantPotentialObjectiveConfig,
        physical_constraints: Optional[PhysicalConstraintConfig] = None,
    ):
        self.surrogate = surrogate
        self.config = config
        self.physical_constraints = physical_constraints or PhysicalConstraintConfig()
        self.mu_target = surrogate.reference.mu_target(config.target_voltage)

    def loss(
        self,
        x: Sequence[float],
        override_dudne: Optional[float] = None,
    ) -> float:
        x_arr = _clip_to_bounds(x, self.config.bounds)
        pred = self.surrogate.predict_vector(x_arr)
        omega = pred.energy - self.mu_target * float(pred.x[-1])
        voltage_penalty = self.config.lambda_voltage * (
            pred.voltage - self.config.target_voltage
        ) ** 2
        uncertainty_penalty = self.config.lambda_uncertainty * pred.uncertainty ** 2
        dudne = (
            self.surrogate.dudne(pred.x)
            if override_dudne is None else float(override_dudne)
        )
        capacitance_penalty = self.config.lambda_capacitance * max(0.0, dudne) ** 2
        return float(
            omega + voltage_penalty + uncertainty_penalty + capacitance_penalty
        )

    def loss_with_reference(
        self,
        x: Sequence[float],
        x_reference: Sequence[float],
    ) -> float:
        base = self.loss(x)
        cfg = self.physical_constraints
        x_arr = np.asarray(x, dtype=float).reshape(-1)
        ref = np.asarray(x_reference, dtype=float).reshape(-1)
        geom_step = float(np.linalg.norm(x_arr[:-1] - ref[:-1]))
        ne_step = abs(float(x_arr[-1] - ref[-1]))
        penalty = 0.0
        if cfg.max_geometry_step is not None:
            penalty += 100.0 * max(
                0.0,
                geom_step - float(cfg.max_geometry_step),
            ) ** 2
        penalty += 100.0 * max(0.0, ne_step - float(cfg.max_delta_ne)) ** 2
        return float(base + penalty)

    def constraints_ok(self, x: Sequence[float]) -> tuple[float, float, float]:
        pred = self.surrogate.predict_vector(x)
        return (
            abs(pred.voltage - self.config.target_voltage),
            pred.uncertainty,
            self.surrogate.dudne(pred.x),
        )

    def equilibrate_nelect(
        self,
        x0: Sequence[float],
        maxiter: int = 100,
    ) -> ConstantPotentialOptimizationResult:
        """Match the target voltage while keeping geometry fixed."""
        from scipy.optimize import minimize_scalar

        x = np.asarray(x0, dtype=float).reshape(-1).copy()
        if self.config.bounds is None:
            delta = float(self.physical_constraints.max_delta_ne)
            bounds = (x[-1] - delta, x[-1] + delta)
        else:
            bounds = self.config.bounds[-1]

        def loss(nelect: float) -> float:
            x[-1] = nelect
            return (self.surrogate.predict_vector(x).voltage - self.config.target_voltage) ** 2

        result = minimize_scalar(
            loss, bounds=bounds, method="bounded", options={"maxiter": int(maxiter)}
        )
        x[-1] = result.x
        pred = self.surrogate.predict_vector(x)
        pred.voltage_error = pred.voltage - self.config.target_voltage
        dudne = self.surrogate.dudne(x)
        success = bool(result.success) and abs(pred.voltage_error) <= float(
            self.physical_constraints.voltage_tolerance
        )
        if self.physical_constraints.require_positive_capacitance:
            success = success and dudne < 0.0
        if pred.uncertainty > float(self.physical_constraints.uncertainty_tolerance):
            success = False
        return ConstantPotentialOptimizationResult(
            x=x,
            loss=self.loss(x, override_dudne=dudne),
            prediction=pred,
            dudne=dudne,
            success=success,
            message=str(result.message),
        )

    def optimize(
        self,
        x0: Sequence[float],
        maxiter: int = 200,
    ) -> ConstantPotentialOptimizationResult:
        x_start = _clip_to_bounds(x0, self.config.bounds)
        uncertainty_stop = self.config.path_uncertainty_stop

        def check_path_uncertainty(x_candidate: Sequence[float]) -> None:
            if uncertainty_stop is None:
                return
            x_checked = _clip_to_bounds(x_candidate, self.config.bounds)
            pred_checked = self.surrogate.predict_vector(x_checked)
            pred_checked.voltage_error = (
                pred_checked.voltage - self.config.target_voltage
            )
            if pred_checked.uncertainty > float(uncertainty_stop):
                raise _GPPathUncertaintyStop(
                    x_checked,
                    pred_checked,
                    self.surrogate.dudne(pred_checked.x),
                )

        if minimize is not None:
            objective = lambda x: self.loss_with_reference(x, x_start)
            try:
                check_path_uncertainty(x_start)
                res = minimize(
                    objective,
                    x_start,
                    method="L-BFGS-B",
                    bounds=self.config.bounds,
                    callback=check_path_uncertainty,
                    options={"maxiter": int(maxiter)},
                )
                x_best = _clip_to_bounds(res.x, self.config.bounds)
                success = bool(res.success)
                message = str(res.message)
            except _GPPathUncertaintyStop as exc:
                return ConstantPotentialOptimizationResult(
                    x=exc.x,
                    loss=self.loss(exc.x, override_dudne=exc.dudne),
                    prediction=exc.prediction,
                    dudne=exc.dudne,
                    success=False,
                    message=(
                        "stopped at GP path uncertainty boundary "
                        f"(threshold={float(uncertainty_stop):.6g})"
                    ),
                    stopped_by_uncertainty=True,
                )
        else:
            x_best = x_start
            success = False
            message = "scipy.optimize.minimize unavailable"
        pred = self.surrogate.predict_vector(x_best)
        pred.voltage_error = pred.voltage - self.config.target_voltage
        dudne = self.surrogate.dudne(x_best)
        stopped_by_uncertainty = (
            uncertainty_stop is not None
            and pred.uncertainty > float(uncertainty_stop)
        )
        return ConstantPotentialOptimizationResult(
            x=x_best,
            loss=self.loss(x_best, override_dudne=dudne),
            prediction=pred,
            dudne=dudne,
            success=success,
            message=(
                f"{message}; exceeded GP path uncertainty boundary "
                f"(threshold={float(uncertainty_stop):.6g})"
                if stopped_by_uncertainty else message
            ),
            stopped_by_uncertainty=stopped_by_uncertainty,
        )


@dataclass
class ConstantPotentialActiveLearningConfig:
    voltage_tolerance: float = 0.05
    force_tolerance: float = 0.05
    uncertainty_tolerance: float = 0.02
    max_distance: Optional[float] = None
    required_consecutive: int = 2
    weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "voltage": 2.0,
            "uncertainty": 1.0,
            "distance": 0.25,
        }
    )


class ConstantPotentialActiveLearner:
    """Rank candidate single points and track validated convergence."""

    def __init__(self, config: ConstantPotentialActiveLearningConfig):
        self.config = config
        self._consecutive = 0

    def _score(self, candidate: Mapping[str, Any]) -> float:
        distance = float(candidate.get("distance", 0.0))
        if (
            self.config.max_distance is not None
            and distance > self.config.max_distance
        ):
            return -np.inf
        w = self.config.weights
        return float(
            -w.get("voltage", 0.0) * abs(float(candidate["voltage_error"]))
            + w.get("uncertainty", 0.0) * float(candidate["uncertainty"])
            - w.get("distance", 0.0) * distance
        )

    def rank(self, candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        enriched: list[dict[str, Any]] = []
        for candidate in candidates:
            c = dict(candidate)
            c["score"] = self._score(c)
            enriched.append(c)
        return sorted(enriched, key=lambda c: c["score"], reverse=True)

    def accept_candidate(
        self,
        report: ConstraintReport,
        config: PhysicalConstraintConfig,
    ) -> bool:
        if not report.ok:
            return False
        if abs(float(report.voltage_error)) > float(config.voltage_tolerance):
            return False
        if float(report.max_force) > float(config.force_tolerance):
            return False
        if report.uncertainty is not None:
            if float(report.uncertainty) > float(config.uncertainty_tolerance):
                return False
        if config.require_positive_capacitance:
            if (
                report.capacitance is None
                or float(report.capacitance) < float(config.min_capacitance)
            ):
                return False
        return True

    def update_convergence(
        self,
        max_force: float,
        voltage_error: float,
        uncertainty: float,
    ) -> bool:
        ok = (
            float(max_force) <= float(self.config.force_tolerance)
            and abs(float(voltage_error)) <= float(self.config.voltage_tolerance)
            and float(uncertainty) <= float(self.config.uncertainty_tolerance)
        )
        self._consecutive = self._consecutive + 1 if ok else 0
        return self._consecutive >= int(self.config.required_consecutive)


_FLOAT = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][-+]?\d+)?"
_ENERGY_RE = re.compile(r"free\s+energy\s+TOTEN\s+=\s+(?P<energy>%s)" % _FLOAT)
_SIGMA0_RE = re.compile(r"energy\(sigma->0\)\s+=\s+(?P<energy>%s)" % _FLOAT)
_EFERMI_RE = re.compile(
    r"EFERMI\s+=\s+(?P<efermi>%s)\s+EFERMI_ref\s+=\s+(?P<ref>%s)"
    % (_FLOAT, _FLOAT),
    re.IGNORECASE,
)
_NELECT_RE = re.compile(
    r"NELECT\s+=\s+(?P<nelect>%s)\s+new\s+NELECT\s+=\s+(?P<new>%s)"
    % (_FLOAT, _FLOAT),
    re.IGNORECASE,
)
_GLOBAL_NELECT_RE = re.compile(
    r"^\s*NELECT\s+=\s+(?P<nelect>%s)\b" % _FLOAT,
    re.IGNORECASE,
)
_QSOL_RE = re.compile(
    r"q_sol\s+=\s+(?P<qsol>%s)\s+-q\*mu\s+=\s+(?P<qmu>%s)"
    % (_FLOAT, _FLOAT),
    re.IGNORECASE,
)
_CAP_RE = re.compile(r"capacitance\s+=\s+(?P<cap>%s)" % _FLOAT, re.IGNORECASE)
_DOS_EFERMI_RE = re.compile(
    r"E-fermi\s*:\s*(?P<efermi>%s)" % _FLOAT,
    re.IGNORECASE,
)
_GLOBAL_EFERMI_REF_RE = re.compile(
    r"EFERMI_ref\s*=\s*(?P<ref>%s)" % _FLOAT,
    re.IGNORECASE,
)
_ELAPSED_TIME_RE = re.compile(
    r"Elapsed\s+time\s+\(sec\)\s*:\s*(?P<seconds>%s)" % _FLOAT,
    re.IGNORECASE,
)


def _finite_or_none(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return value


def _int_from_mapping(mapping: Optional[Mapping[str, Any]], key: str) -> int:
    if mapping is None:
        return 0
    value = mapping.get(key)
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


@dataclass(frozen=True)
class VaspRuntimeMetrics:
    """Runtime-level metrics parsed from one VASP OUTCAR."""

    source: Optional[str]
    ionic_steps: int
    constant_potential_records: int
    elapsed_time_s: Optional[float] = None
    final_voltage_error: Optional[float] = None
    final_max_force: Optional[float] = None
    gp_proposals: int = 0
    gp_charge_fallbacks: int = 0
    gp_charge_proposals: int = 0
    gp_charge_selected: int = 0
    gp_charge_rejected: int = 0
    gp_shared_training_records: int = 0
    gp_shared_training_samples: int = 0
    final_proposal_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "ionic_steps": int(self.ionic_steps),
            "constant_potential_records": int(self.constant_potential_records),
            "elapsed_time_s": _finite_or_none(self.elapsed_time_s),
            "final_voltage_error": _finite_or_none(self.final_voltage_error),
            "final_max_force": _finite_or_none(self.final_max_force),
            "gp_proposals": int(self.gp_proposals),
            "gp_charge_fallbacks": int(self.gp_charge_fallbacks),
            "gp_charge_proposals": int(self.gp_charge_proposals),
            "gp_charge_selected": int(self.gp_charge_selected),
            "gp_charge_rejected": int(self.gp_charge_rejected),
            "gp_shared_training_records": int(self.gp_shared_training_records),
            "gp_shared_training_samples": int(self.gp_shared_training_samples),
            "final_proposal_reason": self.final_proposal_reason,
        }


@dataclass(frozen=True)
class VaspVoltageSweepLoopStatusCase:
    """Status for one target voltage loop in a generated sweep."""

    label: str
    loop_root: Path
    status: str
    target_efermi_ref: Optional[float] = None
    state_path: Optional[Path] = None
    current_dir: Optional[Path] = None
    stop_reason: Optional[str] = None
    metrics: Optional[VaspRuntimeMetrics] = None
    pending_proposal_reason: Optional[str] = None
    pending_gp_geometry: Optional[dict[str, Any]] = None
    pending_gp_charge: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "loop_root": str(self.loop_root),
            "status": self.status,
            "target_efermi_ref": _finite_or_none(self.target_efermi_ref),
            "state_path": None if self.state_path is None else str(self.state_path),
            "current_dir": None if self.current_dir is None else str(self.current_dir),
            "stop_reason": self.stop_reason,
            "metrics": None if self.metrics is None else self.metrics.to_dict(),
            "pending_proposal_reason": self.pending_proposal_reason,
            "pending_gp_geometry": self.pending_gp_geometry,
            "pending_gp_charge": self.pending_gp_charge,
        }


@dataclass(frozen=True)
class VaspVoltageSweepLoopStatusReport:
    """Post-run status summary for a VASPsol++ voltage sweep loop batch."""

    root: Path
    cases: list[VaspVoltageSweepLoopStatusCase]
    voltage_tolerance: float = 0.05
    force_tolerance: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        statuses = [case.status for case in self.cases]
        metrics = [case.metrics for case in self.cases if case.metrics is not None]
        max_abs_voltage = VaspRuntimeBenchmarkSuite._max_abs(
            [metric.final_voltage_error for metric in metrics]
        )
        max_force = VaspRuntimeBenchmarkSuite._max(
            [metric.final_max_force for metric in metrics]
        )
        all_metrics_complete = (
            len(self.cases) > 0
            and len(metrics) == len(self.cases)
            and all(metric.final_voltage_error is not None for metric in metrics)
            and all(metric.final_max_force is not None for metric in metrics)
        )
        all_converged = len(self.cases) > 0 and all(
            status == "converged" for status in statuses
        )
        physical_converged = bool(
            all_converged
            and all_metrics_complete
            and max_abs_voltage is not None
            and max_force is not None
            and max_abs_voltage <= float(self.voltage_tolerance)
            and max_force <= float(self.force_tolerance)
        )
        summary = {
            "cases": len(self.cases),
            "converged": statuses.count("converged"),
            "stopped": statuses.count("stopped"),
            "running": statuses.count("running"),
            "missing_state": statuses.count("missing_state"),
            "missing_output": statuses.count("missing_output"),
            "max_abs_final_voltage_error": _finite_or_none(max_abs_voltage),
            "max_final_force": _finite_or_none(max_force),
            "voltage_tolerance": float(self.voltage_tolerance),
            "force_tolerance": float(self.force_tolerance),
            "gp_proposals": int(sum(metric.gp_proposals for metric in metrics)),
            "gp_charge_fallbacks": int(
                sum(metric.gp_charge_fallbacks for metric in metrics)
            ),
            "gp_charge_proposals": int(
                sum(metric.gp_charge_proposals for metric in metrics)
            ),
            "gp_charge_selected": int(
                sum(metric.gp_charge_selected for metric in metrics)
            ),
            "gp_charge_rejected": int(
                sum(metric.gp_charge_rejected for metric in metrics)
            ),
            "gp_shared_training_records": int(
                sum(metric.gp_shared_training_records for metric in metrics)
            ),
            "gp_shared_training_samples": int(
                sum(metric.gp_shared_training_samples for metric in metrics)
            ),
            "pending_gp_proposals": int(
                sum(
                    1
                    for case in self.cases
                    if isinstance(case.pending_gp_geometry, dict)
                    or isinstance(case.pending_gp_charge, dict)
                )
            ),
            "pending_gp_charge_proposals": int(
                sum(
                    1
                    for case in self.cases
                    if isinstance(case.pending_gp_charge, dict)
                )
            ),
            "pending_gp_charge_selected": int(
                sum(
                    1
                    for case in self.cases
                    if isinstance(case.pending_gp_charge, dict)
                    and bool(case.pending_gp_charge.get("selected"))
                )
            ),
            "pending_gp_charge_rejected": int(
                sum(
                    1
                    for case in self.cases
                    if isinstance(case.pending_gp_charge, dict)
                    and not bool(case.pending_gp_charge.get("selected"))
                )
            ),
            "pending_gp_charge_fallbacks": int(
                sum(
                    1
                    for case in self.cases
                    if isinstance(case.pending_gp_geometry, dict)
                    and bool(case.pending_gp_geometry.get("charge_fallback"))
                )
            ),
            "pending_gp_shared_training_records": int(
                sum(
                    _int_from_mapping(
                        case.pending_gp_geometry,
                        "shared_training_records",
                    )
                    + _int_from_mapping(
                        case.pending_gp_charge,
                        "shared_training_records",
                    )
                    for case in self.cases
                    if isinstance(case.pending_gp_geometry, dict)
                    or isinstance(case.pending_gp_charge, dict)
                )
            ),
            "pending_gp_shared_training_samples": int(
                sum(
                    _int_from_mapping(
                        case.pending_gp_geometry,
                        "shared_training_samples",
                    )
                    + _int_from_mapping(
                        case.pending_gp_charge,
                        "shared_training_samples",
                    )
                    for case in self.cases
                    if isinstance(case.pending_gp_geometry, dict)
                    or isinstance(case.pending_gp_charge, dict)
                )
            ),
            "physical_converged": physical_converged,
        }
        return {
            "root": str(self.root),
            "summary": summary,
            "cases": [case.to_dict() for case in self.cases],
        }


@dataclass(frozen=True)
class ProgressiveVoltageSweepStep:
    """One warm-start step in a progressive voltage scan."""

    step_index: int
    target_efermi_ref: float
    source_efermi_ref: float
    voltage_distance: float
    inside_completed_span: bool
    input_index: int
    target_label: str


@dataclass(frozen=True)
class VaspRuntimeBenchmarkReport:
    """Baseline-vs-accelerated runtime comparison for VASPsol++ runs."""

    baseline: VaspRuntimeMetrics
    accelerated: VaspRuntimeMetrics
    wall_time_speedup: Optional[float]
    wall_time_saved_s: Optional[float]
    ionic_step_speedup: Optional[float]
    ionic_steps_saved: int
    constant_potential_record_speedup: Optional[float]
    constant_potential_records_saved: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline.to_dict(),
            "accelerated": self.accelerated.to_dict(),
            "wall_time_speedup": _finite_or_none(self.wall_time_speedup),
            "wall_time_saved_s": _finite_or_none(self.wall_time_saved_s),
            "ionic_step_speedup": _finite_or_none(self.ionic_step_speedup),
            "ionic_steps_saved": int(self.ionic_steps_saved),
            "constant_potential_record_speedup": _finite_or_none(
                self.constant_potential_record_speedup
            ),
            "constant_potential_records_saved": int(
                self.constant_potential_records_saved
            ),
        }


@dataclass(frozen=True)
class VaspRuntimeBenchmarkCase:
    """One matched baseline/accelerated VASP runtime comparison."""

    label: str
    report: VaspRuntimeBenchmarkReport

    def to_dict(self) -> dict[str, Any]:
        data = self.report.to_dict()
        data["label"] = self.label
        return data


@dataclass(frozen=True)
class VaspRuntimeBenchmarkSuite:
    """Runtime benchmark suite across multiple voltage directories."""

    baseline_root: Path
    accelerated_root: Path
    cases: list[VaspRuntimeBenchmarkCase]
    missing_baseline_labels: list[str]
    missing_accelerated_labels: list[str]
    voltage_tolerance: float = 0.05
    force_tolerance: float = 0.05

    @staticmethod
    def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
        finite = [
            float(value)
            for value in values
            if value is not None and np.isfinite(float(value))
        ]
        if not finite:
            return None
        return float(np.mean(finite))

    @staticmethod
    def _sum_elapsed(
        metrics: Sequence[VaspRuntimeMetrics],
    ) -> Optional[float]:
        values = [m.elapsed_time_s for m in metrics]
        if any(value is None for value in values):
            return None
        return float(sum(float(value) for value in values))

    @staticmethod
    def _max_abs(values: Sequence[Optional[float]]) -> Optional[float]:
        finite = [
            abs(float(value))
            for value in values
            if value is not None and np.isfinite(float(value))
        ]
        if not finite:
            return None
        return float(max(finite))

    @staticmethod
    def _max(values: Sequence[Optional[float]]) -> Optional[float]:
        finite = [
            float(value)
            for value in values
            if value is not None and np.isfinite(float(value))
        ]
        if not finite:
            return None
        return float(max(finite))

    def to_dict(self) -> dict[str, Any]:
        baseline_metrics = [case.report.baseline for case in self.cases]
        accelerated_metrics = [case.report.accelerated for case in self.cases]
        baseline_elapsed = self._sum_elapsed(baseline_metrics)
        accelerated_elapsed = self._sum_elapsed(accelerated_metrics)
        baseline_steps = sum(m.ionic_steps for m in baseline_metrics)
        accelerated_steps = sum(m.ionic_steps for m in accelerated_metrics)
        baseline_records = sum(m.constant_potential_records for m in baseline_metrics)
        accelerated_records = sum(
            m.constant_potential_records for m in accelerated_metrics
        )
        aggregate_wall_speedup = _positive_ratio(
            baseline_elapsed,
            accelerated_elapsed,
        )
        max_abs_voltage_error = self._max_abs(
            [m.final_voltage_error for m in accelerated_metrics]
        )
        max_force = self._max([m.final_max_force for m in accelerated_metrics])
        label_match_complete = (
            len(self.missing_baseline_labels) == 0
            and len(self.missing_accelerated_labels) == 0
        )
        physical_converged = bool(
            len(self.cases) > 0
            and max_abs_voltage_error is not None
            and max_force is not None
            and max_abs_voltage_error <= float(self.voltage_tolerance)
            and max_force <= float(self.force_tolerance)
        )
        acceleration_validated = bool(
            physical_converged
            and label_match_complete
            and aggregate_wall_speedup is not None
            and aggregate_wall_speedup > 1.0
        )
        summary = {
            "cases": len(self.cases),
            "mean_wall_time_speedup": _finite_or_none(
                self._mean([case.report.wall_time_speedup for case in self.cases])
            ),
            "mean_ionic_step_speedup": _finite_or_none(
                self._mean([case.report.ionic_step_speedup for case in self.cases])
            ),
            "mean_constant_potential_record_speedup": _finite_or_none(
                self._mean(
                    [
                        case.report.constant_potential_record_speedup
                        for case in self.cases
                    ]
                )
            ),
            "aggregate_wall_time_speedup": _finite_or_none(aggregate_wall_speedup),
            "aggregate_ionic_step_speedup": _finite_or_none(
                _positive_ratio(baseline_steps, accelerated_steps)
            ),
            "aggregate_constant_potential_record_speedup": _finite_or_none(
                _positive_ratio(baseline_records, accelerated_records)
            ),
            "wall_time_saved_s": (
                None
                if baseline_elapsed is None or accelerated_elapsed is None
                else baseline_elapsed - accelerated_elapsed
            ),
            "ionic_steps_saved": int(baseline_steps - accelerated_steps),
            "constant_potential_records_saved": int(
                baseline_records - accelerated_records
            ),
            "max_abs_final_voltage_error": _finite_or_none(
                max_abs_voltage_error
            ),
            "max_final_force": _finite_or_none(max_force),
            "voltage_tolerance": float(self.voltage_tolerance),
            "force_tolerance": float(self.force_tolerance),
            "gp_proposals": int(sum(m.gp_proposals for m in accelerated_metrics)),
            "gp_charge_fallbacks": int(
                sum(m.gp_charge_fallbacks for m in accelerated_metrics)
            ),
            "gp_shared_training_records": int(
                sum(m.gp_shared_training_records for m in accelerated_metrics)
            ),
            "gp_shared_training_samples": int(
                sum(m.gp_shared_training_samples for m in accelerated_metrics)
            ),
            "physical_converged": physical_converged,
            "label_match_complete": label_match_complete,
            "acceleration_validated": acceleration_validated,
        }
        return {
            "baseline_root": str(self.baseline_root),
            "accelerated_root": str(self.accelerated_root),
            "summary": summary,
            "cases": [case.to_dict() for case in self.cases],
            "missing_baseline_labels": list(self.missing_baseline_labels),
            "missing_accelerated_labels": list(self.missing_accelerated_labels),
        }


def _positive_ratio(
    baseline_value: Optional[float],
    accelerated_value: Optional[float],
) -> Optional[float]:
    if baseline_value is None or accelerated_value is None:
        return None
    baseline_value = float(baseline_value)
    accelerated_value = float(accelerated_value)
    if baseline_value <= 0.0 or accelerated_value <= 0.0:
        return None
    return baseline_value / accelerated_value


def _parse_force_block(
    lines: Sequence[str],
    start: int,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], int]:
    i = start + 1
    while i < len(lines) and (
        not lines[i].strip() or set(lines[i].strip()) <= {"-"}
    ):
        i += 1
    rows: list[list[float]] = []
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped or set(stripped) <= {"-"}:
            break
        parts = stripped.split()
        if len(parts) < 6:
            break
        try:
            rows.append([float(x) for x in parts[:6]])
        except ValueError:
            break
        i += 1
    if not rows:
        return None, None, i
    arr = np.asarray(rows, dtype=float)
    return arr[:, :3], arr[:, 3:6], i


def _parse_vasp_selective_dynamics_mask(
    path: str | Path,
) -> Optional[np.ndarray]:
    """Return a boolean ``(n_atoms, 3)`` movable-DOF mask from POSCAR/CONTCAR.

    ``None`` means the file has no selective-dynamics flags, so every force
    component should be considered active.
    """

    poscar = Path(path).expanduser()
    if not poscar.exists() or poscar.stat().st_size == 0:
        return None
    lines = poscar.read_text(errors="replace").splitlines()
    if len(lines) < 8:
        return None
    index = 5
    try:
        counts = [int(value) for value in lines[index].split()]
    except ValueError:
        index += 1
        if index >= len(lines):
            return None
        try:
            counts = [int(value) for value in lines[index].split()]
        except ValueError:
            return None
    natoms = int(sum(counts))
    coord_index = index + 1
    if coord_index >= len(lines):
        return None
    if not lines[coord_index].strip().lower().startswith("s"):
        return None
    coord_index += 1
    data_start = coord_index + 1
    if len(lines) < data_start + natoms:
        return None
    mask: list[list[bool]] = []
    for line in lines[data_start : data_start + natoms]:
        parts = line.split()
        if len(parts) < 6:
            return None
        mask.append([part.upper().startswith("T") for part in parts[3:6]])
    return np.asarray(mask, dtype=bool)


def _find_vasp_active_dof_mask(outcar_path: str | Path) -> Optional[np.ndarray]:
    run_dir = Path(outcar_path).expanduser().parent
    for name in ("CONTCAR", "POSCAR"):
        mask = _parse_vasp_selective_dynamics_mask(run_dir / name)
        if mask is not None:
            return mask
    return None


def parse_vasp_constant_potential_outcar_text(
    text: str,
    source: Optional[str] = None,
    active_dof_mask: Optional[np.ndarray] = None,
    fallback_efermi_ref: Optional[float] = None,
    fallback_nelect: Optional[float] = None,
) -> list[VaspConstantPotentialRecord]:
    """Parse VASPsol++ constant-potential records from OUTCAR text.

    The parser follows the diagnostic block used by ``LSOL_SCF``:
    ``EFERMI``, ``EFERMI_ref``, ``NELECT``, ``new NELECT`` and optional
    ``capacitance``. The voltage error convention is
    ``U - U_target = -(EFERMI - EFERMI_ref)``.
    """

    lines = text.splitlines()
    records: list[VaspConstantPotentialRecord] = []
    active_mask = (
        None if active_dof_mask is None
        else np.asarray(active_dof_mask, dtype=bool)
    )
    latest_positions: Optional[np.ndarray] = None
    latest_forces: Optional[np.ndarray] = None
    latest_energy: Optional[float] = None
    latest_sigma0: Optional[float] = None
    latest_dos_efermi: Optional[float] = None
    global_efermi_ref = _finite_or_none(fallback_efermi_ref)
    global_nelect = _finite_or_none(fallback_nelect)

    pending: dict[str, float] = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if "POSITION" in line and "TOTAL-FORCE" in line:
            latest_positions, latest_forces, i = _parse_force_block(lines, i)
            continue

        m = _ENERGY_RE.search(line)
        if m:
            latest_energy = float(m.group("energy"))
            i += 1
            continue

        m = _SIGMA0_RE.search(line)
        if m:
            latest_sigma0 = float(m.group("energy"))
            i += 1
            continue

        m = _GLOBAL_NELECT_RE.search(line)
        if m and "new NELECT".lower() not in line.lower():
            global_nelect = float(m.group("nelect"))
            i += 1
            continue

        m = _GLOBAL_EFERMI_REF_RE.search(line)
        if m and _EFERMI_RE.search(line) is None:
            global_efermi_ref = float(m.group("ref"))
            i += 1
            continue

        m = _DOS_EFERMI_RE.search(line)
        if m:
            latest_dos_efermi = float(m.group("efermi"))
            i += 1
            continue

        m = _EFERMI_RE.search(line)
        if m:
            pending = {
                "efermi": float(m.group("efermi")),
                "efermi_ref": float(m.group("ref")),
            }
            i += 1
            continue

        m = _QSOL_RE.search(line)
        if m and pending:
            pending["q_sol"] = float(m.group("qsol"))
            pending["q_mu"] = float(m.group("qmu"))
            i += 1
            continue

        m = _NELECT_RE.search(line)
        if m and pending and latest_energy is not None:
            pending["electron_number"] = float(m.group("nelect"))
            pending["suggested_electron_number"] = float(m.group("new"))
            cap = None
            j = i + 1
            while j < min(len(lines), i + 4):
                cap_match = _CAP_RE.search(lines[j])
                if cap_match:
                    cap = float(cap_match.group("cap"))
                    break
                j += 1
            if cap is not None:
                pending["capacitance"] = cap
            records.append(
                VaspConstantPotentialRecord(
                    energy=float(latest_energy),
                    efermi=float(pending["efermi"]),
                    efermi_ref=float(pending["efermi_ref"]),
                    electron_number=float(pending["electron_number"]),
                    suggested_electron_number=float(
                        pending["suggested_electron_number"]
                    ),
                    capacitance=(
                        None if "capacitance" not in pending
                        else float(pending["capacitance"])
                    ),
                    positions=(
                        None if latest_positions is None
                        else latest_positions.copy()
                    ),
                    forces=None if latest_forces is None else latest_forces.copy(),
                    active_dof_mask=(
                        None if active_mask is None else active_mask.copy()
                    ),
                    energy_sigma0=latest_sigma0,
                    q_sol=pending.get("q_sol"),
                    q_mu=pending.get("q_mu"),
                    source=source,
                )
            )
            pending = {}
            i += 1
            continue

        i += 1

    # Some completed relaxations end after the final force/energy block without
    # another LSOL_SCF adjustment block. Keep the last electronic diagnostics but
    # refresh the final energy and forces.
    if (
        records
        and latest_energy is not None
        and (records[-1].energy != latest_energy)
    ):
        last = records[-1]
        efermi = latest_dos_efermi if latest_dos_efermi is not None else last.efermi
        efermi_ref = (
            global_efermi_ref if global_efermi_ref is not None
            else last.efermi_ref
        )
        records.append(
            VaspConstantPotentialRecord(
                energy=float(latest_energy),
                efermi=float(efermi),
                efermi_ref=float(efermi_ref),
                electron_number=(
                    float(last.suggested_electron_number)
                    if last.suggested_electron_number is not None
                    else float(last.electron_number)
                ),
                suggested_electron_number=last.suggested_electron_number,
                capacitance=last.capacitance,
                positions=None if latest_positions is None else latest_positions.copy(),
                forces=None if latest_forces is None else latest_forces.copy(),
                active_dof_mask=None if active_mask is None else active_mask.copy(),
                energy_sigma0=latest_sigma0,
                q_sol=last.q_sol,
                q_mu=last.q_mu,
                source=source,
            )
        )
    if (
        not records
        and latest_energy is not None
        and latest_dos_efermi is not None
        and global_efermi_ref is not None
        and global_nelect is not None
    ):
        records.append(
            VaspConstantPotentialRecord(
                energy=float(latest_energy),
                efermi=float(latest_dos_efermi),
                efermi_ref=float(global_efermi_ref),
                electron_number=float(global_nelect),
                suggested_electron_number=None,
                capacitance=None,
                positions=None if latest_positions is None else latest_positions.copy(),
                forces=None if latest_forces is None else latest_forces.copy(),
                active_dof_mask=None if active_mask is None else active_mask.copy(),
                energy_sigma0=latest_sigma0,
                source=source,
            )
        )
    if records and latest_dos_efermi is not None:
        records[-1] = replace(
            records[-1],
            efermi=float(latest_dos_efermi),
            efermi_ref=(
                records[-1].efermi_ref
                if global_efermi_ref is None
                else float(global_efermi_ref)
            ),
        )
    # Fixed-NELECT runs omit q_sol diagnostics; recover it from POTCAR valences.
    valences = re.search(r"^\s*ZVAL\s*=([^\n]+)", text, re.MULTILINE)
    counts = re.search(r"ions per type\s*=([^\n]+)", text)
    if valences is not None and counts is not None:
        zvals = [float(value) for value in valences.group(1).split()]
        nions = [int(value) for value in counts.group(1).split()]
        if len(zvals) != len(nions):
            raise ValueError("OUTCAR ZVAL and ions-per-type counts differ")
        neutral_nelect = sum(z*n for z, n in zip(zvals, nions))
        records = [replace(record, q_sol=record.electron_number-neutral_nelect)
                   for record in records]
    return records


def parse_vasp_constant_potential_outcar(
    path: str | Path,
) -> list[VaspConstantPotentialRecord]:
    path = Path(path).expanduser()
    active_dof_mask = _find_vasp_active_dof_mask(path)
    incar = path.parent / "INCAR"
    return parse_vasp_constant_potential_outcar_text(
        path.read_text(errors="replace"),
        source=str(path),
        active_dof_mask=active_dof_mask,
        fallback_efermi_ref=_read_incar_efermi_ref(incar),
        fallback_nelect=_read_incar_nelect(incar),
    )


def parse_vasp_runtime_metrics_outcar_text(
    text: str,
    source: Optional[str] = None,
    active_dof_mask: Optional[np.ndarray] = None,
) -> VaspRuntimeMetrics:
    """Parse VASP runtime metrics needed for acceleration benchmarking."""

    lines = str(text).splitlines()
    ionic_steps = sum(
        1 for line in lines if "POSITION" in line and "TOTAL-FORCE" in line
    )
    elapsed: Optional[float] = None
    for line in lines:
        match = _ELAPSED_TIME_RE.search(line)
        if match:
            elapsed = float(match.group("seconds"))
    records = parse_vasp_constant_potential_outcar_text(
        text,
        source=source,
        active_dof_mask=active_dof_mask,
    )
    last = records[-1] if records else None
    return VaspRuntimeMetrics(
        source=source,
        ionic_steps=int(ionic_steps),
        constant_potential_records=len(records),
        elapsed_time_s=elapsed,
        final_voltage_error=None if last is None else float(last.voltage_error),
        final_max_force=None if last is None else float(last.max_force),
    )


def parse_vasp_runtime_metrics_outcar(path: str | Path) -> VaspRuntimeMetrics:
    path = Path(path).expanduser()
    active_dof_mask = _find_vasp_active_dof_mask(path)
    return parse_vasp_runtime_metrics_outcar_text(
        path.read_text(errors="replace"),
        source=str(path),
        active_dof_mask=active_dof_mask,
    )


def append_vasp_singlepoint_traj_record(
    loop_root: str | Path,
    run_dir: str | Path,
    iteration: int,
    outcar_name: str = "OUTCAR",
    traj_name: str = "singlepoint_traj.jsonl",
    report_name: str = "potentiostat_report.json",
) -> dict[str, Any]:
    """Append compact metrics for one VASP single point to a JSONL trajectory."""

    root = Path(loop_root).expanduser()
    run = Path(run_dir).expanduser()
    outcar = run / outcar_name
    if not outcar.exists():
        raise FileNotFoundError(f"missing OUTCAR for trajectory record: {outcar}")
    text = outcar.read_text(errors="replace")
    active_dof_mask = _find_vasp_active_dof_mask(outcar)
    metrics = parse_vasp_runtime_metrics_outcar_text(
        text,
        source=str(outcar),
        active_dof_mask=active_dof_mask,
    )
    records = parse_vasp_constant_potential_outcar_text(
        text,
        source=str(outcar),
        active_dof_mask=active_dof_mask,
    )
    last = records[-1] if records else None
    record = {
        "iteration": int(iteration),
        "run_dir": str(run),
        "outcar": str(outcar),
        "outcar_size_bytes": int(outcar.stat().st_size),
        "ionic_steps": int(metrics.ionic_steps),
        "constant_potential_records": int(metrics.constant_potential_records),
        "elapsed_time_s": metrics.elapsed_time_s,
        "energy": None if last is None else float(last.energy),
        "efermi": None if last is None else float(last.efermi),
        "efermi_ref": None if last is None else float(last.efermi_ref),
        "voltage_error": metrics.final_voltage_error,
        "max_force": metrics.final_max_force,
        "raw_max_force": None if last is None else float(last.raw_max_force),
        "electron_number": None if last is None else float(last.electron_number),
        "suggested_electron_number": (
            None
            if last is None or last.suggested_electron_number is None
            else float(last.suggested_electron_number)
        ),
        "capacitance": (
            None if last is None or last.capacitance is None
            else float(last.capacitance)
        ),
    }
    report_path = run / report_name
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}
        record["proposal_reason"] = report.get("reason")
        record["proposal_next_nelect"] = report.get("next_nelect")
        if "gp_geometry" in report:
            record["gp_geometry"] = report.get("gp_geometry")
        if "gp_charge" in report:
            record["gp_charge"] = report.get("gp_charge")
    root.mkdir(parents=True, exist_ok=True)
    traj = root / traj_name
    with traj.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def parse_vasp_runtime_metrics_singlepoint_traj(
    path: str | Path,
) -> VaspRuntimeMetrics:
    """Aggregate compact single-point JSONL records from a loop run."""

    path = Path(path).expanduser()
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    elapsed_values = [record.get("elapsed_time_s") for record in records]
    elapsed: Optional[float]
    if records and all(value is not None for value in elapsed_values):
        elapsed = float(sum(float(value) for value in elapsed_values))
    else:
        elapsed = None
    return VaspRuntimeMetrics(
        source=str(path),
        ionic_steps=int(sum(int(record.get("ionic_steps") or 0) for record in records)),
        constant_potential_records=int(
            sum(int(record.get("constant_potential_records") or 0) for record in records)
        ),
        elapsed_time_s=elapsed,
        final_voltage_error=(
            None
            if not records or records[-1].get("voltage_error") is None
            else float(records[-1]["voltage_error"])
        ),
        final_max_force=(
            None
            if not records or records[-1].get("max_force") is None
            else float(records[-1]["max_force"])
        ),
        gp_proposals=int(
            sum(
                1
                for record in records
                if record.get("gp_geometry") is not None
                or record.get("gp_charge") is not None
            )
        ),
        gp_charge_fallbacks=int(
            sum(
                1
                for record in records
                if isinstance(record.get("gp_geometry"), dict)
                and bool(record["gp_geometry"].get("charge_fallback"))
            )
        ),
        gp_charge_proposals=int(
            sum(1 for record in records if record.get("gp_charge") is not None)
        ),
        gp_charge_selected=int(
            sum(
                1
                for record in records
                if isinstance(record.get("gp_charge"), dict)
                and bool(record["gp_charge"].get("selected"))
            )
        ),
        gp_charge_rejected=int(
            sum(
                1
                for record in records
                if isinstance(record.get("gp_charge"), dict)
                and not bool(record["gp_charge"].get("selected"))
            )
        ),
        gp_shared_training_records=int(
            sum(
                _int_from_mapping(record["gp_geometry"], "shared_training_records")
                for record in records
                if isinstance(record.get("gp_geometry"), dict)
            )
            + sum(
                _int_from_mapping(record["gp_charge"], "shared_training_records")
                for record in records
                if isinstance(record.get("gp_charge"), dict)
            )
        ),
        gp_shared_training_samples=int(
            sum(
                _int_from_mapping(record["gp_geometry"], "shared_training_samples")
                for record in records
                if isinstance(record.get("gp_geometry"), dict)
            )
            + sum(
                _int_from_mapping(record["gp_charge"], "shared_training_samples")
                for record in records
                if isinstance(record.get("gp_charge"), dict)
            )
        ),
        final_proposal_reason=(
            None
            if not records
            else records[-1].get("proposal_reason")
        ),
    )


def compare_vasp_runtime_metrics(
    baseline: VaspRuntimeMetrics,
    accelerated: VaspRuntimeMetrics,
) -> VaspRuntimeBenchmarkReport:
    wall_speedup = _positive_ratio(
        baseline.elapsed_time_s,
        accelerated.elapsed_time_s,
    )
    wall_saved = None
    if baseline.elapsed_time_s is not None and accelerated.elapsed_time_s is not None:
        wall_saved = float(baseline.elapsed_time_s) - float(
            accelerated.elapsed_time_s
        )
    return VaspRuntimeBenchmarkReport(
        baseline=baseline,
        accelerated=accelerated,
        wall_time_speedup=wall_speedup,
        wall_time_saved_s=wall_saved,
        ionic_step_speedup=_positive_ratio(
            baseline.ionic_steps,
            accelerated.ionic_steps,
        ),
        ionic_steps_saved=int(baseline.ionic_steps) - int(accelerated.ionic_steps),
        constant_potential_record_speedup=_positive_ratio(
            baseline.constant_potential_records,
            accelerated.constant_potential_records,
        ),
        constant_potential_records_saved=(
            int(baseline.constant_potential_records)
            - int(accelerated.constant_potential_records)
        ),
    )


def compare_vasp_runtime_outcars(
    baseline_path: str | Path,
    accelerated_path: str | Path,
) -> VaspRuntimeBenchmarkReport:
    return compare_vasp_runtime_metrics(
        parse_vasp_runtime_metrics_outcar(baseline_path),
        parse_vasp_runtime_metrics_outcar(accelerated_path),
    )


def _outcar_map_by_child_dir(
    root: Path,
    outcar_name: str,
) -> dict[str, Path]:
    mapped: dict[str, Path] = {}
    if not root.is_dir():
        raise FileNotFoundError(f"benchmark root does not exist: {root}")
    direct = root / outcar_name
    if direct.exists():
        mapped[root.name] = direct
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        outcar = child / outcar_name
        if outcar.exists():
            mapped[child.name] = outcar
    return mapped


def _outcar_map_by_loop_state(
    root: Path,
    outcar_name: str,
    require_converged: bool = True,
) -> dict[str, Path]:
    mapped: dict[str, Path] = {}
    if not root.is_dir():
        raise FileNotFoundError(f"loop benchmark root does not exist: {root}")
    loops_root = root / "loops" if (root / "loops").is_dir() else root
    for child in sorted(loops_root.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        state_path = child / "constant_potential_loop_state.json"
        if not state_path.exists():
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if require_converged and not bool(state.get("converged", False)):
            continue
        current_dir = Path(state.get("current_dir", ""))
        if not current_dir.is_absolute():
            current_dir = child / current_dir
        outcar = current_dir / outcar_name
        if outcar.exists():
            mapped[child.name] = outcar
    return mapped


def _runtime_metrics_map_by_loop_state(
    root: Path,
    outcar_name: str,
    require_converged: bool = True,
) -> dict[str, VaspRuntimeMetrics]:
    mapped: dict[str, VaspRuntimeMetrics] = {}
    if not root.is_dir():
        raise FileNotFoundError(f"loop benchmark root does not exist: {root}")
    loops_root = root / "loops" if (root / "loops").is_dir() else root
    for child in sorted(loops_root.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        state_path = child / "constant_potential_loop_state.json"
        if not state_path.exists():
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if require_converged and not bool(state.get("converged", False)):
            continue
        traj_path = child / "singlepoint_traj.jsonl"
        if traj_path.exists():
            mapped[child.name] = parse_vasp_runtime_metrics_singlepoint_traj(
                traj_path
            )
            continue
        current_dir = Path(state.get("current_dir", ""))
        if not current_dir.is_absolute():
            current_dir = child / current_dir
        outcar = current_dir / outcar_name
        if outcar.exists():
            mapped[child.name] = parse_vasp_runtime_metrics_outcar(outcar)
    return mapped


def _loop_manifest_entries(root: Path) -> list[dict[str, Any]]:
    manifest = root / "voltage_sweep_loop_manifest.json"
    if not manifest.exists():
        return []
    data = json.loads(manifest.read_text(encoding="utf-8"))
    entries = data.get("loops", [])
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict)]


def _resolve_loop_root(root: Path, loops_root: Path, value: Any) -> Path:
    if value is None:
        return loops_root
    candidate = Path(str(value)).expanduser()
    if candidate.is_absolute():
        return candidate
    if (root / candidate).exists():
        return root / candidate
    return loops_root / candidate


def _loop_status_metrics(
    loop_dir: Path,
    state: dict[str, Any],
    outcar_name: str,
) -> tuple[Optional[VaspRuntimeMetrics], Optional[Path]]:
    current_dir_value = state.get("current_dir")
    if current_dir_value is None:
        current_dir = None
    else:
        current_dir = Path(str(current_dir_value)).expanduser()
        if not current_dir.is_absolute():
            current_dir = loop_dir / current_dir
    traj_path = loop_dir / "singlepoint_traj.jsonl"
    if traj_path.exists():
        return parse_vasp_runtime_metrics_singlepoint_traj(traj_path), current_dir
    if current_dir is None:
        return None, None
    outcar = current_dir / outcar_name
    if outcar.exists():
        return parse_vasp_runtime_metrics_outcar(outcar), current_dir
    return None, current_dir


def _pending_loop_proposal(
    current_dir: Optional[Path],
    outcar_name: str,
    report_name: str = "potentiostat_report.json",
) -> tuple[Optional[str], Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    if current_dir is None:
        return None, None, None
    if (current_dir / outcar_name).exists():
        return None, None, None
    report_path = current_dir / report_name
    if not report_path.exists():
        return None, None, None
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None, None, None
    gp_geometry = report.get("gp_geometry")
    gp_charge = report.get("gp_charge")
    return (
        report.get("reason"),
        gp_geometry if isinstance(gp_geometry, dict) else None,
        gp_charge if isinstance(gp_charge, dict) else None,
    )


def collect_vasp_voltage_sweep_loop_status(
    root: str | Path,
    outcar_name: str = "OUTCAR",
    voltage_tolerance: float = 0.05,
    force_tolerance: float = 0.05,
) -> VaspVoltageSweepLoopStatusReport:
    """Summarize convergence state for a generated voltage-sweep loop batch."""

    root_path = Path(root).expanduser()
    if not root_path.is_dir():
        raise FileNotFoundError(f"sweep status root does not exist: {root_path}")
    loops_root = root_path / "loops" if (root_path / "loops").is_dir() else root_path
    entries = _loop_manifest_entries(root_path)
    if entries:
        loop_specs = [
            (
                _resolve_loop_root(root_path, loops_root, entry.get("loop_root")),
                (
                    None
                    if entry.get("target_efermi_ref") is None
                    else float(entry["target_efermi_ref"])
                ),
            )
            for entry in entries
        ]
    else:
        loop_specs = [
            (child, None)
            for child in sorted(loops_root.iterdir(), key=lambda path: path.name)
            if child.is_dir()
        ]

    cases: list[VaspVoltageSweepLoopStatusCase] = []
    for loop_dir, target_ref in loop_specs:
        label = loop_dir.name
        state_path = loop_dir / "constant_potential_loop_state.json"
        if not state_path.exists():
            cases.append(
                VaspVoltageSweepLoopStatusCase(
                    label=label,
                    loop_root=loop_dir,
                    status="missing_state",
                    target_efermi_ref=target_ref,
                    state_path=state_path,
                )
            )
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        metrics, current_dir = _loop_status_metrics(loop_dir, state, outcar_name)
        if bool(state.get("converged", False)):
            status = "converged"
        elif bool(state.get("stopped", False)):
            status = "stopped"
        else:
            status = "running"
        if metrics is None and status in {"converged", "stopped"}:
            status = "missing_output"
        pending_reason, pending_gp_geometry, pending_gp_charge = _pending_loop_proposal(
            current_dir,
            outcar_name,
        )
        cases.append(
            VaspVoltageSweepLoopStatusCase(
                label=label,
                loop_root=loop_dir,
                status=status,
                target_efermi_ref=target_ref,
                state_path=state_path,
                current_dir=current_dir,
                stop_reason=state.get("stop_reason"),
                metrics=metrics,
                pending_proposal_reason=pending_reason,
                pending_gp_geometry=pending_gp_geometry,
                pending_gp_charge=pending_gp_charge,
            )
        )
    return VaspVoltageSweepLoopStatusReport(
        root=root_path,
        cases=cases,
        voltage_tolerance=voltage_tolerance,
        force_tolerance=force_tolerance,
    )


def write_vasp_voltage_sweep_rerun_driver(
    status_report: VaspVoltageSweepLoopStatusReport,
    script_path: str | Path,
    statuses: Sequence[str] = ("running",),
    max_parallel_loops: int = 1,
) -> Path:
    """Write a driver that reruns only selected non-terminal voltage loops."""

    selected_statuses = {str(status) for status in statuses}
    scripts: list[VaspConstantPotentialLoopScript] = []
    for case in status_report.cases:
        if case.status not in selected_statuses:
            continue
        run_script = case.loop_root / "run_loop.sh"
        if not run_script.exists():
            continue
        scripts.append(
            VaspConstantPotentialLoopScript(
                path=run_script,
                loop_root=case.loop_root,
                vasp_command="",
                advance_command="",
                max_iterations=0,
            )
        )
    return _write_voltage_sweep_loop_driver_script(
        script_path,
        scripts,
        max_parallel_loops=max_parallel_loops,
    )


def collect_vasp_runtime_benchmark_suite(
    baseline_root: str | Path,
    accelerated_root: str | Path,
    outcar_name: str = "OUTCAR",
    voltage_tolerance: float = 0.05,
    force_tolerance: float = 0.05,
) -> VaspRuntimeBenchmarkSuite:
    """Compare matched OUTCARs under two voltage-sweep result roots."""

    baseline = Path(baseline_root).expanduser()
    accelerated = Path(accelerated_root).expanduser()
    baseline_map = _outcar_map_by_child_dir(baseline, outcar_name)
    accelerated_map = _outcar_map_by_child_dir(accelerated, outcar_name)
    labels = sorted(set(baseline_map) & set(accelerated_map))
    cases = [
        VaspRuntimeBenchmarkCase(
            label=label,
            report=compare_vasp_runtime_outcars(
                baseline_map[label],
                accelerated_map[label],
            ),
        )
        for label in labels
    ]
    return VaspRuntimeBenchmarkSuite(
        baseline_root=baseline,
        accelerated_root=accelerated,
        cases=cases,
        missing_baseline_labels=sorted(set(accelerated_map) - set(baseline_map)),
        missing_accelerated_labels=sorted(set(baseline_map) - set(accelerated_map)),
        voltage_tolerance=float(voltage_tolerance),
        force_tolerance=float(force_tolerance),
    )


def collect_vasp_batch_loop_runtime_benchmark_suite(
    baseline_root: str | Path,
    batch_loop_root: str | Path,
    outcar_name: str = "OUTCAR",
    require_converged: bool = True,
    voltage_tolerance: float = 0.05,
    force_tolerance: float = 0.05,
) -> VaspRuntimeBenchmarkSuite:
    """Compare baseline sweep OUTCARs with batch-loop single-point costs."""

    baseline = Path(baseline_root).expanduser()
    batch = Path(batch_loop_root).expanduser()
    accelerated = batch / "loops" if (batch / "loops").is_dir() else batch
    baseline_map = _outcar_map_by_child_dir(baseline, outcar_name)
    accelerated_map = _runtime_metrics_map_by_loop_state(
        batch,
        outcar_name,
        require_converged=require_converged,
    )
    labels = sorted(set(baseline_map) & set(accelerated_map))
    cases = [
        VaspRuntimeBenchmarkCase(
            label=label,
            report=compare_vasp_runtime_metrics(
                parse_vasp_runtime_metrics_outcar(baseline_map[label]),
                accelerated_map[label],
            ),
        )
        for label in labels
    ]
    return VaspRuntimeBenchmarkSuite(
        baseline_root=baseline,
        accelerated_root=accelerated,
        cases=cases,
        missing_baseline_labels=sorted(set(accelerated_map) - set(baseline_map)),
        missing_accelerated_labels=sorted(set(baseline_map) - set(accelerated_map)),
        voltage_tolerance=float(voltage_tolerance),
        force_tolerance=float(force_tolerance),
    )


def estimate_capacitance_from_records(
    records: Sequence[VaspConstantPotentialRecord],
    fallback: float = 1.0,
    min_abs_du: float = 1e-4,
) -> float:
    """Estimate positive effective capacitance ``dN_e/dU`` from records."""

    config = PhysicalConstraintConfig(
        min_voltage_span_for_capacitance=float(min_abs_du),
    )
    estimate = estimate_constrained_capacitance(
        records,
        config,
        fallback=fallback,
    )
    if not estimate.used_fallback:
        return float(estimate.value)
    explicit = [
        float(r.capacitance)
        for r in records
        if r.capacitance is not None
        and np.isfinite(r.capacitance)
        and r.capacitance > 0.0
    ]
    if explicit:
        return float(np.median(explicit))
    return float(estimate.value)


def estimate_constrained_capacitance(
    records: Sequence[VaspConstantPotentialRecord],
    config: PhysicalConstraintConfig,
    fallback: float = 1.0,
) -> CapacitanceEstimate:
    """Estimate capacitance while rejecting nonphysical VASPsol++ pairs."""

    if len(records) < 2:
        return CapacitanceEstimate(float(fallback), 0, 0, True)
    caps: list[float] = []
    rejected = 0
    for prev, cur in zip(records[:-1], records[1:]):
        du = float(cur.voltage_error - prev.voltage_error)
        dne = float(cur.electron_number - prev.electron_number)
        if abs(du) < float(config.min_voltage_span_for_capacitance):
            rejected += 1
            continue
        if abs(dne) < float(config.min_ne_span_for_capacitance):
            rejected += 1
            continue
        # Positive effective capacitance for the correction
        # N_next = N + C_eff * (U - U_target) uses C_eff = -dN/dU.
        cap = -dne / du
        if not np.isfinite(cap) or cap < float(config.min_capacitance):
            rejected += 1
            continue
        if config.max_capacitance is not None:
            if cap > float(config.max_capacitance):
                rejected += 1
                continue
        caps.append(float(cap))
    if not caps:
        return CapacitanceEstimate(float(fallback), 0, rejected, True)
    return CapacitanceEstimate(
        value=float(np.median(caps)),
        used_pairs=len(caps),
        rejected_pairs=rejected,
        used_fallback=False,
    )


def propose_next_electron_number(
    current_nelect: float,
    voltage_error: float,
    capacitance: float,
    damping: float = 0.5,
    max_delta_ne: Optional[float] = 0.25,
    bounds: Optional[tuple[float, float]] = None,
) -> float:
    """Return a damped constant-potential electron-number update."""

    cap = max(float(capacitance), 0.0)
    step = float(damping) * cap * float(voltage_error)
    if max_delta_ne is not None:
        limit = abs(float(max_delta_ne))
        step = float(np.clip(step, -limit, limit))
    proposed = float(current_nelect) + step
    if bounds is not None:
        proposed = float(np.clip(proposed, float(bounds[0]), float(bounds[1])))
    return proposed


@dataclass
class ConstantPotentialRunResult:
    samples: list[ConstantPotentialSample]
    last_candidate: Optional[ConstantPotentialOptimizationResult]
    converged: bool
    iterations: int


def _max_force(forces: np.ndarray) -> float:
    return max_force_norm(forces)


def _candidate_atoms_from_x(
    reference_atoms: Any,
    x: Sequence[float],
    active_dof_indices: Optional[Sequence[int]] = None,
) -> Any:
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    return atoms_from_gp_vector(
        reference_atoms,
        x_arr[:-1],
        active_dof_indices=active_dof_indices,
    )


def run_constant_potential_active_learning(
    initial_samples: Sequence[ConstantPotentialSample],
    initial_x: Sequence[float],
    real_single_point: Callable[[Any, float], ConstantPotentialSample],
    objective_config: ConstantPotentialObjectiveConfig,
    active_learning_config: Optional[ConstantPotentialActiveLearningConfig] = None,
    active_dof_indices: Optional[Sequence[int]] = None,
    max_iterations: int = 20,
    surrogate_kwargs: Optional[Mapping[str, Any]] = None,
    optimizer_maxiter: int = 200,
) -> ConstantPotentialRunResult:
    """Run a compact train -> optimize -> real single-point active loop."""

    samples = list(initial_samples)
    if not samples:
        raise ValueError("initial_samples must contain at least one sample")
    learner = ConstantPotentialActiveLearner(
        active_learning_config or ConstantPotentialActiveLearningConfig()
    )
    x0 = np.asarray(initial_x, dtype=float).reshape(-1)
    last: Optional[ConstantPotentialOptimizationResult] = None
    converged = False
    for iteration in range(int(max_iterations)):
        surrogate = ConstantPotentialGPSurrogate.from_samples(
            samples,
            active_dof_indices=active_dof_indices,
            **dict(surrogate_kwargs or {}),
        )
        optimizer = ConstantPotentialOptimizer(surrogate, objective_config)
        last = optimizer.optimize(x0, maxiter=optimizer_maxiter)
        candidate_atoms = _candidate_atoms_from_x(
            samples[-1].atoms,
            last.x,
            active_dof_indices=active_dof_indices,
        )
        sample = real_single_point(candidate_atoms, float(last.x[-1]))
        samples.append(sample)
        converged = learner.update_convergence(
            max_force=_max_force(sample.forces),
            voltage_error=sample.voltage - objective_config.target_voltage,
            uncertainty=last.prediction.uncertainty,
        )
        x0 = last.x
        if converged:
            return ConstantPotentialRunResult(
                samples=samples,
                last_candidate=last,
                converged=True,
                iterations=iteration + 1,
            )
    return ConstantPotentialRunResult(
        samples=samples,
        last_candidate=last,
        converged=converged,
        iterations=int(max_iterations),
    )


__all__ = [
    "ASECalculatorConstantPotentialBaseline",
    "CapacitanceEstimate",
    "ChargeBranchDiagnostic",
    "ConstantPotentialActiveLearner",
    "ConstantPotentialActiveLearningConfig",
    "ConstantPotentialBaselinePrediction",
    "ConstantPotentialGPSurrogate",
    "ConstantPotentialObjectiveConfig",
    "ConstantPotentialOptimizationResult",
    "ConstantPotentialOptimizer",
    "ConstantPotentialPrediction",
    "ConstantPotentialRunResult",
    "ConstantPotentialSample",
    "ConstantPotentialTrainingSet",
    "ConstraintReport",
    "DampedPotentiostatConfig",
    "DampedPotentiostatController",
    "LocalChargeQuadraticModel",
    "PhysicalConstraintConfig",
    "PotentiostatReplayReport",
    "PotentiostatStepProposal",
    "PotentialReference",
    "ProgressiveVoltageSweepStep",
    "VaspGPGeometryProposalConfig",
    "VaspRestartPreparation",
    "VaspRestartPreparationConfig",
    "VoltageSweepAcquisitionConfig",
    "VoltageSweepCandidate",
    "VoltageSweepPrior",
    "VoltageSweepTarget",
    "ArrayAtoms",
    "VaspConstantPotentialRecord",
    "VaspConstantPotentialRunDecision",
    "VaspConstantPotentialWorkflowResult",
    "VaspConstantPotentialLoopState",
    "VaspConstantPotentialLoopScript",
    "VaspVoltageSweepLoopPreparation",
    "VaspVoltageSweepLoopStatusCase",
    "VaspVoltageSweepLoopStatusReport",
    "VaspVoltageSweepPreparation",
    "VaspAccelerationAudit",
    "VaspRuntimeBenchmarkReport",
    "VaspRuntimeBenchmarkCase",
    "VaspRuntimeBenchmarkSuite",
    "VaspRuntimeMetrics",
    "audit_vasp_constant_potential_acceleration",
    "advance_vasp_constant_potential_loop",
    "append_vasp_singlepoint_traj_record",
    "compare_vasp_runtime_metrics",
    "compare_vasp_runtime_outcars",
    "collect_vasp_batch_loop_runtime_benchmark_suite",
    "collect_vasp_runtime_benchmark_suite",
    "collect_vasp_voltage_sweep_loop_status",
    "diagnose_charge_branch",
    "decide_vasp_constant_potential_restart",
    "estimate_capacitance_from_records",
    "estimate_constrained_capacitance",
    "generate_voltage_scan_targets",
    "generate_voltage_sweep_initial_candidates",
    "initialize_vasp_constant_potential_loop",
    "write_vasp_constant_potential_loop_script",
    "write_vasp_constant_potential_simple_loop_script",
    "parse_vasp_constant_potential_outcar",
    "parse_vasp_constant_potential_outcar_text",
    "parse_vasp_runtime_metrics_outcar",
    "parse_vasp_runtime_metrics_singlepoint_traj",
    "parse_vasp_runtime_metrics_outcar_text",
    "plan_progressive_voltage_sweep_targets",
    "prepare_damped_potentiostat_restart",
    "prepare_transfer_learning_voltage_sweep_loops",
    "prepare_transfer_learning_voltage_sweep_restarts",
    "prepare_vasp_constant_potential_next_step",
    "prepare_voltage_transfer_restart",
    "prepare_voltage_sweep_restarts",
    "propose_next_electron_number",
    "propose_nelect_for_target_efermi_ref",
    "propose_nelectron_from_quadratic",
    "rank_voltage_sweep_candidates",
    "replay_potentiostat_history",
    "set_incar_nelect_text",
    "set_incar_efermi_ref_text",
    "update_incar_tag_text",
    "run_constant_potential_active_learning",
    "validate_vasp_record",
    "write_vasp_voltage_sweep_rerun_driver",
]
