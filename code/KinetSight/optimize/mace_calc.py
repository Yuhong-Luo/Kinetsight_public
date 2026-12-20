"""In-process MACE calculator for ML-NEB delta-learning workflows."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

__all__ = ["MACEBaselineCalculator"]


DEFAULT_MODEL_PATH = Path(
    "mace-mpa-0-medium.model"
)


def _optional_positive_int(value, name: str) -> Optional[int]:
    """Parse an optional positive integer from an argument or environment."""
    if value is None or str(value).strip() == "":
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    if isinstance(value, (int, np.integer)):
        parsed = int(value)
    elif isinstance(value, str):
        try:
            parsed = int(value.strip())
        except ValueError as exc:
            raise ValueError(
                f"{name} must be a positive integer"
            ) from exc
    else:
        raise ValueError(f"{name} must be a positive integer")
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


class MACEBaselineCalculator(Calculator):
    """ASE calculator that keeps one MACE model loaded in-process.

    This avoids the file-based ``python run_mace.py`` cold start on every
    delta-learning force call.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        model_path: Optional[Union[str, os.PathLike]] = None,
        device: Optional[str] = None,
        default_dtype: Optional[str] = None,
        head: Optional[str] = None,
        num_threads: Optional[int] = None,
        interop_threads: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        env_model = os.environ.get("MACE_MODEL_PATH")
        self.model_path = Path(model_path or env_model or DEFAULT_MODEL_PATH)
        self.device = device or os.environ.get("MACE_DEVICE", "cpu")
        self.default_dtype = (
            default_dtype or os.environ.get("MACE_DTYPE", "float32")
        )
        self.head = head or os.environ.get("MACE_HEAD")
        self.num_threads = _optional_positive_int(
            num_threads
            if num_threads is not None
            else os.environ.get("MACE_NUM_THREADS"),
            "MACE_NUM_THREADS",
        )
        requested_interop = (
            interop_threads
            if interop_threads is not None
            else os.environ.get("MACE_INTEROP_THREADS")
        )
        if requested_interop is None and self.num_threads is not None:
            requested_interop = 1
        self.interop_threads = _optional_positive_int(
            requested_interop, "MACE_INTEROP_THREADS"
        )
        self._torch_threads_configured = False
        self._calc = None
        # Count successful, cache-miss ASE ``calculate`` calls.  Each one is
        # one batched MACE model evaluation for the supplied structure.
        self.model_evaluations = 0

    def calculate(
        self,
        atoms=None,
        properties=None,
        system_changes=all_changes,
    ):
        if properties is None:
            properties = self.implemented_properties
        super().calculate(atoms, properties, system_changes)

        calc = self._load_calc()
        calc.calculate(atoms, properties, system_changes)
        self.model_evaluations += 1

        self.results = {
            "energy": float(calc.results["energy"]),
            "forces": np.asarray(calc.results["forces"], dtype=float),
        }

    def reset_model_evaluations(self) -> int:
        """Reset and return the number of successful MACE evaluations."""
        previous = int(self.model_evaluations)
        self.model_evaluations = 0
        return previous

    def _load_calc(self):
        if self._calc is not None:
            return self._calc
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"MACE model not found: {self.model_path}. "
                "Set MACE_MODEL_PATH or pass model_path."
            )

        self._configure_torch_threads()
        from mace.calculators import MACECalculator

        calc_kwargs = dict(
            model_paths=str(self.model_path),
            device=self.device,
            default_dtype=self.default_dtype,
        )
        if self.head:
            calc_kwargs["head"] = self.head
        self._calc = MACECalculator(**calc_kwargs)
        return self._calc

    def _configure_torch_threads(self) -> None:
        """Apply optional PyTorch-only CPU settings before loading MACE."""
        if self._torch_threads_configured:
            return
        if self.num_threads is None and self.interop_threads is None:
            self._torch_threads_configured = True
            return

        import torch

        if self.num_threads is not None:
            torch.set_num_threads(self.num_threads)
        if self.interop_threads is not None:
            try:
                torch.set_num_interop_threads(self.interop_threads)
            except RuntimeError:
                # PyTorch permits this setting only before inter-op work starts.
                # Reusing an already-initialized interpreter remains safe.
                pass
        self._torch_threads_configured = True
