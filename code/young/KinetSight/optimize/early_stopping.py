"""
@Date    : 2026-05-03
@Version : 0.4

"""
from __future__ import annotations

from typing import Tuple


class EarlyStopper:
    #: A short human-readable name. Override in subclasses.
    name: str = "base"

    #: If True, MLNEB rolls back the latest MDMin step's positions when this
    #: stopper triggers in :meth:`check_step`.
    rollback_on_step: bool = True

    def check_initial(self, state: dict) -> Tuple[bool, str]:
        """Check before any MDMin step. Default: never stop."""
        return False, ""

    def check_step(self, state: dict) -> Tuple[bool, str]:
        """Check after one MDMin step. Default: never stop."""
        return False, ""


class MaxUncertaintyStopper(EarlyStopper):
    """Stop when the predicted-path uncertainty exceeds ``max_step``.

    Parameters
    ----------
    max_step : float
        Maximum allowed GP uncertainty (eV) before the inner ML
        optimisation is aborted.
    """

    name = "max_uncertainty"
    rollback_on_step = True

    def __init__(self, max_step: float):
        self.max_step = float(max_step)

    def check_initial(self, state: dict) -> Tuple[bool, str]:
        if state["unc_path_max"] >= self.max_step:
            return True, "Maximum uncertainty reach in initial path. Early stop."
        return False, ""

    def check_step(self, state: dict) -> Tuple[bool, str]:
        if state["unc_path_max"] >= self.max_step:
            return True, "Maximum uncertainty reach. Early stop."
        return False, ""


class EnergyAboveMaxStopper(EarlyStopper):
    """Stop when predicted max energy exceeds ``max_target + margin``.

    Parameters
    ----------
    margin : float
        Energy margin (eV) above the highest training-set energy before
        the inner ML optimisation is aborted.
    """

    name = "energy_above_max"
    rollback_on_step = True

    def __init__(self, margin: float = 0.2):
        self.margin = float(margin)

    def check_step(self, state: dict) -> Tuple[bool, str]:
        if state["e_path_max"] >= state["max_target"] + self.margin:
            return True, "Pred. energy above max. energy. Early stop."
        return False, ""


__all__ = [
    "EarlyStopper",
    "MaxUncertaintyStopper",
    "EnergyAboveMaxStopper",
]
