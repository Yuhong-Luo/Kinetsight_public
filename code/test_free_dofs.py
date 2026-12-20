"""Check mobile coordinates and forces without running a DFT calculation."""
import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian
from KinetSight.optimize.gp_coordinates import free_dofs
from KinetSight.optimize.mlneb import ASECalc


class Quadratic:
    _use_grad_backend = True

    def predict(self, test_fp, **kwargs):
        return {"prediction": (test_fp**2).sum(axis=1, keepdims=True),
                "gradient": 2 * test_fp, "uncertainty_with_reg": [0.]}


def test_free_dofs():
    atoms = Atoms("H4", positions=np.arange(12).reshape(4, 3))
    np.testing.assert_array_equal(free_dofs(atoms), np.arange(12))
    atoms.set_constraint([FixAtoms(indices=[2]), FixAtoms(mask=[True, False, True, False])])
    indices = free_dofs(atoms)
    np.testing.assert_array_equal(indices, [3, 4, 5, 9, 10, 11])
    for mode in ("analytic", "finite_difference"):
        atoms.calc = ASECalc(Quadratic(), index_constraints=indices, force_mode=mode)
        expected = -2 * atoms.positions
        expected[[0, 2]] = 0
        np.testing.assert_allclose(atoms.get_forces(apply_constraint=False), expected)
    atoms.set_constraint(FixAtoms(indices=range(4)))
    assert free_dofs(atoms).size == 0
    atoms.set_constraint(FixCartesian(0, mask=(True, False, False)))
    np.testing.assert_raises(NotImplementedError, free_dofs, atoms)


if __name__ == "__main__":
    test_free_dofs()
