"""v6 repair trial: coherent periodic coordinates and accurate GP inference."""
import os
import gpytorch
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.geometry import find_mic
from ase.io import read

import run_gp_delta_relax_vasp_inputs as runner


def align(atoms, reference):
    result = atoms.copy()
    delta, _ = find_mic(atoms.positions - reference.positions, reference.cell, reference.pbc)
    result.set_positions(reference.positions + delta, apply_constraint=False)
    return result


class AlignedGP(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, gp, reference):
        super().__init__()
        self.gp = gp
        self.reference = reference

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        query = align(self.atoms, self.reference)
        query.calc = self.gp
        query.get_potential_energy()
        query.get_forces()
        self.results = dict(self.gp.results)


def main():
    reference = read("POSCAR")
    shifted = reference.copy()
    for axis in range(3):
        if reference.pbc[axis]:
            shifted.positions[::2] += reference.cell[axis]
    assert np.allclose(align(shifted, reference).positions, reference.positions, atol=1e-8)
    print("Periodic-frame invariance check passed", flush=True)
    original_residuals = runner.residual_images
    original_delta = runner._DeltaASECalc

    def residuals(images, baseline):
        aligned = []
        for image in original_residuals(images, baseline):
            a = align(image, reference)
            a.calc = SinglePointCalculator(
                a, energy=image.get_potential_energy(),
                forces=image.get_forces(apply_constraint=False),
            )
            aligned.append(a)
        return aligned

    runner.residual_images = residuals
    runner._DeltaASECalc = lambda gp, mlp: original_delta(AlignedGP(gp, reference), mlp)
    dense_limit = int(os.environ.get("GP_MAX_CHOLESKY_SIZE", "4096"))
    print(f"EXPERIMENT: periodic GP frame + dense solves up to {dense_limit} outputs + exact variance", flush=True)
    with gpytorch.settings.max_cholesky_size(dense_limit):
        runner.main()


if __name__ == "__main__":
    main()
