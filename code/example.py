"""Read the deposited bands and test the production acquisition rule without DFT."""
from pathlib import Path
import csv
import numpy as np
from ase.io import read
from KinetSight.optimize.acquisitions import uncertainty_then_ucb

root = Path(__file__).resolve().parents[1] / "data/ts_search"
with (root/"Table_S3.csv").open() as f:
    table = list(csv.reader(f))[1:]
assert len(table) == 4
print("Reaction   CI-NEB   ML-NEB    uniform  EW10   (eV)")
for case, *values in table:
    barriers = []
    for method in ("direct", "MLNEB", "uniform", "EW10"):
        name = "final_band.traj" if method == "direct" else "ML-NEB.traj"
        band = read(root / case / method / name, ":")
        assert len(band) == 9
        energy = [a.get_potential_energy() for a in band]
        barriers.append(max(energy) - energy[0])
    np.testing.assert_allclose(barriers, [float(v.split()[0]) for v in values[:4]], atol=0.000051)
    print(case.ljust(9), *(f"{x:8.4f}" for x in barriers))

# Two illustrative candidates. The rule switches from uncertainty to UCB.
e = np.array([0.1, 0.6])
assert uncertainty_then_ucb(e, np.array([0.1, 0.02]), 0.05) == 0
assert uncertainty_then_ucb(e, np.array([0.04, 0.02]), 0.05) == 1
print("Table S3 and acquisition checks passed.")
