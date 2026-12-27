#!/usr/bin/env python3
"""Resample the converged 15-image band to 7 equal arc-length images."""

import numpy as np
from ase.geometry import find_mic
from ase.io import read, write


images = read("source_n15_final_band.traj", ":")
segments = []
lengths = [0.0]
for left, right in zip(images, images[1:]):
    delta, _ = find_mic(right.positions - left.positions, left.cell, left.pbc)
    segments.append(delta)
    lengths.append(lengths[-1] + np.linalg.norm(delta))

seed = []
for target in np.linspace(0.0, lengths[-1], 7):
    index = min(np.searchsorted(lengths, target, side="right") - 1, len(segments) - 1)
    fraction = (target - lengths[index]) / (lengths[index + 1] - lengths[index])
    atoms = images[index].copy()
    atoms.positions += fraction * segments[index]
    seed.append(atoms)

seed[0] = images[0].copy()
seed[-1] = images[-1].copy()
write("seed_n7.traj", seed)
print("source coordinates:", np.round(np.array(lengths) / lengths[-1], 6).tolist())
print("target coordinates:", np.round(np.linspace(0.0, 1.0, 7), 6).tolist())
