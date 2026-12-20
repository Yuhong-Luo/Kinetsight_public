#!/usr/bin/env python3
"""Extract local IS/TS/FS structures and assemble xyzrender panels."""

from pathlib import Path
import subprocess

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from ase.geometry import find_mic
from ase.io import read, write
from PIL import Image


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source_traj"
XYZ = ROOT / "structures_xyz"
PANELS = ROOT / "xyzrender_panels"

SYSTEMS = {
    "CH_diffusion": ("C–C coupling", [81, 82]),
    "Cu_migration": ("Cu migration", [83, 84, 85]),
    "Ni_coupling": ("NiCu CH activation", [64, 65, 66, 67, 68]),
    "RhCu-CH+CH-C2H2": ("RhCu coupling", [0, 1, 65, 66, 67]),
}
STATES = ("INI", "TS", "FIN")


def local_center(atoms, anchors):
    ref = atoms.positions[anchors[0]]
    offsets = [find_mic(atoms.positions[i] - ref, atoms.cell, atoms.pbc)[0] for i in anchors]
    return ref + np.mean(offsets, axis=0)


def prepare_local_structures():
    XYZ.mkdir(exist_ok=True)
    records = []

    for system, (title, anchors) in SYSTEMS.items():
        path = read(SOURCE / system / "ML-NEB.traj", ":")
        energies = np.array([atoms.get_potential_energy() for atoms in path])
        ts_idx = int(np.argmax(energies))
        frames = (path[0], path[ts_idx], path[-1])
        centers = [local_center(atoms, anchors) for atoms in frames]

        selected = set(anchors)
        for atoms, center in zip(frames, centers):
            metal_z = max(atom.z for atom in atoms if atom.symbol in {"Ni", "Cu", "Rh"})
            for i, atom in enumerate(atoms):
                delta = find_mic(atom.position - center, atoms.cell, atoms.pbc)[0]
                radial = np.linalg.norm(delta[:2])
                if radial <= 4.8 and (atom.symbol not in {"Ni", "Cu", "Rh"} or atom.z >= metal_z - 2.7):
                    selected.add(i)

        theta = np.deg2rad(-58)
        phi = np.deg2rad(-8)
        rz = np.array([[np.cos(phi), -np.sin(phi), 0], [np.sin(phi), np.cos(phi), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]])
        rotation = rx @ rz

        for state, atoms, center in zip(STATES, frames, centers):
            local = atoms[sorted(selected)]
            local.positions = np.array(
                [find_mic(atoms.positions[i] - center, atoms.cell, atoms.pbc)[0] for i in sorted(selected)]
            )
            local.positions = local.positions @ rotation.T
            local.set_cell(np.zeros((3, 3)))
            local.set_pbc(False)
            output = XYZ / f"{system}_{state}.xyz"
            write(output, local, format="xyz")
            records.append((system, title, state, output, ts_idx, energies[ts_idx] - energies[0]))

    return records


def render_xyz(records):
    PANELS.mkdir(exist_ok=True)
    for system, _, state, xyz, _, _ in records:
        output = PANELS / f"{system}_{state}.png"
        subprocess.run(
            [
                "python", "-m", "xyzrender.cli", str(xyz), "-o", str(output),
                "--config", "bubble", "-S", "900", "-B", "white",
                "--no-orient", "--no-ghosts", "--no-axes", "--hy",
            ],
            check=True,
        )


def assemble(records):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(4, 3, figsize=(7.2, 8.3), constrained_layout=True)
    by_system = {system: (title, ts_idx, barrier) for system, title, _, _, ts_idx, barrier in records}

    for row, system in enumerate(SYSTEMS):
        title, ts_idx, barrier = by_system[system]
        for col, state in enumerate(STATES):
            ax = axes[row, col]
            image = Image.open(PANELS / f"{system}_{state}.png").convert("RGB")
            ax.imshow(image)
            ax.set_axis_off()
            ax.set_title(state, fontsize=9, pad=1)
        axes[row, 0].text(
            -0.04, 0.5, title, transform=axes[row, 0].transAxes,
            rotation=90, rotation_mode="anchor", va="center", ha="right", fontsize=9, fontweight="bold",
        )
        axes[row, 1].text(
            0.5, -0.02, f"TS image {ts_idx};  ΔE‡ = {barrier:.2f} eV",
            transform=axes[row, 1].transAxes, va="top", ha="center", fontsize=7,
        )

    stem = ROOT / "kinetsight_111_ini_ts_fin_local"
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    for system, (title, _) in SYSTEMS.items():
        _, ts_idx, barrier = by_system[system]
        strip, strip_axes = plt.subplots(1, 3, figsize=(7.2, 2.05), constrained_layout=True)
        for ax, state in zip(strip_axes, STATES):
            image = Image.open(PANELS / f"{system}_{state}.png").convert("RGB")
            ax.imshow(image)
            ax.set_axis_off()
            ax.set_title(state, fontsize=9, pad=1)
        strip.suptitle(f"{title}   |   TS image {ts_idx};  ΔE‡ = {barrier:.2f} eV", fontsize=9)
        strip_stem = ROOT / f"{system}_ini_ts_fin_local"
        strip.savefig(strip_stem.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
        strip.savefig(strip_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        strip.savefig(strip_stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
        plt.close(strip)


if __name__ == "__main__":
    structures = prepare_local_structures()
    # Use the archived xyzrender panels.
    assemble(structures)
