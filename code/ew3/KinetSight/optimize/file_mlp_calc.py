"""
File-based MLP calculator — ASE FileIOCalculator-style interface.

The user provides a shell command that:
  1. Reads the current structure from  <directory>/mlp_input.traj
  2. Runs the MLP (MACE, CHGNet, SevenNet, …)
  3. Writes results to                <directory>/mlp_output.json

Format of mlp_output.json
--------------------------
{
  "energy": <float, eV>,
  "forces": [[fx, fy, fz], ...]   # one row per atom, eV/Å
}

Typical runner script (e.g. run_mace.py / run_mace.sh):
  #!/usr/bin/env python
  from ase.io import read, write
  from mace.calculators import MACECalculator
  import json, sys

  atoms = read("mlp_input.traj")
  calc  = MACECalculator(model_paths="mace.model", device="cpu")
  atoms.calc = calc
  energy = atoms.get_potential_energy()
  forces = atoms.get_forces().tolist()
  with open("mlp_output.json", "w") as f:
      json.dump({"energy": energy, "forces": forces}, f)

Usage
-----
from optimize.file_mlp_calc import FileMLPCalculator
mlp = FileMLPCalculator(command="python run_mace.py", directory="./mlp_workdir")

mlp.calculate(atoms)        # writes input, runs command, reads output
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Optional, Union

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

__all__ = ["FileMLPCalculator"]


class FileMLPCalculator(Calculator):
    """ASE Calculator that delegates single-point calls to a shell command.

    Parameters
    ----------
    command:
        Shell command executed inside *directory*.  The process must read
        ``mlp_input.traj`` and write ``mlp_output.json`` (see module docstring).
    directory:
        Working directory for the runner.  Created automatically if absent.
    input_file:
        Name of the ASE-readable input file written before the command runs.
        Default: ``"mlp_input.traj"``.
    output_file:
        Name of the JSON file the runner writes.
        Default: ``"mlp_output.json"``.
    timeout:
        Seconds to wait for the subprocess before raising ``TimeoutError``.
        ``None`` means wait forever.
    env:
        Extra environment variables forwarded to the subprocess (merged with the
        current process environment).
    """

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        command: str,
        directory: Union[str, os.PathLike] = ".",
        input_file: str = "mlp_input.traj",
        output_file: str = "mlp_output.json",
        timeout: Optional[float] = None,
        env: Optional[dict] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.command = command
        self.workdir = Path(directory)
        self.input_file = input_file
        self.output_file = output_file
        self.timeout = timeout
        self._env = env

    # ------------------------------------------------------------------ #
    # ASE Calculator interface                                             #
    # ------------------------------------------------------------------ #

    def calculate(
        self,
        atoms: Optional[Atoms] = None,
        properties=None,
        system_changes=all_changes,
    ):
        if properties is None:
            properties = self.implemented_properties

        super().calculate(atoms, properties, system_changes)

        self.workdir.mkdir(parents=True, exist_ok=True)
        self._write_input(atoms)
        self._run_command()
        self._read_output(atoms)

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _write_input(self, atoms: Atoms) -> None:
        from ase.io import write as ase_write

        input_path = self.workdir / self.input_file
        # Remove stale output so we can detect a missing write later.
        output_path = self.workdir / self.output_file
        if output_path.exists():
            output_path.unlink()

        ase_write(str(input_path), atoms)

    def _run_command(self) -> None:
        env = dict(os.environ)
        if self._env:
            env.update(self._env)

        try:
            result = subprocess.run(
                self.command,
                shell=True,
                cwd=str(self.workdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"FileMLPCalculator: command timed out after {self.timeout}s.\n"
                f"  command : {self.command}\n"
                f"  cwd     : {self.workdir}"
            ) from exc

        if result.returncode != 0:
            raise RuntimeError(
                f"FileMLPCalculator: command exited with code {result.returncode}.\n"
                f"  command : {self.command}\n"
                f"  cwd     : {self.workdir}\n"
                f"--- stdout ---\n{result.stdout}\n"
                f"--- stderr ---\n{result.stderr}"
            )

    def _read_output(self, atoms: Atoms) -> None:
        output_path = self.workdir / self.output_file
        if not output_path.exists():
            raise FileNotFoundError(
                f"FileMLPCalculator: output file not found after command finished.\n"
                f"  expected: {output_path}\n"
                f"  command : {self.command}"
            )

        with open(output_path) as fh:
            data = json.load(fh)

        try:
            energy = float(data["energy"])
            forces = np.array(data["forces"], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"FileMLPCalculator: malformed output file {output_path}.\n"
                f"  Expected keys 'energy' (float) and 'forces' (N×3 list).\n"
                f"  Got: {data}"
            ) from exc

        if forces.shape != (len(atoms), 3):
            raise ValueError(
                f"FileMLPCalculator: forces shape {forces.shape} != "
                f"({len(atoms)}, 3) for {len(atoms)}-atom structure."
            )

        self.results = {"energy": energy, "forces": forces}
