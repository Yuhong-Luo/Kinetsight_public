"""Template-preserving Gaussian ASE calculator.

This is intended for ML-assisted optimisation/delta workflows where an input
``.gjf`` contains Gaussian fragments, custom charge/multiplicity fields, or a
Gen/ECP section.  ASE's normal Gaussian writer cannot round-trip all of those
features, so this calculator replaces only the Cartesian coordinates.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping, Optional, Union

import numpy as np
from ase.calculators.gaussian import Gaussian

__all__ = ["GaussianTemplateCalculator"]


_COORD_RE = re.compile(
    r"^(?P<indent>\s*)(?P<atom>[A-Za-z][A-Za-z0-9]*(?:\([^)]*\))?)"
    r"(?P<x>\s+[-+0-9.eEdD]+)(?P<y>\s+[-+0-9.eEdD]+)"
    r"(?P<z>\s+[-+0-9.eEdD]+)(?P<tail>.*)$"
)


class GaussianTemplateCalculator(Gaussian):
    """Run Gaussian while retaining a user-supplied GJF template.

    Parameters
    ----------
    template:
        Original Gaussian input file.  Its coordinate block is detected from
        the first charge/multiplicity line and only its XYZ values are edited.
    command:
        Gaussian command, default ``g16``.  It is invoked as ``command < gjf
        > log`` inside ``directory``.
    directory:
        Scratch directory.  A fresh ``gaussian.gjf`` and ``gaussian.log`` are
        written for every calculator evaluation.
    force_keyword:
        Add ``force`` to the route section when the template does not already
        request forces.  Set false for templates containing ``opt``/``freq``.
    first_link_only:
        Drop all ``--Link1--`` sections.  This is normally required when an
        optimisation/frequency input is reused as a single-point force
        template for an external optimiser.
    checkpoint_file:
        Checkpoint filename used in the calculator directory.  Once it exists,
        ``guess=read`` is written automatically so consecutive force calls
        reuse the previous wavefunction.
    basis_file:
        Optional local replacement for an ``@/path/to/basis.gbs`` include.
    link0_overrides:
        Optional replacements such as ``{"nprocshared": 40, "mem": "170GB"}``.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        template: Union[str, os.PathLike],
        directory: Union[str, os.PathLike] = ".gaussian",
        command: str = "g16",
        input_name: str = "gaussian.gjf",
        output_name: str = "gaussian.log",
        timeout: Optional[float] = None,
        force_keyword: bool = True,
        first_link_only: bool = False,
        checkpoint_file: Optional[Union[str, os.PathLike]] = None,
        reuse_checkpoint: bool = True,
        basis_file: Optional[Union[str, os.PathLike]] = None,
        link0_overrides: Optional[Mapping[str, object]] = None,
        **kwargs,
    ):
        # Use ASE's Gaussian FileIOCalculator for execution and log parsing.
        # An absolute label lets ASE write/read files in ``directory`` while
        # keeping the calculator's subprocess interface unchanged.
        directory = Path(directory).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        label = str(directory / "gaussian")
        super().__init__(
            label=label,
            command=f"{command} < PREFIX.com > PREFIX.log",
            **kwargs,
        )
        self.template = Path(template).expanduser().resolve()
        # Do not assign to ``self.command`` here: ASE exposes it as a legacy
        # proxy to ``profile.command`` and that would discard the required
        # ``< PREFIX.com > PREFIX.log`` redirection.
        self.gaussian_command = command
        self.input_name = input_name  # retained for API/documentation clarity
        self.output_name = output_name
        self.timeout = timeout  # ASE's profile does not expose a timeout yet
        self.force_keyword = force_keyword
        self.first_link_only = bool(first_link_only)
        self.reuse_checkpoint = bool(reuse_checkpoint)
        self.checkpoint_file = (
            None if checkpoint_file is None else Path(checkpoint_file)
        )
        self.basis_file = (
            None if basis_file is None else Path(basis_file).expanduser().resolve()
        )
        self.link0_overrides = {
            str(key).lower().lstrip("%"): str(value)
            for key, value in (link0_overrides or {}).items()
        }
        template_text = self.template.read_text(encoding="utf-8")
        if self.first_link_only:
            template_text = re.split(
                r"(?im)^\s*--link1--\s*$", template_text, maxsplit=1
            )[0].rstrip() + "\n\n"
        self._template_text = template_text
        self._coord_lines = self._find_coordinate_lines(self._template_text)

    @staticmethod
    def _find_coordinate_lines(text: str) -> list[int]:
        lines = text.splitlines()
        charge_line = None
        for i, line in enumerate(lines):
            if re.match(r"^\s*[+-]?\d+(?:\s+[+-]?\d+)+\s*$", line):
                charge_line = i
                break
        if charge_line is None:
            raise ValueError("Gaussian template has no charge/multiplicity line")
        coords = []
        for i in range(charge_line + 1, len(lines)):
            if not lines[i].strip():
                break
            if _COORD_RE.match(lines[i]):
                coords.append(i)
        if not coords:
            raise ValueError("Gaussian template has no Cartesian coordinate block")
        return coords

    def write_input(self, atoms, properties=None, system_changes=None):
        if len(atoms) != len(self._coord_lines):
            raise ValueError(
                f"Gaussian template has {len(self._coord_lines)} atoms, "
                f"but ASE Atoms has {len(atoms)}"
            )
        # Gaussian.write_input normally regenerates the whole input.  Here we
        # only replace coordinates and let Gaussian.calculate()/read_results()
        # handle the external process and output parser.
        Path(self.label + ".com").write_text(
            self._render_input(atoms), encoding="utf-8"
        )

    def _render_input(self, atoms) -> str:
        lines = self._template_text.splitlines()
        positions = np.asarray(atoms.get_positions(), dtype=float)
        for line_no, xyz in zip(self._coord_lines, positions):
            match = _COORD_RE.match(lines[line_no])
            assert match is not None
            lines[line_no] = (
                f"{match.group('indent')}{match.group('atom')} "
                f"{xyz[0]: .8f} {xyz[1]: .8f} "
                f"{xyz[2]: .8f}{match.group('tail')}"
            )
        text = "\n".join(lines) + ("\n" if self._template_text.endswith("\n") else "")
        text = self._render_link0(text)
        if self.basis_file is not None:
            if not self.basis_file.is_file():
                raise FileNotFoundError(f"Gaussian basis file not found: {self.basis_file}")
            text, count = re.subn(
                r"(?m)^[ \t]*@\S+[ \t]*$", f"@{self.basis_file}", text, count=1
            )
            if count == 0:
                raise ValueError("Gaussian template has no @basis include to replace")
        if self.force_keyword and not re.search(r"\bforce\b", text, re.I):
            route = re.search(r"(?m)^\s*#.*$", text)
            if route:
                text = text[:route.end()] + " force" + text[route.end():]
        return text

    def _render_link0(self, text: str) -> str:
        for key, value in self.link0_overrides.items():
            pattern = rf"(?im)^\s*%{re.escape(key)}\s*=.*$"
            replacement = f"%{key}={value}"
            if re.search(pattern, text):
                text = re.sub(pattern, replacement, text, count=1)
            else:
                text = replacement + "\n" + text

        if self.checkpoint_file is None:
            return text

        checkpoint = self.checkpoint_file
        if not checkpoint.is_absolute():
            checkpoint_path = Path(self.directory) / checkpoint
            checkpoint_text = str(checkpoint)
        else:
            checkpoint_path = checkpoint
            checkpoint_text = str(checkpoint)
        chk_line = f"%chk={checkpoint_text}"
        if re.search(r"(?im)^\s*%chk\s*=.*$", text):
            text = re.sub(r"(?im)^\s*%chk\s*=.*$", chk_line, text, count=1)
        else:
            text = chk_line + "\n" + text

        if self.reuse_checkpoint and checkpoint_path.is_file():
            guess_pattern = r"(?i)\bguess\s*=\s*(?:\([^)]*\)|[^\s]+)"
            if re.search(guess_pattern, text):
                text = re.sub(guess_pattern, "guess=read", text, count=1)
            else:
                route = re.search(r"(?m)^\s*#.*$", text)
                if route:
                    text = text[:route.end()] + " guess=read" + text[route.end():]
        return text
