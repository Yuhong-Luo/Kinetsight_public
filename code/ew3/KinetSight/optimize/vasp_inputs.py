"""Small helpers for editing VASP input text."""

from __future__ import annotations

import re


def update_incar_tag_text(text: str, tag: str, value: str) -> str:
    """Replace or append one scalar INCAR tag while preserving line comments."""

    rendered_tag = str(tag).strip()
    if not rendered_tag:
        raise ValueError("tag must be non-empty")
    rendered = str(value)
    lines = str(text).splitlines()
    replaced = False
    tag_re = re.compile(
        rf"^(?P<indent>\s*)(?P<tag>{re.escape(rendered_tag)})\s*=",
        re.IGNORECASE,
    )
    for index, line in enumerate(lines):
        match = tag_re.match(line)
        if not match:
            continue
        comment = ""
        comment_positions = [
            pos for marker in ("!", "#") if (pos := line.find(marker)) >= 0
        ]
        if comment_positions:
            comment = " " + line[min(comment_positions):].strip()
        lines[index] = f"{match.group('indent')}{rendered_tag} = {rendered}{comment}"
        replaced = True
        break
    if not replaced:
        lines.append(f"{rendered_tag} = {rendered}")
    result = "\n".join(lines)
    if str(text).endswith(("\n", "\r")):
        result += "\n"
    return result


__all__ = ["update_incar_tag_text"]

