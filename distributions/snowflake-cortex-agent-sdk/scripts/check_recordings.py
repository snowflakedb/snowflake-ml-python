#!/usr/bin/env python3
"""Staleness check for ``examples_output/*.txt``.

The recordings are captured stdout from running ``examples/*.py`` against a live
account. They drift silently: rename a method or reword a ``print`` and the
recording still shows the old text, so the checked-in "sample output" stops
matching the code that supposedly produced it.

This compares the static ``=== ... ===`` section banners each example prints
against what the recording contains, and rejects known-bad tokens. It
deliberately does not try to match every printed label: most are emitted from
event handlers that only fire for certain event types, so absence is normal and
checking them produces more false alarms than findings.

What it therefore will NOT catch: drift in a mid-line label, and any change in
model-generated prose (which differs run to run by design). The backstop for
those is re-running ``scripts/record_examples.sh``, which fails loudly if an
example errors.

Usage:  python scripts/check_recordings.py
Exit 0 = in sync, 1 = stale (regenerate with scripts/record_examples.sh).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
RECORDINGS = ROOT / "examples_output"

_BANNER = re.compile(r"===[^\n\"']*===")
_PRINTS = re.compile(r"\bprint\s*\(")

#: Tokens that must never appear in a recording (old API names, internal names).
FORBIDDEN: list[tuple[str, str]] = [
    ("coco.run", "old API name (renamed to coding_agent.run)"),
    ("coco.stream", "old API name (renamed to coding_agent.stream)"),
    ("coco:", "old error-message prefix (renamed to coding_agent:)"),
    ("expand_coco_request", "old API name"),
    ("codingAgent", "camelCase API name from the TypeScript SDK"),
    ("permissionPolicy", "camelCase field name from the TypeScript SDK"),
    ("workspaceMounts", "camelCase field name from the TypeScript SDK"),
    ("additional_tools", "old field name (renamed to tools)"),
    ("additional_tool_resources", "old field name (renamed to tool_resources)"),
    ("CNG hostagent", "internal component name; leaks in a public recording"),
    ("/snowflake/stages", "internal sandbox path"),
    (" 9p ", "internal mount type"),
    ("Traceback (most recent call last)", "the example crashed while recording"),
]


def printed_banners(source: str) -> list[str]:
    """Banners the example actually *prints*.

    Only looks inside ``print(...)`` calls, and skips comment lines: several
    examples label a section with a comment whose wording differs from the
    adjacent ``print``. Banners containing an f-string placeholder are skipped
    rather than compared, since the rendered value varies per run.

    Args:
        source: Python source text of an example.

    Returns:
        The banner strings printed by the example, with newline escapes removed and whitespace stripped.
    """
    found: list[str] = []
    for raw in source.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            continue
        if not _PRINTS.search(line):
            continue
        for match in _BANNER.finditer(line):
            banner = match.group(0).replace("\\n", "").strip()
            if "{" in banner:
                continue
            found.append(banner)
    return found


def main() -> int:
    stale = 0
    checked = 0
    for path in sorted(EXAMPLES.rglob("*.py")):
        if path.name.startswith("_"):
            continue
        relative = path.relative_to(EXAMPLES)
        name = str(relative.with_suffix(""))
        recording = RECORDINGS / relative.with_suffix(".txt")
        if not recording.exists():
            print(f"STALE  {name}: no recording at examples_output/{relative.with_suffix('.txt')}")
            stale += 1
            continue
        checked += 1
        source = path.read_text(encoding="utf-8")
        output = recording.read_text(encoding="utf-8")
        problems: list[str] = []

        for banner in printed_banners(source):
            if banner not in output:
                problems.append(f"recording is missing printed banner: {banner}")
        for token, why in FORBIDDEN:
            if token in output:
                problems.append(f"forbidden {token!r} — {why}")

        if problems:
            stale += 1
            print(f"STALE  {name}")
            for problem in problems:
                print(f"         {problem}")
        else:
            print(f"ok     {name}")

    print(f"\n{checked} recordings checked, {stale} stale")
    if stale:
        print("Regenerate with: bash scripts/record_examples.sh")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
