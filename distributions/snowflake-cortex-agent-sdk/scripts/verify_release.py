"""Verify SDK manifest versions, optionally checking the published PyPI version."""

from __future__ import annotations

import argparse
import ast
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_version(expected: str) -> None:
    from snowflake.cortex.agents import __version__

    for line in (ROOT / "pyproject.toml").read_text().splitlines():
        if line.startswith("version = "):
            manifest_version = ast.literal_eval(line.partition("=")[2].strip())
            break
    else:
        raise ValueError("Package manifest is missing a version")
    if manifest_version != expected or __version__ != expected:
        raise ValueError(f"Expected {expected}, found manifest={manifest_version}, SDK={__version__}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--published", action="store_true")
    args = parser.parse_args()
    verify_version(args.version)
    if args.published:
        url = f"https://pypi.org/pypi/snowflake-cortex-agent-sdk/{args.version}/json"
        with urllib.request.urlopen(url, timeout=30) as response:
            metadata = json.load(response)
        if metadata["info"]["version"] != args.version:
            raise ValueError("Published PyPI version differs from the requested version")


if __name__ == "__main__":
    main()
