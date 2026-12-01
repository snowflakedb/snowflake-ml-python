#!/usr/bin/env python3
"""Build and verify the exact wheel and source-distribution contents."""

from __future__ import annotations

import subprocess
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
PUBLIC_METADATA_FILES = {".gitignore", "LICENSE", "README.md", "pyproject.toml"}
FORBIDDEN_PUBLIC_TEXT = ("./docs/", "internal_docs/", "internal-only")


def source_package_files() -> set[str]:
    result = subprocess.run(
        [
            "git",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "src/snowflake/cortex/agents",
            "src/cortex_agent_sdk",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        path
        for path in result.stdout.splitlines()
        if (ROOT / path).is_file() and (Path(path).suffix in {".py", ".pyi"} or Path(path).name == "py.typed")
    }


def require_one(pattern: str) -> Path:
    matches = sorted(DIST.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"expected one {pattern} in {DIST}, found {len(matches)}")
    return matches[0]


def assert_exact(label: str, actual: set[str], expected: set[str]) -> None:
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise RuntimeError(f"{label} contents are not clean:\n" f"missing: {missing}\n" f"unexpected: {unexpected}")


def assert_public_text(label: str, text: str) -> None:
    found = [marker for marker in FORBIDDEN_PUBLIC_TEXT if marker.lower() in text.lower()]
    if found:
        raise RuntimeError(f"{label} contains internal documentation markers: {found}")


def verify_sdist(path: Path, package_files: set[str]) -> int:
    with tarfile.open(path, "r:gz") as archive:
        file_members = [member for member in archive.getmembers() if member.isfile()]
        roots = {member.name.split("/", 1)[0] for member in file_members}
        if len(roots) != 1:
            raise RuntimeError(f"sdist must contain one root directory, found {sorted(roots)}")
        root = roots.pop()
        actual = {member.name.removeprefix(f"{root}/") for member in file_members}
        expected = package_files | PUBLIC_METADATA_FILES | {"PKG-INFO"}
        assert_exact("sdist", actual, expected)
        readme = archive.extractfile(f"{root}/README.md")
        if readme is None:
            raise RuntimeError("sdist README.md is missing")
        assert_public_text("sdist README.md", readme.read().decode())
    return len(file_members)


def verify_wheel(path: Path, package_files: set[str]) -> int:
    with zipfile.ZipFile(path) as archive:
        actual = {name for name in archive.namelist() if not name.endswith("/")}
        metadata_files = [name for name in actual if name.endswith(".dist-info/METADATA")]
        if len(metadata_files) != 1:
            raise RuntimeError(f"wheel must contain one METADATA file, found {metadata_files}")
        dist_info = metadata_files[0].removesuffix("/METADATA")
        expected = {path.removeprefix("src/") for path in package_files} | {
            f"{dist_info}/METADATA",
            f"{dist_info}/WHEEL",
            f"{dist_info}/RECORD",
            f"{dist_info}/licenses/LICENSE",
        }
        assert_exact("wheel", actual, expected)
        assert_public_text("wheel METADATA", archive.read(metadata_files[0]).decode())
    return len(actual)


def main() -> None:
    subprocess.run(["uv", "build", "--clear"], cwd=ROOT, check=True)
    package_files = source_package_files()
    sdist = require_one("*.tar.gz")
    wheel = require_one("*.whl")
    sdist_count = verify_sdist(sdist, package_files)
    wheel_count = verify_wheel(wheel, package_files)
    print(
        "package contents ok "
        f"(sdist: {sdist_count} files, {sdist.stat().st_size} bytes; "
        f"wheel: {wheel_count} files, {wheel.stat().st_size} bytes)"
    )


if __name__ == "__main__":
    main()
