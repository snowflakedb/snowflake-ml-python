"""Only the metadata manager may name the Feature Store metadata table or reach for its path.

Every read and write of the metadata table goes through ``FeatureStoreMetadataManager``, so the manager is
the one place to change when the metadata moves to another backend. This test scans the feature store
sources, comments and docstrings included, and fails on any line outside ``metadata_manager.py`` and tests
that:

- names the table in any letter case, because unquoted SQL identifiers are case-insensitive;
- uses the constant that holds the table name;
- reads the manager's table path attribute, which lets SQL reach the table without naming it;
- uses a private member through a name ending in ``metadata_manager``, as the package names the
  manager, since its private methods build SQL against the table.

Under Bazel the scan covers the shipped Python files provided by ``fs_pkg``. Run from a source
checkout, it also covers Python files in the package that do not ship.
"""

from __future__ import annotations

import pathlib
import re
import tempfile
from collections.abc import Mapping

from absl.testing import absltest, parameterized

# Not resolved: under Bazel, resolving follows the runfiles symlink into the source tree, where the scan
# would also see files this target doesn't depend on.
_PACKAGE_DIR = pathlib.Path(__file__).parent
_MANAGER_FILE = "metadata_manager.py"
_FORBIDDEN_PATTERNS = (
    re.compile("_FEATURE_STORE_METADATA", re.IGNORECASE),
    re.compile(r"\b_METADATA_TABLE_NAME\b"),
    re.compile(r"\._?table_path\b"),
    re.compile(r"metadata_manager\._[A-Za-z]"),
)
# Files spread across the shipped libraries, including a sub-package and a file two folders deep. If one
# is missing, the scan never saw that part of the package, and a clean result would prove nothing about it.
_SENTINEL_FILES = (
    "feature_store.py",
    "streaming_registration.py",
    "spec/enums.py",
    "decl/imperative_executor.py",
    "examples/example_helper.py",
    "examples/airline_features/entities.py",
)


def _is_test_file(relative_path: pathlib.PurePath) -> bool:
    """Whether a file is a test: named ``*_test.py`` or ``test_*.py``, or under a ``tests/`` folder."""
    return (
        relative_path.name.endswith("_test.py")
        or relative_path.name.startswith("test_")
        or "tests" in relative_path.parts
    )


def _scanned_files(package_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    """Source files the lint applies to under ``package_dir``, keyed by their path relative to it."""
    files: dict[str, pathlib.Path] = {}
    for path in package_dir.rglob("*.py"):
        relative_path = path.relative_to(package_dir)
        if relative_path.as_posix() == _MANAGER_FILE or _is_test_file(relative_path):
            continue
        files[relative_path.as_posix()] = path
    return dict(sorted(files.items()))


def _find_references(text: str) -> list[tuple[int, str]]:
    """``(line number, stripped line)`` for every line of ``text`` that matches a forbidden pattern."""
    return [
        (line_number, line.strip())
        for line_number, line in enumerate(text.splitlines(), start=1)
        if any(pattern.search(line) for pattern in _FORBIDDEN_PATTERNS)
    ]


def _offenders(files: Mapping[str, pathlib.Path]) -> list[str]:
    """``name:line number: stripped line`` for every forbidden reference in ``files``."""
    return [
        f"{name}:{line_number}: {line}"
        for name, path in files.items()
        for line_number, line in _find_references(path.read_text(encoding="utf-8"))
    ]


class MetadataAccessLintTest(parameterized.TestCase):
    """No source file outside the manager reads or writes the metadata table directly."""

    def test_scan_sees_every_shipped_library(self) -> None:
        scanned = _scanned_files(_PACKAGE_DIR)
        missing = [name for name in _SENTINEL_FILES if name not in scanned]
        self.assertEqual(
            missing,
            [],
            f"Scanned {len(scanned)} files under {_PACKAGE_DIR} but not these. If one was moved or renamed, "
            "update _SENTINEL_FILES; otherwise this target no longer depends on that part of the package.",
        )

    def test_no_references_outside_manager(self) -> None:
        self.assertEqual(
            _offenders(_scanned_files(_PACKAGE_DIR)),
            [],
            "Only metadata_manager.py may name the Feature Store metadata table, use its table path or use "
            "the manager's private members. Add or call a public FeatureStoreMetadataManager method instead.",
        )

    def test_scan_reports_planted_references(self) -> None:
        # Indented and on line 100, at the top level and in each sub-package: a scan that skips any of them,
        # stops reading early or reads file names instead of contents misses one.
        planted_line = "        rows = session.sql(f'SELECT * FROM {mgr.table_path}')\n"
        names = ["planted.py", "_private.py", "spec/planted.py", "decl/nested/__init__.py", "examples/planted.py"]
        with tempfile.TemporaryDirectory() as temp_name:
            for name in names:
                path = pathlib.Path(temp_name, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("x = 1\n" * 99 + planted_line, encoding="utf-8")

            self.assertEqual(
                _offenders(_scanned_files(pathlib.Path(temp_name))),
                [f"{name}:100: {planted_line.strip()}" for name in sorted(names)],
            )

    def test_only_the_manager_and_tests_are_exempt(self) -> None:
        scanned = ["__init__.py", "_private.py", "access_manager.py", "decl/metadata_manager.py", "latest.py"]
        exempt = ["metadata_manager.py", "x_test.py", "test_x.py", "decl/tests/x.py"]
        with tempfile.TemporaryDirectory() as temp_name:
            for name in scanned + exempt:
                path = pathlib.Path(temp_name, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("x = 1\n", encoding="utf-8")

            self.assertEqual(list(_scanned_files(pathlib.Path(temp_name))), sorted(scanned))

    def test_scan_reports_references_in_strings_and_docstrings(self) -> None:
        # Read from a file through the scan, so a scan that drops comments or docstrings, or stops at a
        # blank line, misses one.
        text = (
            '"""Stream source helpers."""\n'
            "\n"
            "def list_sources(self):\n"
            '    """Lists rows of _FEATURE_STORE_METADATA."""\n'
            "    # _FEATURE_STORE_METADATA holds one row per source.\n"
            "    return self._session.sql(\n"
            '        f"""\n'
            "            FROM {self._metadata_manager.table_path}\n"
            '            """\n'
            "    )\n"
        )
        with tempfile.TemporaryDirectory() as temp_name:
            pathlib.Path(temp_name, "sources.py").write_text(text, encoding="utf-8")
            offenders = _offenders(_scanned_files(pathlib.Path(temp_name)))

        self.assertEqual([int(offender.split(":")[1]) for offender in offenders], [4, 5, 8])

    def test_patterns_find_the_manager_references(self) -> None:
        # The manager names the table and builds its path, so a scan of it that finds nothing means the
        # patterns are broken, not that the package is clean.
        self.assertNotEmpty(_find_references((_PACKAGE_DIR / _MANAGER_FILE).read_text(encoding="utf-8")))

    @parameterized.parameters(  # type: ignore[misc]
        "FROM {self._metadata_manager.table_path}",
        "metadata_table_path=metadata_manager.table_path,",
        "path = manager._table_path",
        "UPDATE DB.SCH._FEATURE_STORE_METADATA SET METADATA = PARSE_JSON($$...$$)",
        "SELECT METADATA FROM _feature_store_metadata",
        "from snowflake.ml.feature_store.metadata_manager import _METADATA_TABLE_NAME",
        'table = f"{schema}.{metadata_manager._METADATA_TABLE_NAME}"',
        'table = f"{schema}.{mm._METADATA_TABLE_NAME}"',
        "# Rows in _FEATURE_STORE_METADATA are keyed by object type and name.",
        "refs = self._metadata_manager._stream_source_refs_sql(name)",
        "refs = metadata_manager._stream_source_refs_sql(name)",
        "if not self._metadata_manager._table_exists:",
        # Indented as in real code, so a pattern anchored at the start of a line fails here.
        "            FROM {self._metadata_manager.table_path}",
        "        metadata_table_path=metadata_manager.table_path,",
    )
    def test_patterns_catch(self, line: str) -> None:
        self.assertNotEmpty(_find_references(line))

    @parameterized.parameters(  # type: ignore[misc]
        "table_path = self._create_large_table(name)",
        "spine_table_path = f'{schema_path}.{spine_table_name}'",
        "self.table_paths = []",
        "sql = metadata_manager.render_backfill_state_update_sql(fv_name=name, version=version, new_state_sql_expr=e)",
        "_FEATURE_STORE_OBJECT_TAG = 'SNOWML_FEATURE_STORE_OBJECT'",
        "self._metadata_manager.save_streaming_metadata(name, version, meta)",
    )
    def test_patterns_ignore(self, line: str) -> None:
        self.assertEmpty(_find_references(line))


if __name__ == "__main__":
    absltest.main()
