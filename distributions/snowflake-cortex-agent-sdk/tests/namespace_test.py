"""The SDK shares its namespace with separately installed Snowflake packages."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile

from absl.testing import absltest, parameterized

DISTRIBUTION_ROOT = pathlib.Path(__file__).absolute().parents[1]
SOURCE_ROOT = DISTRIBUTION_ROOT / "src"
# The snowflake-ml-python source tree, which owns snowflake/cortex/__init__.py.
REPOSITORY_ROOT = DISTRIBUTION_ROOT.parents[1]


class NamespaceTest(parameterized.TestCase):
    def _make_workdir(self) -> pathlib.Path:
        workdir = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, workdir, ignore_errors=True)
        return workdir

    @parameterized.parameters("standalone", "ml-first", "sdk-first")  # type: ignore[misc]
    def test_import_with_shared_cortex_namespace(self, layout: str) -> None:
        workdir = self._make_workdir()
        sibling = workdir / "ml" / "snowflake" / "cortex"
        sibling.mkdir(parents=True)
        sibling.joinpath("__init__.py").write_text(
            "from pkgutil import extend_path\n"
            "__path__ = extend_path(__path__, __name__)\n"
            "def complete():\n"
            "    return 'ml'\n"
        )
        paths = [str(SOURCE_ROOT)]
        if layout == "ml-first":
            paths.insert(0, str(sibling.parents[1]))
        elif layout == "sdk-first":
            paths.append(str(sibling.parents[1]))
        code = f"""
import sys
sys.path[:0] = {paths!r}
from snowflake.cortex.agents import CortexAgentClient, AsyncCortexAgentClient
from snowflake.cortex.agents.api import CortexAgentClient as LowLevelClient
from snowflake.cortex.agents.cortexcode import CortexCodeAgentOptions
import snowflake.cortex
assert CortexAgentClient.__module__.startswith('snowflake.cortex.agents.')
assert AsyncCortexAgentClient is not None
assert LowLevelClient is not None
assert CortexCodeAgentOptions is not None
if {layout!r} == 'standalone':
    assert snowflake.cortex.__file__ is None
else:
    assert snowflake.cortex.complete() == 'ml'
assert not any(name == 'pandas' or name.startswith('snowflake.ml')
               or name.startswith('snowflake.snowpark') for name in sys.modules)
"""
        subprocess.run([sys.executable, "-I", "-c", code], cwd=workdir, check=True)

    @parameterized.parameters("ml-first", "sdk-first", "shared-site")  # type: ignore[misc]
    def test_import_with_snowml_initializer(self, layout: str) -> None:
        workdir = self._make_workdir()
        initializer = REPOSITORY_ROOT / "snowflake" / "cortex" / "__init__.py"
        sibling = workdir / "ml" / "snowflake" / "cortex"
        sibling.mkdir(parents=True)
        shutil.copyfile(initializer, sibling / "__init__.py")
        paths = [str(SOURCE_ROOT), str(sibling.parents[1])]
        if layout == "ml-first":
            paths.reverse()
        elif layout == "shared-site":
            shutil.copytree(SOURCE_ROOT / "snowflake" / "cortex" / "agents", sibling / "agents")
            paths = [str(sibling.parents[1])]
        code = f"""
import sys
sys.path[:0] = {paths!r}
from snowflake.cortex.agents import CortexAgentClient
import snowflake.cortex
assert CortexAgentClient.__module__.startswith('snowflake.cortex.agents.')
assert snowflake.cortex.__file__ == {str(sibling / "__init__.py")!r}
assert 'complete' in dir(snowflake.cortex)
assert not any(name == 'pandas' or name.startswith('snowflake.ml')
               or name.startswith('snowflake.snowpark') for name in sys.modules)
"""
        subprocess.run([sys.executable, "-I", "-c", code], cwd=workdir, check=True)


if __name__ == "__main__":
    absltest.main()
