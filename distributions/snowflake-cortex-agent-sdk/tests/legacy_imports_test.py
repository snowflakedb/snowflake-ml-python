"""Legacy imports must use the same modules, classes, and exceptions as new imports."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile

from absl.testing import absltest, parameterized

SOURCE_ROOT = pathlib.Path(__file__).absolute().parents[1] / "src"
PACKAGE = SOURCE_ROOT / "snowflake/cortex/agents"


class LegacyImportsTest(parameterized.TestCase):
    def _make_workdir(self) -> pathlib.Path:
        workdir = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, workdir, ignore_errors=True)
        return workdir

    @parameterized.parameters(False, True)  # type: ignore[misc]
    def test_legacy_imports_preserve_identity(self, canonical_first: bool) -> None:
        workdir = self._make_workdir()
        modules = sorted(
            ".".join(path.relative_to(PACKAGE).with_suffix("").parts).removesuffix(".__init__")
            for path in PACKAGE.rglob("*.py")
            if path != PACKAGE / "__init__.py"
        )
        code = f"""
import importlib
import pickle
import sys
import warnings
from unittest.mock import patch

sys.path.insert(0, {str(SOURCE_ROOT)!r})
if {canonical_first!r}:
    import snowflake.cortex.agents.api
    import snowflake.cortex.agents.cortexcode.types
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always', DeprecationWarning)
    import cortex_agent_sdk
assert len(caught) == 1
assert caught[0].category is DeprecationWarning
assert 'snowflake.cortex.agents' in str(caught[0].message)

from snowflake.cortex import agents
assert cortex_agent_sdk is agents
assert cortex_agent_sdk.__all__ == agents.__all__
for suffix in {modules!r}:
    legacy = importlib.import_module('cortex_agent_sdk.' + suffix)
    canonical = importlib.import_module('snowflake.cortex.agents.' + suffix)
    assert legacy is canonical, suffix
    assert legacy.__spec__.name == canonical.__name__, suffix

from cortex_agent_sdk import CortexAgentClient, CortexAgentError, RequestOptions
from cortex_agent_sdk.api import CortexAgentClient as LegacyLowLevelClient
from snowflake.cortex.agents.api import CortexAgentClient as LowLevelClient
assert CortexAgentClient is agents.CortexAgentClient
assert LegacyLowLevelClient is LowLevelClient
try:
    raise CortexAgentError('test')
except agents.CortexAgentError:
    pass
assert type(pickle.loads(pickle.dumps(RequestOptions()))) is agents.RequestOptions
with patch('cortex_agent_sdk._base_client.time') as mocked:
    assert agents._base_client.time is mocked
"""
        subprocess.run([sys.executable, "-I", "-c", code], cwd=workdir, check=True)


if __name__ == "__main__":
    absltest.main()
