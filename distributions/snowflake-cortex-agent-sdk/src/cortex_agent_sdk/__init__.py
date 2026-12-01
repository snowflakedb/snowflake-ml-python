"""Deprecated import alias for :mod:`snowflake.cortex.agents`."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import warnings
from types import ModuleType

from snowflake.cortex import agents as _agents

warnings.warn(
    "cortex_agent_sdk is deprecated; import from snowflake.cortex.agents instead.",
    DeprecationWarning,
    stacklevel=2,
)


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, canonical_name: str) -> None:
        self.canonical_name = canonical_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> None:
        return None

    def exec_module(self, module: ModuleType) -> None:
        # Replace the temporary module so canonical metadata and class identities are preserved.
        sys.modules[module.__name__] = importlib.import_module(self.canonical_name)


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        prefix = "cortex_agent_sdk."
        if not fullname.startswith(prefix):
            return None
        canonical_name = "snowflake.cortex.agents." + fullname.removeprefix(prefix)
        canonical_spec = importlib.util.find_spec(canonical_name)
        if canonical_spec is None:
            return None
        return importlib.util.spec_from_loader(
            fullname,
            _AliasLoader(canonical_name),
            is_package=canonical_spec.submodule_search_locations is not None,
        )


sys.meta_path.insert(0, _AliasFinder())
sys.modules[__name__] = _agents
