"""Release helpers validate versions and dispatch docs without uploading packages."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from types import ModuleType
from unittest import mock

from absl.testing import absltest, parameterized

DISTRIBUTION_ROOT = pathlib.Path(__file__).absolute().parents[1]


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, DISTRIBUTION_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReleaseScriptsTest(parameterized.TestCase):
    def test_release_verifier_rejects_a_mismatched_version(self) -> None:
        module = load_script("verify_release")
        with self.assertRaisesRegex(ValueError, "Expected"):
            module.verify_version("999.0.0")

    def test_docs_dispatch_uses_exact_source_and_version(self) -> None:
        module = load_script("dispatch_docs")
        revision = "a" * 40
        response = mock.MagicMock()
        response.__enter__.return_value.status = 204
        with (
            mock.patch.dict("os.environ", {"GITHUB_TOKEN": "test-token"}),
            mock.patch.object(sys, "argv", ["dispatch_docs.py", "0.0.4", revision]),
            mock.patch.object(module.urllib.request, "urlopen", return_value=response) as request,
        ):
            module.main()
        payload = request.call_args.args[0]
        self.assertEqual(payload.method, "POST")
        self.assertEqual(
            json.loads(payload.data),
            {"ref": "main", "inputs": {"version": "0.0.4", "revision": revision}},
        )

    @parameterized.parameters("main", "abc123", "", "g" * 40)  # type: ignore[misc]
    def test_docs_dispatch_rejects_non_commit_references(self, revision: str) -> None:
        module = load_script("dispatch_docs")
        with (
            mock.patch.object(sys, "argv", ["dispatch_docs.py", "0.0.4", revision]),
            mock.patch.object(module.urllib.request, "urlopen") as request,
        ):
            with self.assertRaisesRegex(ValueError, "commit SHA"):
                module.main()
        request.assert_not_called()


if __name__ == "__main__":
    absltest.main()
