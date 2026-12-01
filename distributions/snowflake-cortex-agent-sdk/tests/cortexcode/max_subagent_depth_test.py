"""Unit tests for the max_subagent_depth option."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

from absl.testing import absltest, parameterized
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents.cortexcode import CortexCodeAgentOptions
from snowflake.cortex.agents.cortexcode._internal.transport.subprocess_cli import (
    SubprocessCLITransport,
    merge_experimental_features,
)

ENV_VAR = "CORTEX_CODE_EXPERIMENTAL_FEATURES"


def _transport(**option_kwargs: Any) -> SubprocessCLITransport:
    options = CortexCodeAgentOptions(cli_path="/tmp/cortex", **option_kwargs)
    return SubprocessCLITransport(options=options)


class TestMaxSubagentDepthOption(CortexAgentTestCase):
    def test_forwards_depth_as_experimental_feature(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            env = _transport(max_subagent_depth=3)._build_env()
        self.assertEqual(json.loads(env[ENV_VAR]), {"maxSubagentDepth": 3})

    def test_merges_into_existing_parent_env_value(self) -> None:
        existing = json.dumps({"ctx": True, "maxSubagentDepth": 1})
        with patch.dict("os.environ", {ENV_VAR: existing}, clear=True):
            env = _transport(max_subagent_depth=2)._build_env()
        self.assertEqual(json.loads(env[ENV_VAR]), {"ctx": True, "maxSubagentDepth": 2})

    def test_merges_into_existing_options_env_value(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            env = _transport(
                max_subagent_depth=2,
                env={ENV_VAR: json.dumps({"ssh": True})},
            )._build_env()
        self.assertEqual(json.loads(env[ENV_VAR]), {"ssh": True, "maxSubagentDepth": 2})

    def test_rejects_boolean_shorthand(self) -> None:
        with (
            patch.dict("os.environ", {ENV_VAR: "true"}, clear=True),
            self.assertRaisesRegex(ValueError, "must be a JSON object"),
        ):
            _transport(max_subagent_depth=2)._build_env()

    @parameterized.parameters(0, -1, 1.5, True, "2", 6, 100)  # type: ignore[misc]
    def test_rejects_invalid_depths(self, depth: Any) -> None:
        with (
            patch.dict("os.environ", {}, clear=True),
            self.assertRaisesRegex(ValueError, "must be an int between 1 and 5"),
        ):
            _transport(max_subagent_depth=depth)._build_env()

    def test_accepts_the_cap_itself(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            env = _transport(max_subagent_depth=5)._build_env()
        self.assertEqual(json.loads(env[ENV_VAR]), {"maxSubagentDepth": 5})

    def test_omitted_leaves_env_untouched(self) -> None:
        existing = json.dumps({"ctx": True})
        with patch.dict("os.environ", {ENV_VAR: existing}, clear=True):
            env = _transport()._build_env()
        self.assertEqual(env[ENV_VAR], existing)

    def test_omitted_adds_no_env_key(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertNotIn(ENV_VAR, _transport()._build_env())


class TestMergeExperimentalFeatures(CortexAgentTestCase):
    @parameterized.parameters(None, "", "   ")  # type: ignore[misc]
    def test_stringifies_overlay_when_nothing_to_merge(self, existing: str | None) -> None:
        self.assertEqual(
            merge_experimental_features(existing, {"maxSubagentDepth": 2}),
            json.dumps({"maxSubagentDepth": 2}),
        )

    @parameterized.parameters("true", "false", "1", "[]", "not json")  # type: ignore[misc]
    def test_rejects_non_object_values(self, existing: str) -> None:
        with self.assertRaisesRegex(ValueError, "must be a JSON object"):
            merge_experimental_features(existing, {"maxSubagentDepth": 2})


if __name__ == "__main__":
    absltest.main()
