import copy
import json
from pathlib import Path
from typing import Any

from absl.testing import absltest, parameterized
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents.cortexcode._user_input import canonical_user_message

CASES = json.loads((Path(__file__).resolve().parent / "fixtures/user-input-cases.json").read_text())


class UserInputParityTest(CortexAgentTestCase):
    @parameterized.named_parameters(
        *(dict(testcase_name=case["name"], case=case) for case in CASES)
    )  # type: ignore[misc]
    def test_shared_user_input_contract(self, case: dict[str, Any]) -> None:
        value = copy.deepcopy(case["input"])
        before = copy.deepcopy(value)
        if case.get("reject"):
            with self.assertRaisesRegex(TypeError, "Invalid SDK user message"):
                canonical_user_message(value)
        else:
            result = canonical_user_message(value)
            self.assertEqual(result, case["canonical"])
            result["message"]["content"].clear()
        self.assertEqual(value, before)


if __name__ == "__main__":
    absltest.main()
