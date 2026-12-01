"""Discriminator constants and the generated-model re-export surface."""

from __future__ import annotations

from absl.testing import absltest
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex import agents
from snowflake.cortex.agents.api import ContentType, EventType, models
from snowflake.cortex.agents.constants import ALL_CONTENT_TYPES, ALL_EVENT_TYPES


class TestEventType(CortexAgentTestCase):
    def test_constants_are_plain_strings(self) -> None:
        self.assertEqual(EventType.RESPONSE_TEXT_DELTA, "response.text.delta")
        self.assertEqual(f"{EventType.METADATA}", "metadata")

    def test_covers_the_25_spec_event_types(self) -> None:
        self.assertEqual(len(ALL_EVENT_TYPES), 25)

    def test_every_constant_is_in_the_frozenset(self) -> None:
        self.assertIn(EventType.DEBUG_DELTA, ALL_EVENT_TYPES)
        self.assertNotIn("response.not.a.real.event", ALL_EVENT_TYPES)


class TestContentType(CortexAgentTestCase):
    def test_constants_are_plain_strings(self) -> None:
        self.assertEqual(ContentType.TOOL_RESULT, "tool_result")

    def test_covers_the_14_content_variants(self) -> None:
        self.assertEqual(len(ALL_CONTENT_TYPES), 14)


class TestEventModels(CortexAgentTestCase):
    def test_every_event_type_has_a_flat_model(self) -> None:
        self.assertEqual(set(models.EVENT_DATA_MODELS), ALL_EVENT_TYPES)

    def test_event_model_for_resolves_a_known_type(self) -> None:
        self.assertIs(models.event_model_for(EventType.RESPONSE_TEXT), models.TextEventData)

    def test_event_model_for_returns_none_for_an_unknown_type(self) -> None:
        self.assertIsNone(models.event_model_for("response.brand.new"))
        self.assertIsNone(models.event_model_for(None))

    def test_parse_event_validates_a_known_event(self) -> None:
        typed = models.parse_event({"event": "response.text.delta", "text": "hi", "content_index": 0})
        self.assertIsInstance(typed, models.TextDeltaEventData)
        assert isinstance(typed, models.TextDeltaEventData)
        self.assertEqual(typed.text, "hi")

    def test_parse_event_passes_an_unknown_event_through(self) -> None:
        raw = {"event": "response.brand.new", "x": 1}
        self.assertIs(models.parse_event(raw), raw)


class TestPublicSurface(CortexAgentTestCase):
    def test_every_name_in_all_is_importable(self) -> None:
        missing = [n for n in agents.__all__ if not hasattr(agents, n)]
        self.assertEqual(missing, [])

    def test_every_name_in_models_all_is_importable(self) -> None:
        missing = [n for n in models.__all__ if not hasattr(models, n)]
        self.assertEqual(missing, [])

    def test_the_legacy_stream_module_still_exports_iter_sse(self) -> None:
        from snowflake.cortex.agents.stream import iter_sse

        self.assertIsNotNone(iter_sse)


if __name__ == "__main__":
    absltest.main()
