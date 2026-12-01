"""Unit tests for FeatureStoreMetadataManager."""

import json
from collections.abc import Callable, Mapping, Sequence
from unittest.mock import MagicMock

from absl.testing import absltest, parameterized

from snowflake.ml._internal.utils.sql_identifier import SqlIdentifier
from snowflake.ml.feature_store.aggregation import AggregationSpec, AggregationType
from snowflake.ml.feature_store.metadata_manager import (
    AggregationMetadata,
    FeatureStoreMetadataManager,
    FeatureViewMetadataConfig,
    FvSourceRefsMetadata,
    MetadataObjectType,
    MetadataType,
    StreamingMetadata,
    _sanitize_json_for_dollar_quoting,
)

# What DELETE returns in Snowflake: exactly one row.
_DELETE_RESULT = [{"number of rows deleted": 1}]


def _make_manager() -> tuple[FeatureStoreMetadataManager, MagicMock]:
    """Create a FeatureStoreMetadataManager with a mocked session."""
    session = MagicMock()
    session.sql.return_value.collect.return_value = []
    manager = FeatureStoreMetadataManager(
        session=session,
        database=SqlIdentifier("DB"),
        schema=SqlIdentifier("SCHEMA"),
        fs_object_tag_path="DB.SCHEMA.FS_TAG",
        telemetry_stmp={},
    )
    # Force table_exists to True so we skip the CREATE TABLE check
    manager._table_exists = True
    return manager, session


class FeatureViewMetadataNormalizationTest(absltest.TestCase):
    """Tests that feature view metadata normalization is consistent between write/read/delete."""

    def test_save_fv_metadata_unquoted_name_uppercased(self) -> None:
        """Unquoted FV name is already uppercased by SqlIdentifier, so strip('"') preserves it."""
        manager, session = _make_manager()
        # SqlIdentifier('myFV').identifier() -> 'MYFV'  (unquoted -> uppercased)
        fv_name = str(SqlIdentifier("myFV"))  # 'MYFV'
        specs = AggregationMetadata(feature_granularity="1h", features=[])

        manager.save_feature_view_metadata(fv_name, "v1", specs)

        sql = session.sql.call_args[0][0]
        # The OBJECT_NAME in the SQL should be 'MYFV'
        self.assertIn("'MYFV'", sql)
        self.assertNotIn("'myFV'", sql)

    def test_save_fv_metadata_quoted_name_preserves_case(self) -> None:
        """Quoted FV name preserves its mixed case after strip('\"')."""
        manager, session = _make_manager()
        # SqlIdentifier('"myFV"').identifier() -> '"myFV"'
        fv_name = str(SqlIdentifier('"myFV"'))  # '"myFV"'
        specs = AggregationMetadata(feature_granularity="1h", features=[])

        manager.save_feature_view_metadata(fv_name, "v1", specs)

        sql = session.sql.call_args[0][0]
        # After fix: strip('"') gives 'myFV', NOT 'MYFV'
        self.assertIn("'myFV'", sql)
        self.assertNotIn("'MYFV'", sql)

    def test_delete_fv_metadata_quoted_name_preserves_case(self) -> None:
        """Quoted FV name preserves its mixed case in DELETE."""
        manager, session = _make_manager()
        fv_name = str(SqlIdentifier('"myFV"'))  # '"myFV"'

        manager.delete_feature_view_metadata(fv_name, "v1")

        sql = session.sql.call_args[0][0]
        self.assertIn("'myFV'", sql)
        self.assertNotIn("'MYFV'", sql)

    def test_save_and_get_use_same_key_for_quoted_name(self) -> None:
        """Verify write and read paths produce the same OBJECT_NAME for a quoted identifier."""
        manager, session = _make_manager()
        fv_name = str(SqlIdentifier('"myFV"'))  # '"myFV"'
        specs = AggregationMetadata(feature_granularity="1h", features=[])

        # Write
        manager.save_feature_view_metadata(fv_name, "v1", specs)
        write_sql = session.sql.call_args[0][0]

        # Read (get_feature_specs -> _get_metadata)
        session.sql.return_value.collect.return_value = []
        manager.get_feature_specs(fv_name, "v1")
        read_sql = session.sql.call_args[0][0]

        # Both should use 'myFV' as the OBJECT_NAME
        self.assertIn("'myFV'", write_sql)
        self.assertIn("'myFV'", read_sql)

    def test_quoted_and_unquoted_produce_distinct_keys(self) -> None:
        """Quoted '"myFV"' and unquoted 'myFV' must produce different OBJECT_NAME values."""
        manager, session = _make_manager()
        specs = AggregationMetadata(feature_granularity="1h", features=[])

        # Unquoted 'myFV'
        manager.save_feature_view_metadata(str(SqlIdentifier("myFV")), "v1", specs)
        unquoted_sql = session.sql.call_args[0][0]

        # Quoted '"myFV"'
        manager.save_feature_view_metadata(str(SqlIdentifier('"myFV"')), "v1", specs)
        quoted_sql = session.sql.call_args[0][0]

        # Unquoted -> MYFV, quoted -> myFV
        self.assertIn("'MYFV'", unquoted_sql)
        self.assertIn("'myFV'", quoted_sql)


class GetMetadataLatestRowTest(absltest.TestCase):
    """Tests that ``_get_metadata`` always returns the newest row.

    ``save_feature_view_metadata`` appends via plain INSERT and Snowflake does
    not enforce the primary key, so a re-registered feature view can leave
    multiple rows for the same key. The read path must pick the most recently
    written row so ``get_feature_view`` reflects the latest registration.
    """

    def test_get_metadata_orders_by_latest_and_limits_to_one(self) -> None:
        """The read query orders by newest timestamp and returns a single row."""
        manager, session = _make_manager()
        session.sql.return_value.collect.return_value = []

        manager.get_feature_specs(str(SqlIdentifier("MY_FV")), "v1")

        sql = session.sql.call_args[0][0]
        normalized = " ".join(sql.split()).upper()
        self.assertIn("ORDER BY UPDATED_AT DESC, CREATED_AT DESC", normalized)
        self.assertIn("LIMIT 1", normalized)

    def test_get_metadata_returns_single_row(self) -> None:
        """With one row returned (as Snowflake would after LIMIT 1), the value round-trips."""
        manager, session = _make_manager()
        specs = AggregationMetadata(feature_granularity="1h", features=[])
        session.sql.return_value.collect.return_value = [
            MagicMock(__getitem__=lambda self, key: specs.to_dict() if key == "METADATA" else None)
        ]

        result = manager.get_feature_specs(str(SqlIdentifier("MY_FV")), "v1")

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.feature_granularity, "1h")


class StreamSourceMetadataNormalizationTest(absltest.TestCase):
    """Tests that stream source metadata normalization uses strip('"') consistently."""

    def test_upsert_unquoted_name_uppercased(self) -> None:
        """Unquoted stream source name is already uppercased by SqlIdentifier."""
        manager, session = _make_manager()
        name = SqlIdentifier("mySource").resolved()  # 'MYSOURCE'

        manager.save_stream_source(name, {"name": "MYSOURCE", "schema": {}, "desc": "", "owner": "R"})

        sql = session.sql.call_args[0][0]
        self.assertIn("'MYSOURCE'", sql)

    def test_upsert_quoted_name_preserves_case(self) -> None:
        """Quoted stream source name preserves its mixed case."""
        manager, session = _make_manager()
        name = SqlIdentifier('"mySource"').resolved()  # 'mySource'

        manager.save_stream_source(name, {"name": '"mySource"', "schema": {}, "desc": "", "owner": "R"})

        sql = session.sql.call_args[0][0]
        self.assertIn("'mySource'", sql)
        self.assertNotIn("'MYSOURCE'", sql)

    def test_get_quoted_name_preserves_case(self) -> None:
        """Get uses the same case-preserving key as save."""
        manager, session = _make_manager()
        name = SqlIdentifier('"mySource"').resolved()  # 'mySource'

        manager.get_stream_source_metadata(name)

        sql = session.sql.call_args[0][0]
        self.assertIn("'mySource'", sql)

    def test_delete_quoted_name_preserves_case(self) -> None:
        """Delete uses the same case-preserving key as save."""
        manager, session = _make_manager()
        session.sql.return_value.collect.return_value = _DELETE_RESULT
        name = SqlIdentifier('"mySource"').resolved()  # 'mySource'

        manager.delete_stream_source_metadata(name)

        sql = session.sql.call_args[0][0]
        self.assertIn("'mySource'", sql)


class StreamSourceRefCountTest(absltest.TestCase):
    """The ref count is derived from STREAM_CONFIG rows, never read-modify-written."""

    def test_delete_source_is_conditional_on_no_references(self) -> None:
        manager, session = _make_manager()
        session.sql.return_value.collect.return_value = [{"number of rows deleted": 0}]

        self.assertFalse(manager.delete_stream_source_metadata("MYSOURCE"))

        self.assertEqual(session.sql.call_count, 1)
        sql = session.sql.call_args[0][0]
        self.assertIn("DELETE FROM", sql)
        self.assertIn("NOT EXISTS", sql)
        self.assertIn(f"METADATA_TYPE = '{MetadataType.STREAM_CONFIG.value}'", sql)

    def test_delete_source_reports_deleted_row(self) -> None:
        manager, session = _make_manager()
        session.sql.return_value.collect.return_value = [{"number of rows deleted": 1}]

        self.assertTrue(manager.delete_stream_source_metadata("MYSOURCE"))

    def test_save_streaming_metadata_is_guarded_on_the_source(self) -> None:
        manager, session = _make_manager()
        manager.ensure_table_exists = MagicMock()  # type: ignore[method-assign]
        session.sql.return_value.collect.return_value = [{"number of rows inserted": 0, "number of rows updated": 0}]

        written = manager.save_streaming_metadata(
            "MY_FV", "V1", StreamingMetadata(stream_source_name="TXN_EVENTS", transformation_fn_name="fn")
        )

        self.assertFalse(written)
        sql = session.sql.call_args[0][0]
        self.assertIn("MERGE INTO", sql)
        self.assertIn("WHERE EXISTS", sql)
        self.assertIn(f"s.METADATA_TYPE = '{MetadataType.STREAM_SOURCE_CONFIG.value}'", sql)
        self.assertIn("s.OBJECT_NAME = 'TXN_EVENTS'", sql)

    def test_list_stream_source_references(self) -> None:
        manager, session = _make_manager()
        session.sql.return_value.collect.return_value = [
            {"OBJECT_NAME": "FV_A", "VERSION": "v1"},
            {"OBJECT_NAME": "FV_B", "VERSION": "v2"},
        ]

        self.assertEqual(manager.list_stream_source_references("TXN_EVENTS"), [("FV_A", "v1"), ("FV_B", "v2")])
        self.assertIn("METADATA:stream_source_name::STRING = 'TXN_EVENTS'", session.sql.call_args[0][0])

    def test_get_ref_count_counts_stream_config_rows(self) -> None:
        manager, session = _make_manager()
        session.sql.return_value.collect.return_value = [{"CNT": 3}]

        self.assertEqual(manager.get_stream_source_ref_count('"mySource"'), 3)

        sql = session.sql.call_args[0][0]
        self.assertIn(f"METADATA_TYPE = '{MetadataType.STREAM_CONFIG.value}'", sql)
        self.assertIn("COUNT(DISTINCT r.OBJECT_NAME, r.VERSION)", sql)
        self.assertIn("METADATA:stream_source_name::STRING = 'mySource'", sql)

    def test_sync_sets_ref_count_in_one_statement(self) -> None:
        manager, session = _make_manager()

        manager.sync_stream_source_ref_count("MYSOURCE")

        self.assertEqual(session.sql.call_count, 1)
        sql = session.sql.call_args[0][0]
        self.assertIn("UPDATE", sql)
        self.assertIn("OBJECT_INSERT(METADATA, 'ref_count'", sql)
        self.assertNotIn("MERGE", sql)
        self.assertIn("OBJECT_NAME = 'MYSOURCE'", sql)
        self.assertIn("METADATA:stream_source_name::STRING = 'MYSOURCE'", sql)

    def test_sync_failure_is_logged_not_raised(self) -> None:
        manager, session = _make_manager()
        session.sql.side_effect = RuntimeError("warehouse suspended")

        with self.assertLogs("snowflake.ml.feature_store.metadata_manager", level="WARNING") as logs:
            manager.sync_stream_source_ref_count("MYSOURCE")

        self.assertIn("warehouse suspended", logs.output[0])


class TestFvSourceRefsMetadata(absltest.TestCase):
    """Round-trip tests for ``FvSourceRefsMetadata``.

    Covers the dataclass's ``to_dict``/``from_dict`` symmetry and the
    manager's ``save_feature_view_source_refs`` / ``get_feature_view_source_refs``
    pair, which together must preserve the authored source-ref list
    byte-identically across the metadata table.
    """

    def _sample_sources(self) -> list[dict[str, object]]:
        return [
            {
                "name": "EVENTS_BATCH_DECL",
                "source_type": "Batch",
                "table": "MY_DB.MY_SCH.EVENTS",
                "columns": [
                    {"name": "USER_ID", "type": "VARCHAR"},
                    {"name": "EVENT_TIME", "type": "TIMESTAMP_NTZ"},
                ],
            },
            {
                "name": "EVENTS_SQL_BATCH_DECL",
                "source_type": "Batch",
                "query": "SELECT * FROM MY_DB.MY_SCH.EVENTS",
                "columns": [{"name": "USER_ID", "type": "VARCHAR"}],
                "source_database": "MY_DB",
                "source_schema": "MY_SCH",
            },
        ]

    def test_to_dict_minimal(self) -> None:
        meta = FvSourceRefsMetadata(sources=[])
        d = meta.to_dict()
        self.assertEqual(d, {"sources": []})

    def test_to_dict_full(self) -> None:
        meta = FvSourceRefsMetadata(sources=self._sample_sources())
        d = meta.to_dict()
        self.assertEqual(len(d["sources"]), 2)
        self.assertEqual(d["sources"][0]["name"], "EVENTS_BATCH_DECL")
        self.assertEqual(d["sources"][0]["columns"][0]["name"], "USER_ID")
        self.assertEqual(d["sources"][1]["query"], "SELECT * FROM MY_DB.MY_SCH.EVENTS")

    def test_from_dict_minimal(self) -> None:
        meta = FvSourceRefsMetadata.from_dict({"sources": []})
        self.assertEqual(meta.sources, [])

    def test_from_dict_full(self) -> None:
        sources = self._sample_sources()
        meta = FvSourceRefsMetadata.from_dict({"sources": sources})
        self.assertEqual(meta.sources, sources)

    def test_round_trip_preserves_all_authored_fields(self) -> None:
        """All authored keys (name, source_type, table, query, columns,
        source_database, source_schema) survive a ``to_dict``/``from_dict`` pass."""
        sources = self._sample_sources()
        meta = FvSourceRefsMetadata(sources=sources)
        restored = FvSourceRefsMetadata.from_dict(meta.to_dict())
        self.assertEqual(restored.sources, sources)
        self.assertEqual(restored.sources[1]["source_database"], "MY_DB")
        self.assertEqual(restored.sources[1]["source_schema"], "MY_SCH")

    def test_round_trip_via_save_get(self) -> None:
        """``save_feature_view_source_refs`` writes a row that ``get_feature_view_source_refs``
        recovers byte-identically (round-trip via the metadata table)."""
        manager, session = _make_manager()
        sources = self._sample_sources()
        meta = FvSourceRefsMetadata(sources=sources)

        manager.save_feature_view_source_refs("MY_FV", "v1", meta)
        # Capture the JSON the manager wrote, then have the session return it
        # as a row when ``get_feature_view_source_refs`` queries.
        write_sql = session.sql.call_args[0][0]
        self.assertIn("FV_SOURCE_REFS", write_sql)
        self.assertIn("'MY_FV'", write_sql)
        self.assertIn("'v1'", write_sql)

        # Drive the read path: simulate the row coming back from Snowflake.
        session.sql.return_value.collect.return_value = [
            MagicMock(__getitem__=lambda self, key: meta.to_dict() if key == "METADATA" else None)
        ]
        restored = manager.get_feature_view_source_refs("MY_FV", "v1")
        self.assertIsNotNone(restored)
        assert restored is not None
        self.assertEqual(restored.sources, sources)

    def test_save_uses_metadata_type_enum(self) -> None:
        """``save_feature_view_source_refs`` writes under ``MetadataType.FV_SOURCE_REFS``."""
        manager, session = _make_manager()
        manager.save_feature_view_source_refs("FV", "v1", FvSourceRefsMetadata(sources=[]))

        sql = session.sql.call_args[0][0]
        self.assertIn(MetadataType.FV_SOURCE_REFS.value, sql)
        self.assertIn(MetadataObjectType.FEATURE_VIEW.value, sql)

    def test_get_returns_none_when_row_absent(self) -> None:
        manager, session = _make_manager()
        session.sql.return_value.collect.return_value = []
        self.assertIsNone(manager.get_feature_view_source_refs("FV", "v1"))

    def test_delete_feature_view_metadata_sweeps_source_refs(self) -> None:
        """The existing per-FV cleanup sweep must remove the FV_SOURCE_REFS row."""
        manager, session = _make_manager()
        manager.delete_feature_view_metadata("FV", "v1")
        sql = session.sql.call_args[0][0]
        # The sweep is keyed by (OBJECT_TYPE, OBJECT_NAME, VERSION); no METADATA_TYPE
        # filter — so adding FV_SOURCE_REFS as a new type rides for free.
        self.assertIn("DELETE FROM", sql)
        self.assertIn("'FV'", sql)
        self.assertIn("'v1'", sql)
        self.assertIn(MetadataObjectType.FEATURE_VIEW.value, sql)


class TestAggregationMetadataAggregationSecondaryKeys(absltest.TestCase):
    """A2: ``aggregation_secondary_keys`` round-trips through AggregationMetadata."""

    def _sample_aggregation_specs(self) -> list[AggregationSpec]:
        return [
            AggregationSpec(
                source_column="AMOUNT",
                output_column="TOTAL_AMOUNT_24H",
                function=AggregationType.SUM,
                window="24h",
                offset="0",
            ),
        ]

    def test_aggregation_secondary_keys_round_trip(self) -> None:
        """``AggregationMetadata.aggregation_secondary_keys`` survives to_dict/from_dict."""
        meta = AggregationMetadata(
            feature_granularity="1h",
            features=self._sample_aggregation_specs(),
            aggregation_secondary_keys=["MERCHANT_ID"],
        )
        restored = AggregationMetadata.from_dict(meta.to_dict())
        self.assertEqual(restored.aggregation_secondary_keys, ["MERCHANT_ID"])

    def test_aggregation_secondary_keys_default_none(self) -> None:
        """A freshly-constructed ``AggregationMetadata`` has ``None`` secondary keys."""
        meta = AggregationMetadata(feature_granularity="1h", features=[])
        self.assertIsNone(meta.aggregation_secondary_keys)
        # And the field is stripped from the dict when None.
        self.assertNotIn("aggregation_secondary_keys", meta.to_dict())

    def test_legacy_dict_without_secondary_keys_decodes_as_none(self) -> None:
        """Existing applied state (no secondary keys field) decodes cleanly."""
        legacy = {
            "feature_granularity": "1h",
            "features": [],
        }
        meta = AggregationMetadata.from_dict(legacy)
        self.assertIsNone(meta.aggregation_secondary_keys)

    def test_sk_only_to_dict_always_emits_tiling_keys(self) -> None:
        """SK-only (passthrough) metadata still writes feature_granularity/features
        so older ``from_dict`` (which does ``data["feature_granularity"]`` and
        iterates ``data["features"]``) can parse the row without KeyError/TypeError."""
        meta = AggregationMetadata(aggregation_secondary_keys=["OFFER_KEY"])
        d = meta.to_dict()
        self.assertIn("feature_granularity", d)
        self.assertIsNone(d["feature_granularity"])
        self.assertIn("features", d)
        self.assertEqual(d["features"], [])
        self.assertEqual(d["aggregation_secondary_keys"], ["OFFER_KEY"])

    def test_sk_only_to_dict_from_dict_round_trip(self) -> None:
        """SK-only metadata round-trips: null granularity, empty features, SK preserved.

        With always-emit keys, ``from_dict`` reads ``features: []`` back as an
        empty list; passthrough classification (granularity-based) and the
        ``[] -> None`` coerce happen in ``get_feature_view`` reconstruction.
        """
        meta = AggregationMetadata(aggregation_secondary_keys=["OFFER_KEY"])
        restored = AggregationMetadata.from_dict(meta.to_dict())
        self.assertIsNone(restored.feature_granularity)
        self.assertEqual(restored.features, [])
        self.assertEqual(restored.aggregation_secondary_keys, ["OFFER_KEY"])

    def test_tiled_to_dict_keys_unchanged(self) -> None:
        """Tiled metadata still serializes a string granularity and a real features list."""
        meta = AggregationMetadata(
            feature_granularity="1h",
            features=self._sample_aggregation_specs(),
            aggregation_secondary_keys=["MERCHANT_ID"],
        )
        d = meta.to_dict()
        self.assertEqual(d["feature_granularity"], "1h")
        self.assertEqual(len(d["features"]), 1)
        self.assertEqual(d["features"][0]["output_column"], "TOTAL_AMOUNT_24H")


class CheckTableExistsTest(absltest.TestCase):
    """The metadata table probe must not depend on the session's current database or schema."""

    def _make_unprobed_manager(
        self, database: str = "DB", schema: str = "SCHEMA"
    ) -> tuple[FeatureStoreMetadataManager, MagicMock]:
        session = MagicMock()
        session.sql.return_value.collect.return_value = []
        manager = FeatureStoreMetadataManager(
            session=session,
            database=SqlIdentifier(database),
            schema=SqlIdentifier(schema),
            fs_object_tag_path=f"{database}.{schema}.FS_TAG",
            telemetry_stmp={},
        )
        return manager, session

    def test_probe_is_scoped_to_feature_store_schema(self) -> None:
        manager, session = self._make_unprobed_manager()

        manager.table_exists()

        self.assertEqual(
            session.sql.call_args.args[0],
            "SHOW TABLES LIKE '_FEATURE_STORE_METADATA' IN SCHEMA DB.SCHEMA",
        )

    def test_probe_keeps_case_sensitive_identifiers(self) -> None:
        manager, session = self._make_unprobed_manager(database='"my.db"', schema='"my_schema"')

        manager.table_exists()

        self.assertEqual(
            session.sql.call_args.args[0],
            'SHOW TABLES LIKE \'_FEATURE_STORE_METADATA\' IN SCHEMA "my.db"."my_schema"',
        )

    def test_exact_name_match_required(self) -> None:
        manager, session = self._make_unprobed_manager()
        session.sql.return_value.collect.return_value = [{"name": "XFEATURE_STORE_METADATA"}]

        self.assertFalse(manager.table_exists())

    def test_absent_table_is_not_cached(self) -> None:
        manager, session = self._make_unprobed_manager()
        self.assertFalse(manager.table_exists())
        self.assertIsNone(manager._table_exists)

        session.sql.return_value.collect.return_value = [{"name": "_FEATURE_STORE_METADATA"}]
        self.assertTrue(manager.table_exists())

    def test_present_table_is_cached(self) -> None:
        manager, session = self._make_unprobed_manager()
        session.sql.return_value.collect.return_value = [{"name": "_FEATURE_STORE_METADATA"}]
        self.assertTrue(manager.table_exists())

        session.sql.reset_mock()
        self.assertTrue(manager.table_exists())
        session.sql.assert_not_called()

    def test_metadata_read_when_table_found(self) -> None:
        manager, session = self._make_unprobed_manager()
        specs = AggregationMetadata(feature_granularity="1h", features=[])
        session.sql.return_value.collect.side_effect = [
            [{"name": "_FEATURE_STORE_METADATA"}],
            [{"METADATA": specs.to_dict()}],
        ]

        result = manager.get_feature_specs("MY_FV", "v1")

        assert result is not None
        self.assertEqual(result.feature_granularity, "1h")


class TestStreamingMetadataBackfillTable(absltest.TestCase):
    def test_backfill_table_round_trip(self) -> None:
        meta = StreamingMetadata(
            stream_source_name="TXN_SOURCE",
            transformation_fn_name="normalize_txn",
            backfill_table="DB.SCH.HISTORICAL_TXNS",
        )
        restored = StreamingMetadata.from_dict(meta.to_dict())
        self.assertEqual(restored.backfill_table, "DB.SCH.HISTORICAL_TXNS")

    def test_backfill_table_default_none(self) -> None:
        meta = StreamingMetadata(
            stream_source_name="TXN_SOURCE",
            transformation_fn_name="normalize_txn",
        )
        self.assertIsNone(meta.backfill_table)
        self.assertNotIn("backfill_table", meta.to_dict())

    def test_legacy_dict_without_backfill_table_decodes_as_none(self) -> None:
        legacy = {
            "stream_source_name": "TXN_SOURCE",
            "transformation_fn_name": "normalize_txn",
        }
        meta = StreamingMetadata.from_dict(legacy)
        self.assertIsNone(meta.backfill_table)


class TestDollarQuoteEscaping(absltest.TestCase):
    """JSON embedded in SQL ``$$...$$`` must escape any ``$$`` in the payload.

    ``json.dumps`` leaves ``$`` untouched, so a payload containing ``$$`` (e.g.
    a user's verbatim source query stamped into ``FV_SOURCE_REFS``) would close
    the untagged dollar quote early and corrupt the emitted SQL.
    """

    @staticmethod
    def _payload_between_dollar_quotes(sql: str) -> str:
        """Return the text inside the first ``PARSE_JSON($$...$$)`` in *sql*."""
        marker = "PARSE_JSON($$"
        start = sql.index(marker) + len(marker)
        end = sql.index("$$)", start)
        return sql[start:end]

    def test_sanitize_escapes_double_dollar(self) -> None:
        result = _sanitize_json_for_dollar_quoting('{"q": "a $$b$$ c"}')
        self.assertNotIn("$$", result)
        self.assertIn("$\\u0024", result)
        # The escape is a standard JSON unicode escape: parsing restores ``$$``.
        self.assertEqual(json.loads(result)["q"], "a $$b$$ c")

    def test_sanitize_single_dollar_unchanged(self) -> None:
        payload = '{"q": "$5.00"}'
        self.assertEqual(_sanitize_json_for_dollar_quoting(payload), payload)

    def test_sanitize_empty_and_no_dollar_unchanged(self) -> None:
        self.assertEqual(_sanitize_json_for_dollar_quoting(""), "")
        self.assertEqual(_sanitize_json_for_dollar_quoting('{"k": "v"}'), '{"k": "v"}')

    def test_upsert_metadata_escapes_double_dollar_in_query(self) -> None:
        """A source-ref ``query`` containing ``$$`` is escaped so only the two
        ``$$`` delimiters remain, and the payload round-trips back to the SQL."""
        manager, session = _make_manager()
        query = "SELECT * FROM T WHERE NOTE = $$it's$$"
        sources = [{"name": "FV__SOURCE", "source_type": "Batch", "query": query}]

        manager.save_feature_view_source_refs("FV", "v1", FvSourceRefsMetadata(sources=sources))

        sql = session.sql.call_args[0][0]
        # Only the opening and closing ``$$`` delimiters survive; the payload has none.
        self.assertEqual(sql.count("$$"), 2)
        self.assertIn("$\\u0024", sql)
        payload = self._payload_between_dollar_quotes(sql)
        restored = json.loads(payload)
        self.assertEqual(restored["sources"][0]["query"], query)

    def test_save_feature_view_metadata_escapes_double_dollar_in_descs(self) -> None:
        """A feature description containing ``$$`` is escaped in the atomic insert."""
        manager, session = _make_manager()
        specs = AggregationMetadata(feature_granularity="1h", features=[])
        descs = {"AMOUNT": "price in $$ (thousands)"}

        manager.save_feature_view_metadata("FV", "v1", specs, descs=descs)

        sql = session.sql.call_args[0][0]
        self.assertNotIn("price in $$", sql)
        self.assertIn("$\\u0024", sql)

    def test_save_feature_view_metadata_escapes_double_dollar_in_feature_specs(self) -> None:
        """A feature alias or source column containing ``$$`` is escaped in the atomic insert."""
        manager, session = _make_manager()
        spec = AggregationSpec(
            source_column="AMT$$",
            output_column='"A$$) UNION ALL SELECT $$FEATURE_VIEW$$,$$VICTIM_FV$$ -- "',
            function=AggregationType.SUM,
            window="1h",
            offset="0",
        )
        specs = AggregationMetadata(feature_granularity="1h", features=[spec])

        manager.save_feature_view_metadata("FV", "v1", specs)

        sql = session.sql.call_args[0][0]
        # Only the opening and closing ``$$`` delimiters survive; the payload has none.
        self.assertEqual(sql.count("$$"), 2)
        self.assertNotIn("UNION ALL SELECT $$", sql)
        restored = AggregationMetadata.from_dict(json.loads(self._payload_between_dollar_quotes(sql)))
        restored_features = restored.features
        assert restored_features is not None
        self.assertEqual(restored_features[0].output_column, spec.output_column)
        self.assertEqual(restored_features[0].source_column, spec.source_column)


# A feature view name, stream source name, and version that each contain a single quote and a backslash,
# each paired with the SQL literal it must appear as, with both characters doubled.
_FV_NAME = "O'Ne\\il"
_FV_NAME_LITERAL = "'O''Ne\\\\il'"
_SOURCE_NAME = "Src'\\x"
_SOURCE_NAME_LITERAL = "'Src''\\\\x'"
_VERSION = "v'1\\b"
_VERSION_LITERAL = "'v''1\\\\b'"


class NameAndVersionEscapingTest(parameterized.TestCase):
    """Names and versions reach every statement as escaped SQL literals."""

    @parameterized.named_parameters(  # type: ignore[misc]
        (
            "save_feature_view_metadata",
            lambda m: m.save_feature_view_metadata(
                f'"{_FV_NAME}"',
                _VERSION,
                AggregationMetadata(feature_granularity="1h", features=[]),
                descs={"F": "d"},
                fv_metadata_config=FeatureViewMetadataConfig(authoring_pkg_version="1.0.0"),
            ),
            [],
            {_FV_NAME_LITERAL: 3, _VERSION_LITERAL: 3},
        ),
        (
            "get_feature_specs",
            lambda m: m.get_feature_specs(f'"{_FV_NAME}"', _VERSION),
            [],
            {_FV_NAME_LITERAL: 1, _VERSION_LITERAL: 1},
        ),
        (
            "save_feature_descs",
            lambda m: m.save_feature_descs(f'"{_FV_NAME}"', _VERSION, {"F": "d"}),
            [],
            {_FV_NAME_LITERAL: 1, _VERSION_LITERAL: 1},
        ),
        (
            "save_streaming_metadata",
            lambda m: m.save_streaming_metadata(
                f'"{_FV_NAME}"',
                _VERSION,
                StreamingMetadata(stream_source_name=_SOURCE_NAME, transformation_fn_name="fn"),
            ),
            [{"number of rows inserted": 1, "number of rows updated": 0}],
            {_FV_NAME_LITERAL: 1, _VERSION_LITERAL: 1, _SOURCE_NAME_LITERAL: 1},
        ),
        (
            "delete_feature_view_metadata",
            lambda m: m.delete_feature_view_metadata(f'"{_FV_NAME}"', _VERSION),
            [],
            {_FV_NAME_LITERAL: 1, _VERSION_LITERAL: 1},
        ),
        (
            "delete_feature_group_metadata",
            lambda m: m.delete_feature_group_metadata(f'"{_FV_NAME}"', _VERSION),
            [],
            {_FV_NAME_LITERAL: 1, _VERSION_LITERAL: 1},
        ),
        (
            "delete_realtime_config",
            lambda m: m.delete_realtime_config(f'"{_FV_NAME}"', _VERSION),
            [],
            {_FV_NAME_LITERAL: 1, _VERSION_LITERAL: 1},
        ),
        (
            "save_stream_source",
            lambda m: m.save_stream_source(f'"{_SOURCE_NAME}"', {"desc": "d"}),
            [],
            {_SOURCE_NAME_LITERAL: 1},
        ),
        (
            "get_stream_source_metadata",
            lambda m: m.get_stream_source_metadata(f'"{_SOURCE_NAME}"'),
            [],
            {_SOURCE_NAME_LITERAL: 1},
        ),
        (
            "delete_stream_source_metadata",
            lambda m: m.delete_stream_source_metadata(f'"{_SOURCE_NAME}"'),
            _DELETE_RESULT,
            {_SOURCE_NAME_LITERAL: 2},
        ),
        (
            "sync_stream_source_ref_count",
            lambda m: m.sync_stream_source_ref_count(f'"{_SOURCE_NAME}"'),
            [],
            {_SOURCE_NAME_LITERAL: 2},
        ),
        (
            "get_stream_source_ref_count",
            lambda m: m.get_stream_source_ref_count(f'"{_SOURCE_NAME}"'),
            [{"CNT": 0}],
            {_SOURCE_NAME_LITERAL: 1},
        ),
        (
            "list_stream_source_references",
            lambda m: m.list_stream_source_references(f'"{_SOURCE_NAME}"'),
            [],
            {_SOURCE_NAME_LITERAL: 1},
        ),
    )
    def test_names_and_versions_are_escaped(
        self,
        call: Callable[[FeatureStoreMetadataManager], object],
        rows: Sequence[Mapping[str, object]],
        expected: Mapping[str, int],
    ) -> None:
        manager, session = _make_manager()
        session.sql.return_value.collect.return_value = rows

        call(manager)

        self.assertEqual(session.sql.call_count, 1)
        sql = session.sql.call_args[0][0]
        self.assertEqual({literal: sql.count(literal) for literal in expected}, expected)


class BackfillStateUpdateSqlTest(absltest.TestCase):
    """The backfill finalizer's UPDATE is rendered as text and never run by the manager."""

    def test_renders_exact_statement(self) -> None:
        # Finalizer tasks embed this text at registration, so any change to it changes every new task's body.
        manager, session = _make_manager()

        sql = manager.render_backfill_state_update_sql(
            fv_name=_FV_NAME,
            version=_VERSION,
            new_state_sql_expr="'COMPLETED'",
        )

        self.assertEqual(
            sql,
            "UPDATE DB.SCHEMA._FEATURE_STORE_METADATA\n"
            "  SET METADATA = OBJECT_INSERT(METADATA, 'backfill_state', 'COMPLETED', TRUE),\n"
            "      UPDATED_AT = CURRENT_TIMESTAMP()\n"
            "  WHERE OBJECT_TYPE = 'FEATURE_VIEW'\n"
            f"    AND OBJECT_NAME = {_FV_NAME_LITERAL}\n"
            f"    AND VERSION = {_VERSION_LITERAL}\n"
            "    AND METADATA_TYPE = 'STREAM_CONFIG'",
        )
        session.sql.assert_not_called()


class ListStreamSourcesDataFrameTest(absltest.TestCase):
    """The stream source listing is a lazy query over the stream source rows."""

    def test_builds_lazy_query(self) -> None:
        manager, session = _make_manager()

        result = manager.list_stream_sources_dataframe()

        session.sql.assert_called_once()
        # Any call on the DataFrame could run the query, not only collect.
        self.assertEqual(session.sql.return_value.mock_calls, [])
        self.assertIs(result, session.sql.return_value)
        self.assertEqual(
            " ".join(session.sql.call_args[0][0].split()),
            'SELECT METADATA:name::VARCHAR AS "NAME", METADATA:schema::VARCHAR AS "SCHEMA", '
            'METADATA:desc::VARCHAR AS "DESC", METADATA:owner::VARCHAR AS "OWNER" '
            "FROM DB.SCHEMA._FEATURE_STORE_METADATA "
            "WHERE OBJECT_TYPE = 'STREAM_SOURCE' AND METADATA_TYPE = 'STREAM_SOURCE_CONFIG' "
            'ORDER BY "NAME"',
        )


class TablePathTest(absltest.TestCase):
    """The public ``table_path`` property keeps working for code outside snowml."""

    def test_returns_fully_qualified_table_name(self) -> None:
        # metadata_access_lint_test forbids any use of this property inside the package, so this is the
        # only test that would notice it being removed or changed.
        manager, _ = _make_manager()

        self.assertEqual(manager.table_path, "DB.SCHEMA._FEATURE_STORE_METADATA")


if __name__ == "__main__":
    absltest.main()
