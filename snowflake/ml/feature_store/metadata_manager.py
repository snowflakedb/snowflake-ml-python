"""Metadata manager for Feature Store internal metadata table.

This module provides a centralized class for managing the internal metadata table
used by Feature Store to store configuration that doesn't fit in Snowflake object
properties (tags, comments, etc.).

Currently used for:
- Feature specifications for tiled feature views
- Feature descriptions for tiled feature views (since tile columns differ from output columns)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from snowflake.ml._internal.utils import sql_literal
from snowflake.ml._internal.utils.sql_identifier import SqlIdentifier
from snowflake.ml.feature_store.aggregation import AggregationSpec

if TYPE_CHECKING:
    from snowflake.snowpark import DataFrame, Session

logger = logging.getLogger(__name__)

# Table and column names
_METADATA_TABLE_NAME = "_FEATURE_STORE_METADATA"
_METADATA_TABLE_COMMENT = (
    "Internal metadata table for Feature Store. " "DO NOT modify directly - used for Feature Store internal operations."
)


def _sanitize_json_for_dollar_quoting(payload: str) -> str:
    """Escape ``$$`` as ``$\\u0024`` so JSON is safe inside SQL ``$$...$$``.

    ``json.dumps`` leaves ``$`` untouched, so a payload containing ``$$`` would
    close the untagged dollar quote early. ``\\u0024`` is the JSON unicode escape
    for ``$``; ``PARSE_JSON`` decodes it back to ``$``.

    Args:
        payload: A ``json.dumps`` result about to be embedded in ``$$...$$``.

    Returns:
        The payload with every ``$$`` replaced by ``$\\u0024``.
    """
    return payload.replace("$$", "$\\u0024")


class MetadataObjectType(str, Enum):
    """Types of objects that can have metadata stored."""

    FEATURE_VIEW = "FEATURE_VIEW"
    STREAM_SOURCE = "STREAM_SOURCE"
    FEATURE_GROUP = "FEATURE_GROUP"


class MetadataType(str, Enum):
    """Types of metadata that can be stored."""

    FEATURE_SPECS = "FEATURE_SPECS"
    FEATURE_DESCS = "FEATURE_DESCS"
    ROLLUP_CONFIG = "ROLLUP_CONFIG"
    STREAM_SOURCE_CONFIG = "STREAM_SOURCE_CONFIG"
    STREAM_CONFIG = "STREAM_CONFIG"
    FEATURE_GROUP_CONFIG = "FEATURE_GROUP_CONFIG"
    # Persisted configuration for realtime feature views (RTFV). Holds
    # everything ``get_feature_view`` needs to faithfully reconstruct the
    # original :class:`RealtimeConfig`: compute_fn source + name, source FV
    # references (as ``FvSourceRef`` rows), request source schema, output
    # schema, and the captured output_columns list.
    REALTIME_CONFIG = "REALTIME_CONFIG"
    # Append-only config (e.g. backup_source). Stored in the metadata table
    # rather than the DT tag to avoid the 256-char tag limit.
    APPEND_ONLY_CONFIG = "APPEND_ONLY_CONFIG"
    FEATURE_VIEW_METADATA = "FEATURE_VIEW_METADATA"
    # Authored source-ref list captured at ``register_feature_view`` time
    # and replayed by ``get_feature_view`` so source bindings survive the
    # round trip without being reparsed out of the dynamic-table text.
    FV_SOURCE_REFS = "FV_SOURCE_REFS"


@dataclass
class FeatureViewMetadataConfig:
    """General-purpose metadata for a registered feature view.

    Stored under MetadataType.FEATURE_VIEW_METADATA. Currently tracks the
    snowml package version that authored the feature view, used to select
    between legacy and new tile/merge behavior.
    """

    authoring_pkg_version: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {"authoring_pkg_version": self.authoring_pkg_version}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureViewMetadataConfig:
        """Create from dictionary."""
        return cls(authoring_pkg_version=data["authoring_pkg_version"])


@dataclass
class AggregationMetadata:
    """Aggregation configuration for tiled feature views.

    ``aggregation_secondary_keys`` was promoted from a tiling-time-only
    detail to authoritative metadata so the applied-state recovery path
    can rehydrate it without re-deriving from the synthesized
    ``_SECONDARY_KEY_ARRAY`` aggregation specs (which is lossy on the
    ordering boundary and forced an UPDATE_FV on round-trip). See plan
    section A2.

    Non-tiled BFVs that only carry ``aggregation_secondary_keys`` have
    ``feature_granularity`` and ``features`` set to None. They still serialize
    both keys (as null and []) so older clients can read the row, and a null
    ``feature_granularity`` marks the row as passthrough on read.
    """

    feature_granularity: str | None = None
    features: list[AggregationSpec] | None = None
    feature_aggregation_method: str | None = None
    aggregation_secondary_keys: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        # Always emit keys so older from_dict can parse SK-only rows.
        d: dict[str, Any] = {
            "feature_granularity": self.feature_granularity,
            "features": [f.to_dict() for f in (self.features or [])],
        }
        if self.feature_aggregation_method is not None:
            d["feature_aggregation_method"] = self.feature_aggregation_method
        if self.aggregation_secondary_keys is not None:
            d["aggregation_secondary_keys"] = list(self.aggregation_secondary_keys)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AggregationMetadata:
        """Create from dictionary."""
        raw_secondary_keys = data.get("aggregation_secondary_keys")
        raw_features = data.get("features")
        return cls(
            feature_granularity=data.get("feature_granularity"),
            features=[AggregationSpec.from_dict(f) for f in raw_features] if raw_features is not None else None,
            feature_aggregation_method=data.get("feature_aggregation_method"),
            aggregation_secondary_keys=list(raw_secondary_keys) if raw_secondary_keys is not None else None,
        )


# Allowed values for ``StreamingMetadata.backfill_state``.
# ``RUNNING`` is written client-side at registration after task graph DDL succeeds.
# ``COMPLETED``/``FAILED`` are written server-side by the finalizer task body.
BACKFILL_STATE_RUNNING = "RUNNING"
BACKFILL_STATE_COMPLETED = "COMPLETED"
BACKFILL_STATE_FAILED = "FAILED"
_VALID_BACKFILL_STATES = frozenset({BACKFILL_STATE_RUNNING, BACKFILL_STATE_COMPLETED, BACKFILL_STATE_FAILED})


@dataclass
class StreamingMetadata:
    """Streaming configuration metadata for streaming feature views.

    Stored in the metadata table (not the tag) to avoid 256-char tag limit.
    """

    stream_source_name: str
    transformation_fn_name: str
    transformation_fn_source: str | None = None  # Full source code of the UDF
    backfill_start_time: str | None = None  # ISO format, or None if no filter
    backfill_root_task_name: str | None = None  # Root task of the backfill task graph
    backfill_finalize_task_name: str | None = None  # Finalizer task of the backfill task graph
    backfill_proc_name: str | None = None  # Stored procedure that the root task CALLs
    backfill_udtf_name: str | None = None  # Per-FV permanent UDTF the proc invokes
    backfill_udtf_signature: str | None = None  # Argument-type signature for DROP FUNCTION
    # ``RUNNING`` while the backfill task graph is in flight, ``COMPLETED`` /
    # ``FAILED`` once the finalizer has observed terminal state. ``None`` for
    # streaming FVs registered before this field existed.
    backfill_state: str | None = None
    # Pre-expansion FQN of the operator-supplied backfill table (e.g.
    # ``MY_DB.MY_SCH.HISTORICAL_TXNS``). Captured at register time so the
    # round-trip can restore ``StreamConfig.backfill_table`` losslessly
    # (Plan section A3). ``None`` for streaming FVs registered before
    # this field existed and for callers that supplied an inline
    # ``backfill_df`` rather than a table reference.
    backfill_table: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        d: dict[str, Any] = {
            "stream_source_name": self.stream_source_name,
            "transformation_fn_name": self.transformation_fn_name,
        }
        if self.transformation_fn_source is not None:
            d["transformation_fn_source"] = self.transformation_fn_source
        if self.backfill_start_time is not None:
            d["backfill_start_time"] = self.backfill_start_time
        if self.backfill_root_task_name is not None:
            d["backfill_root_task_name"] = self.backfill_root_task_name
        if self.backfill_finalize_task_name is not None:
            d["backfill_finalize_task_name"] = self.backfill_finalize_task_name
        if self.backfill_proc_name is not None:
            d["backfill_proc_name"] = self.backfill_proc_name
        if self.backfill_udtf_name is not None:
            d["backfill_udtf_name"] = self.backfill_udtf_name
        if self.backfill_udtf_signature is not None:
            d["backfill_udtf_signature"] = self.backfill_udtf_signature
        if self.backfill_state is not None:
            d["backfill_state"] = self.backfill_state
        if self.backfill_table is not None:
            d["backfill_table"] = self.backfill_table
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StreamingMetadata:
        """Create from dictionary.

        Unknown keys (e.g. legacy ``backfill_query_id`` from rows written by
        earlier versions) are silently ignored. Unrecognized ``backfill_state``
        values are dropped to ``None`` rather than crashing forward-loading.

        Args:
            data: JSON-decoded streaming metadata blob.

        Returns:
            ``StreamingMetadata`` instance.
        """
        raw_backfill_state = data.get("backfill_state")
        if raw_backfill_state is not None and raw_backfill_state not in _VALID_BACKFILL_STATES:
            raw_backfill_state = None
        return cls(
            stream_source_name=data["stream_source_name"],
            transformation_fn_name=data["transformation_fn_name"],
            transformation_fn_source=data.get("transformation_fn_source"),
            backfill_start_time=data.get("backfill_start_time"),
            backfill_root_task_name=data.get("backfill_root_task_name"),
            backfill_finalize_task_name=data.get("backfill_finalize_task_name"),
            backfill_proc_name=data.get("backfill_proc_name"),
            backfill_udtf_name=data.get("backfill_udtf_name"),
            backfill_udtf_signature=data.get("backfill_udtf_signature"),
            backfill_state=raw_backfill_state,
            backfill_table=data.get("backfill_table"),
        )


@dataclass(frozen=True)
class AppendOnlyMetadata:
    """Append-only configuration for append-only feature views.

    Stored in the metadata table (not the tag) to avoid the 256-char tag limit.
    """

    backup_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        if self.backup_source is None:
            return {}
        return {"backup_source": self.backup_source}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppendOnlyMetadata:
        """Create from dictionary."""
        return cls(backup_source=data.get("backup_source"))


@dataclass
class FvSourceRef:
    """One source FV reference for any consumer that lists source FVs.

    Originally named ``FeatureGroupSourceRef`` and used only by
    :class:`FeatureGroup`; the realtime feature view (RTFV) authoring path
    reuses the same shape for its persisted ``sources`` list. The shape is
    deliberately consumer-agnostic — only ``(fv_name, fv_version)`` plus the
    optional slice/alias projection — so the same JSON shape round-trips
    through every consumer's metadata column.

    Captures everything :meth:`FeatureStore.get_feature_group` and
    :meth:`FeatureStore.get_feature_view` (for RTFVs) need to reconstruct
    the original feature item:

    - ``fv_name`` / ``fv_version``: identity of the upstream FeatureView.
    - ``slice_columns``: ``None`` for a full FeatureView, or the list of
      selected feature names (in slice order) for a FeatureViewSlice.
    - ``alias``: ``None`` if no :meth:`with_name` was applied; otherwise
      the alias string (``""`` is a valid alias meaning "no prefix"). RTFV
      sources never carry an alias; the field is preserved for FG.
    """

    fv_name: str
    fv_version: str
    slice_columns: list[str] | None = None
    alias: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dict."""
        d: dict[str, Any] = {"fv_name": self.fv_name, "fv_version": self.fv_version}
        if self.slice_columns is not None:
            d["slice_columns"] = list(self.slice_columns)
        if self.alias is not None:
            d["alias"] = self.alias
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FvSourceRef:
        """Build from a dict produced by :meth:`to_dict`."""
        return cls(
            fv_name=data["fv_name"],
            fv_version=data["fv_version"],
            slice_columns=list(data["slice_columns"]) if "slice_columns" in data else None,
            alias=data.get("alias"),
        )


# Backward-compatibility alias. Internal name was ``FeatureGroupSourceRef``
# before RTFV reuse generalized it; existing callers (FG path, tests) keep
# working with no rename ripple.
FeatureGroupSourceRef = FvSourceRef


@dataclass
class RealtimeConfigMetadata:
    """Persisted configuration for a realtime feature view (RTFV).

    Holds everything ``FeatureStore.get_feature_view`` needs to reconstruct
    an equivalent :class:`RealtimeConfig` without re-parsing the OFT spec
    JSON. Keyed by ``(FEATURE_VIEW, name, version)`` in the metadata table,
    same shape as :class:`FeatureGroupMetadata`.

    Attributes:
        name: Resolved (case-canonical) RTFV name.
        version: RTFV version (case-preserved).
        desc: User-supplied description.
        compute_fn_name: ``__name__`` of the ``compute_fn`` callable.
        compute_fn_source: Plain-text source of the ``compute_fn``.
        sources: Upstream FV references in source order (excluding the
            optional :class:`RequestSource`, which is persisted separately
            via ``request_schema_json``).
        request_schema_json: JSON-encoded :class:`StructType` for the
            :class:`RequestSource`. Stored as JSON rather than a structured
            list so the round trip preserves Snowpark type metadata exactly.
            ``None`` when the RTFV was registered without a RequestSource.
        output_schema_json: JSON-encoded :class:`StructType` for the
            realtime output schema.
        output_columns: Resolved output column names in source-emission
            order. Captured at registration time so listing / read APIs
            don't have to re-derive them.
        entity_names: Resolved (case-canonical) names of the RTFV's
            declared entities, in declaration order and de-duplicated.
            Captured at registration time so ``list_feature_views`` can
            render the RTFV row without re-fetching each upstream FV.
    """

    name: str
    version: str
    desc: str
    compute_fn_name: str
    compute_fn_source: str
    sources: list[FvSourceRef]
    request_schema_json: str | None
    output_schema_json: str
    output_columns: list[str]
    entity_names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dict."""
        return {
            "name": self.name,
            "version": self.version,
            "desc": self.desc,
            "compute_fn_name": self.compute_fn_name,
            "compute_fn_source": self.compute_fn_source,
            "sources": [s.to_dict() for s in self.sources],
            "request_schema_json": self.request_schema_json,
            "output_schema_json": self.output_schema_json,
            "output_columns": list(self.output_columns),
            "entity_names": list(self.entity_names),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RealtimeConfigMetadata:
        """Build from a dict produced by :meth:`to_dict`."""
        return cls(
            name=data["name"],
            version=data["version"],
            desc=data.get("desc", ""),
            compute_fn_name=data["compute_fn_name"],
            compute_fn_source=data["compute_fn_source"],
            sources=[FvSourceRef.from_dict(s) for s in data.get("sources", [])],
            request_schema_json=data.get("request_schema_json"),
            output_schema_json=data["output_schema_json"],
            output_columns=list(data.get("output_columns") or []),
            entity_names=list(data.get("entity_names") or []),
        )


@dataclass
class FvSourceRefsMetadata:
    """Authored source-ref list for a registered FeatureView.

    Each entry in :attr:`sources` is a JSON-friendly dict carrying the
    fields a caller may set on a source binding (typically ``name``,
    ``source_type``, and optional ``table`` / ``query`` / ``columns`` /
    ``source_database`` / ``source_schema``). No schema is enforced —
    the dataclass is a pass-through so additional fields ride through
    the metadata round-trip unchanged.
    """

    sources: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dict."""
        # Defensive copy so callers can mutate the returned dict without
        # touching the underlying ``sources`` list.
        return {"sources": [dict(s) for s in self.sources]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FvSourceRefsMetadata:
        """Build from a dict produced by :meth:`to_dict`."""
        raw_sources = data.get("sources") or []
        return cls(sources=[dict(s) for s in raw_sources])


@dataclass
class FeatureGroupMetadata:
    """Persisted configuration for a registered :class:`FeatureGroup`, keyed by ``(name, version)``.

    ``output_columns`` is captured at register time and persisted so
    ``list_feature_groups`` does not have to rehydrate source FVs; ``Optional``
    so legacy rows written before the field existed decode as ``None``.
    """

    name: str
    version: str
    desc: str
    auto_prefix: bool
    sources: list[FeatureGroupSourceRef]
    output_columns: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dict."""
        d: dict[str, Any] = {
            "name": self.name,
            "version": self.version,
            "desc": self.desc,
            "auto_prefix": self.auto_prefix,
            "sources": [s.to_dict() for s in self.sources],
        }
        if self.output_columns is not None:
            d["output_columns"] = list(self.output_columns)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureGroupMetadata:
        """Build from a dict produced by :meth:`to_dict`."""
        raw_output_columns = data.get("output_columns")
        return cls(
            name=data["name"],
            version=data["version"],
            desc=data.get("desc", ""),
            auto_prefix=bool(data["auto_prefix"]),
            sources=[FeatureGroupSourceRef.from_dict(s) for s in data.get("sources", [])],
            output_columns=list(raw_output_columns) if raw_output_columns is not None else None,
        )


class FeatureStoreMetadataManager:
    """Manages the internal metadata table for Feature Store objects.

    This class encapsulates all operations on the _FEATURE_STORE_METADATA table,
    providing typed APIs for reading and writing different types of metadata.

    The metadata table schema:
        - OBJECT_TYPE: Type of object (e.g., 'FEATURE_VIEW')
        - OBJECT_NAME: Name of the object
        - VERSION: Version of the object (nullable for non-versioned objects)
        - METADATA_TYPE: Type of metadata (e.g., 'FEATURE_SPECS', 'FEATURE_DESCS')
        - METADATA: VARIANT column containing the actual metadata as JSON
        - CREATED_AT: Timestamp when the entry was created
        - UPDATED_AT: Timestamp when the entry was last updated
    """

    def __init__(
        self,
        session: Session,
        database: SqlIdentifier,
        schema: SqlIdentifier,
        fs_object_tag_path: str,
        telemetry_stmp: dict[str, Any],
    ) -> None:
        """Initialize the metadata manager.

        Args:
            session: Snowpark session.
            database: Database containing the feature store.
            schema: Feature store schema.
            fs_object_tag_path: Fully qualified path to the feature store object tag.
            telemetry_stmp: Telemetry statement parameters.
        """
        self._session = session
        self._database = database
        self._schema = schema
        schema_path = f"{database}.{schema}"
        self._fs_object_tag_path = fs_object_tag_path
        self._table_path = f"{schema_path}.{_METADATA_TABLE_NAME}"
        self._telemetry_stmp = telemetry_stmp
        self._table_exists: bool | None = None

    def ensure_table_exists(self) -> None:
        """Create the metadata table if it doesn't exist.

        This method is idempotent and safe to call multiple times.
        The table is tagged as a feature store object and has a description
        indicating it's for internal use only.
        """
        if self._table_exists:
            return

        # Create the table
        self._session.sql(
            f"""
            CREATE TABLE IF NOT EXISTS {self._table_path} (
                OBJECT_TYPE VARCHAR(50) NOT NULL,
                OBJECT_NAME VARCHAR(256) NOT NULL,
                VERSION VARCHAR(128) NOT NULL,
                METADATA_TYPE VARCHAR(50) NOT NULL,
                METADATA VARIANT NOT NULL,
                CREATED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
                UPDATED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
                PRIMARY KEY (OBJECT_TYPE, OBJECT_NAME, VERSION, METADATA_TYPE)
            )
            COMMENT = '{_METADATA_TABLE_COMMENT}'
            """
        ).collect(statement_params=self._telemetry_stmp)

        # Add feature store object tag to identify this as an internal FS object
        # Import here to avoid circular dependency
        import snowflake.ml.version as snowml_version
        from snowflake.ml.feature_store.feature_store import (
            _FeatureStoreObjInfo,
            _FeatureStoreObjTypes,
        )

        obj_info = _FeatureStoreObjInfo(_FeatureStoreObjTypes.INTERNAL_METADATA_TABLE, snowml_version.VERSION)
        self._session.sql(
            f"""
            ALTER TABLE {self._table_path}
            SET TAG {self._fs_object_tag_path} = '{obj_info.to_json()}'
            """
        ).collect(statement_params=self._telemetry_stmp)

        self._table_exists = True

    # =========================================================================
    # Feature Specs
    # =========================================================================

    def save_feature_specs(
        self,
        fv_name: str,
        version: str,
        metadata: AggregationMetadata,
    ) -> None:
        """Save feature specifications for a tiled feature view.

        Args:
            fv_name: Feature view name.
            version: Feature view version.
            metadata: Aggregation metadata to save.
        """
        self.ensure_table_exists()
        self._upsert_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.FEATURE_SPECS,
            metadata=metadata.to_dict(),
        )

    def get_feature_specs(
        self,
        fv_name: str,
        version: str,
    ) -> AggregationMetadata | None:
        """Get feature specifications for a tiled feature view.

        Args:
            fv_name: Feature view name.
            version: Feature view version.

        Returns:
            AggregationMetadata if found, None otherwise.
        """
        data = self._get_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.FEATURE_SPECS,
        )
        if data is None:
            return None
        return AggregationMetadata.from_dict(data)

    # =========================================================================
    # Feature Descriptions
    # =========================================================================

    def save_feature_descs(
        self,
        fv_name: str,
        version: str,
        descs: dict[str, str],
    ) -> None:
        """Save feature descriptions for a tiled feature view.

        Args:
            fv_name: Feature view name.
            version: Feature view version.
            descs: Dictionary mapping output column names to descriptions.
        """
        if not descs:
            return  # Don't save empty descriptions

        self.ensure_table_exists()
        self._upsert_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.FEATURE_DESCS,
            metadata=descs,
        )

    def save_feature_view_metadata(
        self,
        fv_name: str,
        version: str,
        specs: AggregationMetadata,
        descs: dict[str, str] | None = None,
        fv_metadata_config: FeatureViewMetadataConfig | None = None,
    ) -> None:
        """Save all metadata for a tiled feature view atomically.

        This method saves feature specs, descriptions, and general FV metadata
        in a single INSERT statement for atomicity during creation.

        Args:
            fv_name: Feature view name.
            version: Feature view version.
            specs: Aggregation metadata (required).
            descs: Optional dictionary of feature descriptions.
            fv_metadata_config: Optional general-purpose FV metadata (e.g. authoring version).
        """
        self.ensure_table_exists()

        normalized_name = fv_name.strip('"')
        specs_json = _sanitize_json_for_dollar_quoting(json.dumps(specs.to_dict()))

        # Build SELECT statements for atomic insert (PARSE_JSON can't be used in VALUES)
        row_prefix = (
            f"SELECT '{MetadataObjectType.FEATURE_VIEW.value}', "
            f"{sql_literal.string_literal(normalized_name)}, {sql_literal.string_literal(version)}"
        )
        selects = [f"{row_prefix}, '{MetadataType.FEATURE_SPECS.value}', PARSE_JSON($${specs_json}$$)"]

        if descs:
            descs_json = _sanitize_json_for_dollar_quoting(json.dumps(descs))
            selects.append(f"{row_prefix}, '{MetadataType.FEATURE_DESCS.value}', PARSE_JSON($${descs_json}$$)")

        if fv_metadata_config is not None:
            config_json = _sanitize_json_for_dollar_quoting(json.dumps(fv_metadata_config.to_dict()))
            selects.append(f"{row_prefix}, '{MetadataType.FEATURE_VIEW_METADATA.value}', PARSE_JSON($${config_json}$$)")

        union_query = " UNION ALL ".join(selects)

        self._session.sql(
            f"""
            INSERT INTO {self._table_path}
            (OBJECT_TYPE, OBJECT_NAME, VERSION, METADATA_TYPE, METADATA)
            {union_query}
            """
        ).collect(statement_params=self._telemetry_stmp)

    def get_feature_descs(
        self,
        fv_name: str,
        version: str,
    ) -> dict[str, str] | None:
        """Get feature descriptions for a tiled feature view.

        Args:
            fv_name: Feature view name.
            version: Feature view version.

        Returns:
            Dictionary of feature descriptions if found, None otherwise.
        """
        data = self._get_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.FEATURE_DESCS,
        )
        return data

    # =========================================================================
    # Feature View Metadata Config
    # =========================================================================

    def get_feature_view_metadata_config(
        self,
        fv_name: str,
        version: str,
    ) -> FeatureViewMetadataConfig | None:
        """Get general-purpose metadata for a feature view.

        Args:
            fv_name: Feature view name.
            version: Feature view version.

        Returns:
            FeatureViewMetadataConfig if found, None otherwise.
        """
        data = self._get_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.FEATURE_VIEW_METADATA,
        )
        if data is None:
            return None
        return FeatureViewMetadataConfig.from_dict(data)

    # =========================================================================
    # Rollup Config
    # =========================================================================

    def save_rollup_metadata(
        self,
        fv_name: str,
        version: str,
        metadata: dict[str, Any],
    ) -> None:
        """Save rollup configuration metadata for a rollup feature view.

        This stores parent tile table, join keys, mapping query, and optional
        mapping_valid_from_col / mapping_valid_to_col needed for PIT-correct ASOF JOIN
        at training time.

        Args:
            fv_name: Feature view name.
            version: Feature view version.
            metadata: Dictionary from RollupMetadata.to_dict().
        """
        self.ensure_table_exists()
        self._upsert_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.ROLLUP_CONFIG,
            metadata=metadata,
        )

    def get_rollup_metadata(
        self,
        fv_name: str,
        version: str,
    ) -> dict[str, Any] | None:
        """Get rollup configuration metadata for a feature view.

        Args:
            fv_name: Feature view name.
            version: Feature view version.

        Returns:
            Dictionary suitable for RollupMetadata.from_dict() if found, None otherwise.
        """
        return self._get_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.ROLLUP_CONFIG,
        )

    # =========================================================================
    # Append-Only Config
    # =========================================================================

    def save_append_only_metadata(
        self,
        fv_name: str,
        version: str,
        metadata: AppendOnlyMetadata,
    ) -> None:
        """Save append-only configuration for an append-only feature view.

        Args:
            fv_name: Feature view name.
            version: Feature view version.
            metadata: Append-only metadata to save.
        """
        self.ensure_table_exists()
        self._upsert_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.APPEND_ONLY_CONFIG,
            metadata=metadata.to_dict(),
        )

    def get_append_only_metadata(
        self,
        fv_name: str,
        version: str,
    ) -> dict[str, Any] | None:
        """Get append-only configuration for an append-only feature view.

        Args:
            fv_name: Feature view name.
            version: Feature view version.

        Returns:
            Dictionary suitable for AppendOnlyMetadata.from_dict() if found,
            None otherwise.
        """
        return self._get_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.APPEND_ONLY_CONFIG,
        )

    # =========================================================================
    # Cleanup
    # =========================================================================

    def delete_feature_view_metadata(
        self,
        fv_name: str,
        version: str,
    ) -> None:
        """Delete all metadata entries for a feature view.

        Args:
            fv_name: Feature view name.
            version: Feature view version.
        """
        # Check if table exists before trying to delete
        if not self._check_table_exists():
            return

        normalized_name = fv_name.strip('"')

        self._session.sql(
            f"""
            DELETE FROM {self._table_path}
            WHERE OBJECT_TYPE = '{MetadataObjectType.FEATURE_VIEW.value}'
            AND OBJECT_NAME = {sql_literal.string_literal(normalized_name)}
            AND VERSION = {sql_literal.string_literal(version)}
            """
        ).collect(statement_params=self._telemetry_stmp)

    # =========================================================================
    # FV Source Refs (authored source bindings for round-trip recovery)
    # =========================================================================

    def save_feature_view_source_refs(
        self,
        fv_name: str,
        version: str,
        metadata: FvSourceRefsMetadata,
    ) -> None:
        """Persist the authored source-ref list for a FeatureView.

        Args:
            fv_name: Feature view name (resolved identifier, no quoting).
            version: Feature view version (case-preserved string).
            metadata: The source refs payload to upsert.
        """
        self.ensure_table_exists()
        self._upsert_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.FV_SOURCE_REFS,
            metadata=metadata.to_dict(),
        )

    def get_feature_view_source_refs(
        self,
        fv_name: str,
        version: str,
    ) -> FvSourceRefsMetadata | None:
        """Read the authored source-ref list for a FeatureView.

        Args:
            fv_name: Feature view name (resolved identifier, no quoting).
            version: Feature view version (case-preserved string).

        Returns:
            ``FvSourceRefsMetadata`` if a row exists, otherwise ``None``
            (no row was written for this FV).
        """
        data = self._get_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.FV_SOURCE_REFS,
        )
        if data is None:
            return None
        return FvSourceRefsMetadata.from_dict(data)

    # =========================================================================
    # Streaming Feature View Metadata
    # =========================================================================

    def save_streaming_metadata(
        self,
        fv_name: str,
        version: str,
        metadata: StreamingMetadata,
    ) -> bool:
        """Save streaming metadata for a streaming feature view.

        Written only while the metadata's stream source exists, in the same statement, so a
        concurrent ``delete_stream_source`` and this write cannot both succeed.

        Args:
            fv_name: Feature view name.
            version: Feature view version.
            metadata: Streaming metadata to save.

        Returns:
            True if the row was written; False if the stream source does not exist.
        """
        self.ensure_table_exists()
        return self._upsert_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.STREAM_CONFIG,
            metadata=metadata.to_dict(),
            require_stream_source=metadata.stream_source_name,
        )

    def get_streaming_metadata(
        self,
        fv_name: str,
        version: str,
    ) -> StreamingMetadata | None:
        """Get streaming metadata for a streaming feature view.

        Args:
            fv_name: Feature view name.
            version: Feature view version.

        Returns:
            StreamingMetadata if found, None otherwise.
        """
        data = self._get_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=fv_name,
            version=version,
            metadata_type=MetadataType.STREAM_CONFIG,
        )
        if data is None:
            return None
        return StreamingMetadata.from_dict(data)

    def render_backfill_state_update_sql(
        self,
        *,
        fv_name: str,
        version: str,
        new_state_sql_expr: str,
    ) -> str:
        """Render the ``UPDATE`` that sets ``backfill_state`` in a feature view's STREAM_CONFIG row.

        Returned, not run: registration embeds it in the backfill finalizer task, which runs it
        server-side. ``OBJECT_INSERT`` replaces only that key, so it can't overwrite a concurrent
        write to the others.

        Args:
            fv_name: Feature view name as stored in ``OBJECT_NAME``, without surrounding quotes. It is
                matched as given, so a name in double quotes matches no row.
            version: Feature view version as stored in ``VERSION``.
            new_state_sql_expr: SQL expression for the new state, inserted as-is, without escaping.

        Returns:
            The ``UPDATE`` statement, without a trailing semicolon.
        """
        return (
            f"UPDATE {self._table_path}\n"
            f"  SET METADATA = OBJECT_INSERT(METADATA, 'backfill_state', {new_state_sql_expr}, TRUE),\n"
            f"      UPDATED_AT = CURRENT_TIMESTAMP()\n"
            f"  WHERE OBJECT_TYPE = '{MetadataObjectType.FEATURE_VIEW.value}'\n"
            f"    AND OBJECT_NAME = {sql_literal.string_literal(fv_name)}\n"
            f"    AND VERSION = {sql_literal.string_literal(version)}\n"
            f"    AND METADATA_TYPE = '{MetadataType.STREAM_CONFIG.value}'"
        )

    # =========================================================================
    # Feature Group Metadata
    # =========================================================================

    def save_feature_group_metadata(self, metadata: FeatureGroupMetadata) -> None:
        """Persist :class:`FeatureGroupMetadata` for a registered FeatureGroup.

        Args:
            metadata: The metadata to upsert.
        """
        self.ensure_table_exists()
        self._upsert_metadata(
            object_type=MetadataObjectType.FEATURE_GROUP,
            object_name=metadata.name,
            version=metadata.version,
            metadata_type=MetadataType.FEATURE_GROUP_CONFIG,
            metadata=metadata.to_dict(),
        )

    def get_feature_group_metadata(self, name: str, version: str) -> FeatureGroupMetadata | None:
        """Read :class:`FeatureGroupMetadata` for a registered FeatureGroup.

        Args:
            name: FeatureGroup name (resolved identifier, no quoting).
            version: FeatureGroup version (case-preserved string).

        Returns:
            The metadata, or ``None`` if no row exists.
        """
        data = self._get_metadata(
            object_type=MetadataObjectType.FEATURE_GROUP,
            object_name=name,
            version=version,
            metadata_type=MetadataType.FEATURE_GROUP_CONFIG,
        )
        if data is None:
            return None
        return FeatureGroupMetadata.from_dict(data)

    def list_feature_group_metadata(self) -> list[FeatureGroupMetadata]:
        """Return every persisted :class:`FeatureGroupMetadata` row.

        Used by :meth:`FeatureStore.list_feature_groups` to surface the
        ``version`` column without N+1 metadata fetches.

        Returns:
            All FG metadata rows in unspecified order; empty list when the
            metadata table doesn't exist or holds no FG rows.
        """
        if not self._check_table_exists():
            return []

        result = self._session.sql(
            f"""
            SELECT METADATA
            FROM {self._table_path}
            WHERE OBJECT_TYPE = '{MetadataObjectType.FEATURE_GROUP.value}'
            AND METADATA_TYPE = '{MetadataType.FEATURE_GROUP_CONFIG.value}'
            """
        ).collect(statement_params=self._telemetry_stmp)

        out: list[FeatureGroupMetadata] = []
        for row in result:
            metadata_value = row["METADATA"]
            if isinstance(metadata_value, str):
                data = json.loads(metadata_value)
            else:
                data = dict(metadata_value)
            out.append(FeatureGroupMetadata.from_dict(data))
        return out

    def delete_feature_group_metadata(self, name: str, version: str) -> None:
        """Delete the metadata row for a FeatureGroup ``(name, version)``, if present.

        Args:
            name: FeatureGroup name (resolved identifier, no quoting).
            version: FeatureGroup version (case-preserved string).
        """
        if not self._check_table_exists():
            return

        normalized_name = name.strip('"')
        self._session.sql(
            f"""
            DELETE FROM {self._table_path}
            WHERE OBJECT_TYPE = '{MetadataObjectType.FEATURE_GROUP.value}'
            AND OBJECT_NAME = {sql_literal.string_literal(normalized_name)}
            AND VERSION = {sql_literal.string_literal(version)}
            AND METADATA_TYPE = '{MetadataType.FEATURE_GROUP_CONFIG.value}'
            """
        ).collect(statement_params=self._telemetry_stmp)

    # =========================================================================
    # Realtime Feature View Configuration
    # =========================================================================

    def save_realtime_config(self, metadata: RealtimeConfigMetadata) -> None:
        """Persist a :class:`RealtimeConfigMetadata` row for a registered RTFV.

        Keyed by ``(FEATURE_VIEW, name, version)`` — RTFV metadata coexists
        alongside other FV metadata types (specs/descs/rollup/stream) under
        the same primary key.

        Args:
            metadata: The metadata to upsert.
        """
        self.ensure_table_exists()
        self._upsert_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=metadata.name,
            version=metadata.version,
            metadata_type=MetadataType.REALTIME_CONFIG,
            metadata=metadata.to_dict(),
        )

    def get_realtime_config(self, name: str, version: str) -> RealtimeConfigMetadata | None:
        """Read :class:`RealtimeConfigMetadata` for an RTFV ``(name, version)``.

        Args:
            name: RTFV name (resolved identifier, no quoting).
            version: RTFV version (case-preserved string).

        Returns:
            The metadata, or ``None`` if no row exists.
        """
        data = self._get_metadata(
            object_type=MetadataObjectType.FEATURE_VIEW,
            object_name=name,
            version=version,
            metadata_type=MetadataType.REALTIME_CONFIG,
        )
        if data is None:
            return None
        return RealtimeConfigMetadata.from_dict(data)

    def list_realtime_config_metadata(self) -> list[RealtimeConfigMetadata]:
        """Return every persisted :class:`RealtimeConfigMetadata` row.

        Used by :meth:`FeatureStore.list_feature_views` to enumerate RTFV
        rows without per-row metadata fetches. The OFT backing the RTFV is
        listed separately so transient OFT drops surface as ``owner=None``
        in the returned listing (same shape as FG).

        Returns:
            All RTFV metadata rows in unspecified order; empty list when
            the metadata table doesn't exist or holds no RTFV rows.
        """
        if not self._check_table_exists():
            return []

        result = self._session.sql(
            f"""
            SELECT METADATA
            FROM {self._table_path}
            WHERE OBJECT_TYPE = '{MetadataObjectType.FEATURE_VIEW.value}'
            AND METADATA_TYPE = '{MetadataType.REALTIME_CONFIG.value}'
            """
        ).collect(statement_params=self._telemetry_stmp)

        out: list[RealtimeConfigMetadata] = []
        for row in result:
            metadata_value = row["METADATA"]
            if isinstance(metadata_value, str):
                data = json.loads(metadata_value)
            else:
                data = dict(metadata_value)
            out.append(RealtimeConfigMetadata.from_dict(data))
        return out

    def delete_realtime_config(self, name: str, version: str) -> None:
        """Delete the :class:`RealtimeConfigMetadata` row for an RTFV ``(name, version)``.

        No-op when the metadata table is missing or the row isn't there.

        Args:
            name: RTFV name (resolved identifier, no quoting).
            version: RTFV version (case-preserved string).
        """
        if not self._check_table_exists():
            return

        normalized_name = name.strip('"')
        self._session.sql(
            f"""
            DELETE FROM {self._table_path}
            WHERE OBJECT_TYPE = '{MetadataObjectType.FEATURE_VIEW.value}'
            AND OBJECT_NAME = {sql_literal.string_literal(normalized_name)}
            AND VERSION = {sql_literal.string_literal(version)}
            AND METADATA_TYPE = '{MetadataType.REALTIME_CONFIG.value}'
            """
        ).collect(statement_params=self._telemetry_stmp)

    # =========================================================================
    # Stream Source
    # =========================================================================

    def save_stream_source(self, name: str, metadata: dict[str, Any]) -> None:
        """Save a stream source configuration.

        Args:
            name: Stream source name (resolved identifier).
            metadata: Dictionary containing schema, desc, owner, and ref_count.
        """
        self.ensure_table_exists()
        self._upsert_metadata(
            object_type=MetadataObjectType.STREAM_SOURCE,
            object_name=name,
            version="",
            metadata_type=MetadataType.STREAM_SOURCE_CONFIG,
            metadata=metadata,
        )

    def get_stream_source_metadata(self, name: str) -> dict[str, Any] | None:
        """Get a stream source configuration by name.

        Args:
            name: Stream source name (resolved identifier).

        Returns:
            Metadata dictionary if found, None otherwise.
        """
        return self._get_metadata(
            object_type=MetadataObjectType.STREAM_SOURCE,
            object_name=name,
            version="",
            metadata_type=MetadataType.STREAM_SOURCE_CONFIG,
        )

    def list_stream_source_metadata(self) -> list[dict[str, Any]]:
        """List all stream source configurations.

        Returns:
            List of metadata dictionaries for all registered stream sources.
        """
        if not self._check_table_exists():
            return []

        result = self._session.sql(
            f"""
            SELECT METADATA
            FROM {self._table_path}
            WHERE OBJECT_TYPE = '{MetadataObjectType.STREAM_SOURCE.value}'
            AND METADATA_TYPE = '{MetadataType.STREAM_SOURCE_CONFIG.value}'
            ORDER BY OBJECT_NAME
            """
        ).collect(statement_params=self._telemetry_stmp)

        sources = []
        for row in result:
            metadata_value = row["METADATA"]
            if isinstance(metadata_value, str):
                sources.append(json.loads(metadata_value))
            else:
                sources.append(dict(metadata_value))
        return sources

    def list_stream_sources_dataframe(self) -> DataFrame:
        """Build a DataFrame listing every stream source, ordered by name.

        The query runs only when the DataFrame is evaluated. Call only after
        the metadata table is known to exist. To fetch each source's full
        metadata at once, as dictionaries, use ``list_stream_source_metadata``.

        Returns:
            DataFrame with columns NAME, SCHEMA, DESC and OWNER.
        """
        return self._session.sql(
            f"""
            SELECT
                METADATA:name::VARCHAR AS "NAME",
                METADATA:schema::VARCHAR AS "SCHEMA",
                METADATA:desc::VARCHAR AS "DESC",
                METADATA:owner::VARCHAR AS "OWNER"
            FROM {self._table_path}
            WHERE OBJECT_TYPE = '{MetadataObjectType.STREAM_SOURCE.value}'
            AND METADATA_TYPE = '{MetadataType.STREAM_SOURCE_CONFIG.value}'
            ORDER BY "NAME"
            """
        )

    def delete_stream_source_metadata(self, name: str) -> bool:
        """Delete a stream source configuration if no streaming feature view references it.

        The reference check and the delete are one statement, which waits on a concurrent
        STREAM_CONFIG write and then sees its outcome, so the two cannot both succeed.

        Args:
            name: Stream source name (resolved identifier).

        Returns:
            True if the row was deleted; False if it was absent or still referenced.
        """
        if not self._check_table_exists():
            return False

        normalized_name = name.strip('"')

        result = self._session.sql(
            f"""
            DELETE FROM {self._table_path}
            WHERE OBJECT_TYPE = '{MetadataObjectType.STREAM_SOURCE.value}'
            AND OBJECT_NAME = {sql_literal.string_literal(normalized_name)}
            AND NOT EXISTS ({self._stream_source_refs_sql("1", normalized_name)})
            """
        ).collect(statement_params=self._telemetry_stmp)
        return int(result[0]["number of rows deleted"]) > 0

    def list_stream_source_references(self, name: str) -> list[tuple[str, str]]:
        """List the streaming feature views whose STREAM_CONFIG row names a stream source.

        Args:
            name: Stream source name (resolved identifier).

        Returns:
            ``(feature view name, version)`` pairs, sorted.
        """
        if not self._check_table_exists():
            return []
        result = self._session.sql(
            self._stream_source_refs_sql("DISTINCT r.OBJECT_NAME, r.VERSION", name.strip('"')) + " ORDER BY 1, 2"
        ).collect(statement_params=self._telemetry_stmp)
        return [(row["OBJECT_NAME"], row["VERSION"]) for row in result]

    def stream_source_exists(self, name: str) -> bool:
        """Check if a stream source exists.

        Args:
            name: Stream source name (resolved identifier).

        Returns:
            True if the stream source exists, False otherwise.
        """
        return self.get_stream_source_metadata(name) is not None

    def _stream_source_refs_sql(self, select: str, source_name: str) -> str:
        """SQL query over the STREAM_CONFIG rows that name a stream source.

        Every STREAM_CONFIG row counts, including one left by overwriting a streaming FV with a
        non-streaming one. Such a row keeps its stream source referenced until that feature
        view version is deleted.

        Args:
            select: Select list for the query, over the ``r`` alias.
            source_name: Stream source name, without surrounding quotes. Compared as a literal
                against the name stored in the STREAM_CONFIG JSON.

        Returns:
            The SQL query.
        """
        return f"""
            SELECT {select}
            FROM {self._table_path} AS r
            WHERE r.OBJECT_TYPE = '{MetadataObjectType.FEATURE_VIEW.value}'
            AND r.METADATA_TYPE = '{MetadataType.STREAM_CONFIG.value}'
            AND r.METADATA:stream_source_name::STRING = {sql_literal.string_literal(source_name)}
        """

    def _stream_source_ref_count_sql(self, source_name: str) -> str:
        """SQL query counting the distinct feature view versions that reference a stream source.

        Distinct because the table's key is not unique-enforced, so one feature view version
        can have more than one STREAM_CONFIG row.

        Args:
            source_name: Stream source name, without surrounding quotes.

        Returns:
            A scalar subquery body selecting the count.
        """
        return self._stream_source_refs_sql("COUNT(DISTINCT r.OBJECT_NAME, r.VERSION)", source_name)

    def get_stream_source_ref_count(self, name: str) -> int:
        """Get the number of streaming feature views that reference a stream source.

        Counted from the feature views' STREAM_CONFIG rows rather than read from the
        stored ``ref_count``, so concurrent registers and deletes cannot make it drift.

        Args:
            name: Stream source name (resolved identifier).

        Returns:
            Number of referencing feature views.
        """
        if not self._check_table_exists():
            return 0
        count_sql = self._stream_source_ref_count_sql(name.strip('"'))
        result = self._session.sql(f"SELECT ({count_sql}) AS CNT").collect(statement_params=self._telemetry_stmp)
        return int(result[0]["CNT"])

    def sync_stream_source_ref_count(self, name: str) -> None:
        """Set the stored ``ref_count`` to the live number of referencing feature views.

        Only older SDK clients read the stored value. It is recomputed in one statement, so it
        cannot lose updates and drifted counts are repaired. Best-effort: failures are logged,
        not raised, because by then the feature view's objects and STREAM_CONFIG rows are
        already written or deleted, and an overwrite cannot be rolled back. Call after the
        STREAM_CONFIG rows have been written or deleted.

        Args:
            name: Stream source name (resolved identifier).
        """
        try:
            if not self._check_table_exists():
                return
            normalized_name = name.strip('"')
            count_sql = self._stream_source_ref_count_sql(normalized_name)
            self._session.sql(
                f"""
                UPDATE {self._table_path}
                SET METADATA = OBJECT_INSERT(METADATA, 'ref_count', ({count_sql}), TRUE),
                    UPDATED_AT = CURRENT_TIMESTAMP()
                WHERE OBJECT_TYPE = '{MetadataObjectType.STREAM_SOURCE.value}'
                AND OBJECT_NAME = {sql_literal.string_literal(normalized_name)}
                AND METADATA_TYPE = '{MetadataType.STREAM_SOURCE_CONFIG.value}'
                """
            ).collect(statement_params=self._telemetry_stmp)
        except Exception as e:
            logger.warning(f"Failed to update stored ref_count for stream source {name}: {e}")

    def update_stream_source_desc(self, name: str, desc: str) -> None:
        """Update the description of an existing stream source.

        Args:
            name: Stream source name (resolved identifier).
            desc: New description to set.
        """
        existing = self.get_stream_source_metadata(name)
        if existing is None:
            return

        existing["desc"] = desc
        self._upsert_metadata(
            object_type=MetadataObjectType.STREAM_SOURCE,
            object_name=name,
            version="",
            metadata_type=MetadataType.STREAM_SOURCE_CONFIG,
            metadata=existing,
        )

    @property
    def table_path(self) -> str:
        """Fully qualified path to the metadata table."""
        return self._table_path

    def table_exists(self) -> bool:
        """Check if the metadata table exists."""
        return self._check_table_exists()

    # =========================================================================
    # Private helpers
    # =========================================================================

    def _check_table_exists(self) -> bool:
        """Check if the metadata table exists in the feature store schema.

        Only a positive result is cached (``_table_exists`` stays ``None`` until the table is
        seen): another client may create the table after this check, and a cached negative
        would hide its metadata for the life of this manager.

        Returns:
            True if the metadata table exists, False otherwise.
        """
        if self._table_exists:
            return True

        rows = self._session.sql(
            f"SHOW TABLES LIKE '{_METADATA_TABLE_NAME}' IN SCHEMA {self._database}.{self._schema}"
        ).collect(statement_params=self._telemetry_stmp)

        # ``_`` is a LIKE wildcard, so require an exact name match.
        if not any(row["name"] == _METADATA_TABLE_NAME for row in rows):
            return False
        self._table_exists = True
        return True

    def _upsert_metadata(
        self,
        object_type: MetadataObjectType,
        object_name: str,
        version: str,
        metadata_type: MetadataType,
        metadata: dict[str, Any],
        require_stream_source: str | None = None,
    ) -> bool:
        """Insert or update a metadata entry.

        Args:
            object_type: Type of object the entry describes.
            object_name: Object name (resolved identifier).
            version: Object version.
            metadata_type: Type of metadata stored in the entry.
            metadata: Metadata to store.
            require_stream_source: If set, write only while this stream source's row exists. The
                check and the write are one statement, which waits on a concurrent delete of that
                row and then sees its outcome.

        Returns:
            False if ``require_stream_source`` is set and nothing was written; otherwise True.
        """
        metadata_json = _sanitize_json_for_dollar_quoting(json.dumps(metadata))
        # Strip surrounding quotes if present; callers pass resolved() which handles casing.
        normalized_name = object_name.strip('"')
        guard = ""
        if require_stream_source is not None:
            guard = f"""
                WHERE EXISTS (
                    SELECT 1 FROM {self._table_path} AS s
                    WHERE s.OBJECT_TYPE = '{MetadataObjectType.STREAM_SOURCE.value}'
                    AND s.OBJECT_NAME = {sql_literal.string_literal(require_stream_source.strip('"'))}
                    AND s.METADATA_TYPE = '{MetadataType.STREAM_SOURCE_CONFIG.value}'
                )"""

        result = self._session.sql(
            f"""
            MERGE INTO {self._table_path} AS target
            USING (
                SELECT
                    '{object_type.value}' AS OBJECT_TYPE,
                    {sql_literal.string_literal(normalized_name)} AS OBJECT_NAME,
                    {sql_literal.string_literal(version)} AS VERSION,
                    '{metadata_type.value}' AS METADATA_TYPE,
                    PARSE_JSON($${metadata_json}$$) AS METADATA{guard}
            ) AS source
            ON target.OBJECT_TYPE = source.OBJECT_TYPE
            AND target.OBJECT_NAME = source.OBJECT_NAME
            AND target.VERSION = source.VERSION
            AND target.METADATA_TYPE = source.METADATA_TYPE
            WHEN MATCHED THEN UPDATE SET
                METADATA = source.METADATA,
                UPDATED_AT = CURRENT_TIMESTAMP()
            WHEN NOT MATCHED THEN INSERT (
                OBJECT_TYPE, OBJECT_NAME, VERSION, METADATA_TYPE, METADATA
            ) VALUES (
                source.OBJECT_TYPE, source.OBJECT_NAME,
                source.VERSION, source.METADATA_TYPE, source.METADATA
            )
            """
        ).collect(statement_params=self._telemetry_stmp)
        if require_stream_source is None:
            return True
        return int(result[0]["number of rows inserted"]) + int(result[0]["number of rows updated"]) > 0

    def _get_metadata(
        self,
        object_type: MetadataObjectType,
        object_name: str,
        version: str,
        metadata_type: MetadataType,
    ) -> dict[str, Any] | None:
        """Get a metadata entry."""
        # Check if table exists before querying
        if not self._check_table_exists():
            return None

        # Strip surrounding quotes if present; callers pass resolved() which handles casing.
        normalized_name = object_name.strip('"')

        # Writes append via INSERT and Snowflake does not enforce the primary
        # key, so multiple rows can share a key after a re-register. Return the
        # most recently written row so reads reflect the latest registration.
        result = self._session.sql(
            f"""
            SELECT METADATA
            FROM {self._table_path}
            WHERE OBJECT_TYPE = '{object_type.value}'
            AND OBJECT_NAME = {sql_literal.string_literal(normalized_name)}
            AND VERSION = {sql_literal.string_literal(version)}
            AND METADATA_TYPE = '{metadata_type.value}'
            ORDER BY UPDATED_AT DESC, CREATED_AT DESC
            LIMIT 1
            """
        ).collect(statement_params=self._telemetry_stmp)

        if not result:
            return None

        metadata_value = result[0]["METADATA"]
        # Handle both string and dict responses from Snowflake
        if isinstance(metadata_value, str):
            result_dict: dict[str, Any] = json.loads(metadata_value)
            return result_dict
        return dict(metadata_value)
