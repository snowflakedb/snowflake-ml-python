import json
import logging
from contextlib import contextmanager
from typing import Any, Iterator

from packaging import version

from snowflake.ml import version as snowml_version
from snowflake.ml._internal.exceptions import error_codes, exceptions
from snowflake.ml._internal.utils import query_result_checker
from snowflake.snowpark import (
    exceptions as snowpark_exceptions,
    session as snowpark_session,
)

logger = logging.getLogger(__name__)

LIVE_COMMIT_PARAMETER = "ENABLE_LIVE_VERSION_IN_SDK"
HIDDEN_LIVE_COMMIT_PARAMETER = "ENABLE_HIDDEN_LIVE_VERSION_IN_SDK"
INLINE_DEPLOYMENT_SPEC_PARAMETER = "ENABLE_INLINE_DEPLOYMENT_SPEC_FROM_CLIENT_VERSION"
SET_MODULE_FUNCTIONS_VOLATILITY_FROM_MANIFEST = "SET_MODULE_FUNCTIONS_VOLATILITY_FROM_MANIFEST"
ENABLE_MODEL_METHOD_SIGNATURE_PARAMETERS = "ENABLE_MODEL_METHOD_SIGNATURE_PARAMETERS"
ENABLE_PIP_ONLY_PACKAGING = "ENABLE_PIP_ONLY_PACKAGING"
ENABLE_LORA_ADAPTERS = "ENABLE_LORA_ADAPTERS"
ENABLE_SINGLE_OUTPUT_NATIVE_TYPE = "ENABLE_SINGLE_OUTPUT_NATIVE_TYPE"
ENABLE_BATCH_INFERENCE_PARTITION_ON_WRITE = "ENABLE_BATCH_INFERENCE_PARTITION_ON_WRITE"
ENABLE_CLIENT_MODEL_SPEC_V2_WRITE = "ENABLE_CLIENT_MODEL_SPEC_V2_WRITE"
ENABLE_MODEL_SERVICE_TABLE_FUNCTIONS = "ENABLE_MODEL_SERVICE_TABLE_FUNCTIONS"


class PlatformCapabilities:
    """Class that retrieves platform feature values for the currently running server.

    Example usage:
    ```
    pc = PlatformCapabilities.get_instance(session)
    if pc.is_inlined_deployment_spec_enabled():
        # Inline deployment spec is enabled.
        print("Inline deployment spec is enabled.")
    else:
        # Inline deployment spec is disabled.
        print("Inline deployment spec is disabled or not supported.")
    if pc.is_batch_inference_partition_on_write_enabled():
        print("Partition-on-write COPY is enabled.")
    ```
    """

    _instance: "PlatformCapabilities | None" = None
    # Used for unittesting only. This is to avoid the need to mock the session object or reaching out to Snowflake
    _mock_features: dict[str, Any] | None = None

    @classmethod
    def get_instance(cls, session: snowpark_session.Session | None = None) -> "PlatformCapabilities":
        # Used for unittesting only. In this situation, _instance is not initialized.
        if cls._mock_features is not None:
            return cls(features=cls._mock_features)
        if not cls._instance:
            cls._instance = cls(session=session)
        return cls._instance

    @classmethod
    def set_mock_features(cls, features: dict[str, Any] | None = None) -> None:
        cls._mock_features = features

    @classmethod
    def clear_mock_features(cls) -> None:
        cls._mock_features = None

    _dummy_features: dict[str, Any] = {"dummy": "dummy"}

    @classmethod
    @contextmanager
    def mock_features(cls, features: dict[str, Any] = _dummy_features) -> Iterator[None]:
        logger.debug(f"Setting mock features: {features}")
        cls.set_mock_features(features)
        try:
            yield
        finally:
            logger.debug(f"Clearing mock features: {features}")
            cls.clear_mock_features()

    def is_inlined_deployment_spec_enabled(self) -> bool:
        return self._is_version_feature_enabled(INLINE_DEPLOYMENT_SPEC_PARAMETER)

    def is_set_module_functions_volatility_from_manifest(self) -> bool:
        return self._get_bool_feature(SET_MODULE_FUNCTIONS_VOLATILITY_FROM_MANIFEST, False)

    def is_live_commit_enabled(self) -> bool:
        return self._get_bool_feature(LIVE_COMMIT_PARAMETER, False)

    def is_hidden_live_commit_enabled(self) -> bool:
        return self._get_bool_feature(HIDDEN_LIVE_COMMIT_PARAMETER, False)

    def is_model_method_signature_parameters_enabled(self) -> bool:
        return self._get_bool_feature(ENABLE_MODEL_METHOD_SIGNATURE_PARAMETERS, False)

    def is_lora_adapters_enabled(self) -> bool:
        return self._get_bool_feature(ENABLE_LORA_ADAPTERS, False)

    def is_single_output_native_type_enabled(self) -> bool:
        """Whether a single, non-OBJECT model FUNCTION output is registered with its native SQL type.

        When enabled (and supported server-side), a scalar FUNCTION method with exactly one non-OBJECT output
        is declared with that native type in the manifest and returns the value directly, instead of packing it
        into an OBJECT. Defaults to disabled when the capability is absent (older servers).

        Returns:
            True if single-output native typing is enabled for this account; otherwise False.
        """
        return self._get_bool_feature(ENABLE_SINGLE_OUTPUT_NATIVE_TYPE, False)

    def is_pip_only_packaging_enabled(self) -> bool:
        """Whether pip-only model packaging is enabled for this account.

        Defaults to enabled when ``ENABLE_PIP_ONLY_PACKAGING`` is absent from
        ``SYSTEM$ML_PLATFORM_CAPABILITIES()`` (e.g. older servers). When the
        capability is present, defaults to enabled unless explicitly set to false.

        Returns:
            True if pip-only packaging is enabled for this account; otherwise False.
        """
        return self._get_bool_feature(ENABLE_PIP_ONLY_PACKAGING, default_value=True)

    def is_batch_inference_partition_on_write_enabled(self) -> bool:
        """Whether partition-on-write COPY is on.

        Defaults to disabled when the capability is absent (older servers). Gates
        managed DataFrame / GS query ``COPY PARTITION BY``. After a successful
        client partitioned COPY, YAML includes ``input.layout: partitioned``.
        Old GS that omits the capability key also rejects unknown YAML fields.

        Returns:
            True if partition-on-write is enabled for this account.
        """
        return self._get_bool_feature(ENABLE_BATCH_INFERENCE_PARTITION_ON_WRITE, default_value=False)

    def is_model_service_table_functions_enabled(self) -> bool:
        """Whether a model's TABLE_FUNCTION methods are created as service table functions on SPCS.

        Always disabled for now, regardless of what the server reports.

        Returns:
            True if deploying a model creates its TABLE_FUNCTION methods as service table functions.
        """
        return False

    def is_client_model_spec_v2_write_enabled(self) -> bool:
        """Whether the client emits the version 2.0 model specification.

        Independent of the Global Services creation capability, which can be enabled
        while the client still writes version 1.0. Driven by
        ``ENABLE_CLIENT_MODEL_SPEC_V2_WRITE`` from ``SYSTEM$ML_PLATFORM_CAPABILITIES()``.
        Defaults to disabled when the capability is absent (older servers).

        Returns:
            True when this account should package models with the version 2.0 specification.
        """
        return self._get_bool_feature(ENABLE_CLIENT_MODEL_SPEC_V2_WRITE, default_value=False)

    @staticmethod
    def _get_features(session: snowpark_session.Session) -> dict[str, Any]:
        try:
            result = (
                query_result_checker.SqlResultValidator(
                    session=session,
                    query="SELECT SYSTEM$ML_PLATFORM_CAPABILITIES() AS FEATURES;",
                )
                .has_dimensions(expected_rows=1, expected_cols=1)
                .has_column("FEATURES")
                .validate()[0]
            )
            if "FEATURES" in result:
                capabilities_json: str = result["FEATURES"]
                try:
                    parsed_json = json.loads(capabilities_json)
                    assert isinstance(parsed_json, dict), f"Expected JSON object, got {type(parsed_json)}"
                    return parsed_json
                except json.JSONDecodeError as e:
                    message = f"""Unable to parse JSON from: "{capabilities_json}"; Error="{e}"."""
                    raise exceptions.SnowflakeMLException(
                        error_code=error_codes.INTERNAL_SNOWML_ERROR, original_exception=RuntimeError(message)
                    )
        except snowpark_exceptions.SnowparkSQLException as e:
            logger.debug(f"Failed to retrieve platform capabilities: {e}")
            # This can happen is server side is older than 9.2. That is fine.
        return {}

    def __init__(
        self, *, session: snowpark_session.Session | None = None, features: dict[str, Any] | None = None
    ) -> None:
        # This is for testing purposes only.
        if features is not None:
            self.features = features
            return
        if not session:
            session = next(iter(snowpark_session._get_active_sessions()))
            assert session, "Missing active session object"
        self.features = PlatformCapabilities._get_features(session)

    def _get_bool_feature(self, feature_name: str, default_value: bool) -> bool:
        value = self.features.get(feature_name, default_value)
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in [0, 1]:
            return value == 1
        if isinstance(value, str):
            if value.lower() in ["true", "1"]:
                return True
            elif value.lower() in ["false", "0"]:
                return False
            else:
                raise ValueError(f"Invalid boolean string: {value} for feature {feature_name}")
        raise ValueError(f"Invalid boolean feature value: {value} for feature {feature_name}")

    def _get_version_feature(self, feature_name: str) -> version.Version:
        """Get a version feature value, returning a large version number on failure or missing feature.

        Args:
            feature_name: The name of the feature to retrieve.

        Returns:
            version.Version: The parsed version, or a large version number (999.999.999) if parsing fails
            or the feature is missing.
        """
        # Large version number to use as fallback
        large_version = version.Version("999.999.999")

        value = self.features.get(feature_name)
        if value is None:
            logger.debug(f"Feature {feature_name} not found, returning large version number")
            return large_version

        try:
            # Convert to string if it's not already
            version_str = str(value)
            return version.Version(version_str)
        except (version.InvalidVersion, ValueError, TypeError) as e:
            logger.debug(
                f"Failed to parse version from feature {feature_name} with value '{value}': {e}. "
                f"Returning large version number"
            )
            return large_version

    def _is_version_feature_enabled(self, feature_name: str) -> bool:
        """Check if the current package version is greater than or equal to the version feature.

        Args:
            feature_name: The name of the version feature to compare against.

        Returns:
            bool: True if current package version >= feature version, False otherwise.
        """
        current_version = version.Version(snowml_version.VERSION)
        feature_version = self._get_version_feature(feature_name)

        result = current_version >= feature_version
        logger.debug(
            f"Version comparison for feature {feature_name}: "
            f"current={current_version}, feature={feature_version}, enabled={result}"
        )
        return result

    def _is_feature_enabled(self, feature_name: str) -> bool:
        """Check if the feature parameter value belongs to enabled values.

        Args:
            feature_name: The name of the feature to retrieve.

        Returns:
            bool: True if the value is "ENABLED" or "ENABLED_PUBLIC_PREVIEW",
                  False if the value is "DISABLED", "DISABLED_PRIVATE_PREVIEW", or not set.

        Raises:
            ValueError: If the feature value is set but not one of the recognized values.
        """
        value = self.features.get(feature_name)
        if value is None:
            logger.debug(f"Feature {feature_name} not found.")
            return False

        if isinstance(value, str):
            value_str = str(value)
            if value_str.upper() in ["ENABLED", "ENABLED_PUBLIC_PREVIEW"]:
                return True
            elif value_str.upper() in ["DISABLED", "DISABLED_PRIVATE_PREVIEW"]:
                return False
            else:
                raise ValueError(f"Invalid feature parameter value: {value} for feature {feature_name}")
        raise ValueError(f"Invalid feature parameter string value: {value} for feature {feature_name}")
