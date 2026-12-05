import enum
import json
import logging
import os
import pathlib
import tempfile
import warnings
from typing import Any, Literal, NoReturn, TypedDict, cast, overload

import yaml
from typing_extensions import NotRequired

from snowflake.ml._internal.exceptions import error_codes, exceptions
from snowflake.ml._internal.utils import formatting, identifier, sql_identifier, url
from snowflake.ml.model import model_signature, type_hints
from snowflake.ml.model._client.model_spec import (
    model_extension_spec,
    model_spec,
    model_spec_parser,
)
from snowflake.ml.model._client.ops import deployment_step, metadata_ops, param_utils
from snowflake.ml.model._client.sql import (
    model as model_sql,
    model_version as model_version_sql,
    service as service_sql,
    stage as stage_sql,
    tag as tag_sql,
)
from snowflake.ml.model._model_composer import model_composer
from snowflake.ml.model._model_composer.model_manifest import (
    model_manifest,
    model_manifest_schema,
)
from snowflake.ml.model._packager.model_env import model_env
from snowflake.ml.model._packager.model_meta import model_meta
from snowflake.ml.model._packager.model_runtime import model_runtime
from snowflake.ml.model._signatures import snowpark_handler
from snowflake.snowpark import (
    dataframe,
    exceptions as snowpark_exceptions,
    functions as F,
    row,
    session,
)
from snowflake.snowpark._internal import utils as snowpark_utils

logger = logging.getLogger(__name__)


# An enum class to represent Create Or Alter Model SQL command.
class ModelAction(enum.Enum):
    CREATE = "CREATE"
    ALTER = "ALTER"


class ServiceInfo(TypedDict):
    name: str
    status: str
    inference_endpoint: str | None
    internal_endpoint: str | None
    autocapture_enabled: NotRequired[bool]


class ModelOperator:
    INFERENCE_SERVICE_ENDPOINT_NAME = "inference"
    # Accounts on the per-account public URL policy get a URL under "snowflake.app"; the others keep
    # the original "snowflakecomputing.app". Both are live, so both have to be accepted.
    INGRESS_ENDPOINT_URL_SUFFIXES = ("snowflakecomputing.app", "snowflake.app")
    # app-service-privatelink might not contain "snowflakecomputing" in the url - using the minimum required substring
    PRIVATELINK_INGRESS_ENDPOINT_URL_SUBSTRING = "privatelink.snowflake"

    def __init__(
        self,
        session: session.Session,
        *,
        database_name: sql_identifier.SqlIdentifier,
        schema_name: sql_identifier.SqlIdentifier,
    ) -> None:
        # Ideally, we should only keep session object inside the client, however, some components other than client
        # are requiring session object like ModelComposer and SnowparkDataFrameHandler. We currently cannot refractor
        # them all but we should try to avoid use the _session object here unless no other choice.
        self._session = session
        self._stage_client = stage_sql.StageSQLClient(
            session,
            database_name=database_name,
            schema_name=schema_name,
        )
        self._model_client = model_sql.ModelSQLClient(
            session,
            database_name=database_name,
            schema_name=schema_name,
        )
        self._model_version_client = model_version_sql.ModelVersionSQLClient(
            session,
            database_name=database_name,
            schema_name=schema_name,
        )
        self._tag_client = tag_sql.ModuleTagSQLClient(
            session,
            database_name=database_name,
            schema_name=schema_name,
        )
        self._service_client = service_sql.ServiceSQLClient(
            session,
            database_name=database_name,
            schema_name=schema_name,
        )
        self._metadata_ops = metadata_ops.MetadataOperator(
            session,
            database_name=database_name,
            schema_name=schema_name,
        )

    def __eq__(self, __value: object) -> bool:
        if not isinstance(__value, ModelOperator):
            return False
        return (
            self._stage_client == __value._stage_client
            and self._model_client == __value._model_client
            and self._model_version_client == __value._model_version_client
        )

    def prepare_model_temp_stage_path(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        statement_params: dict[str, Any] | None = None,
    ) -> str:
        stage_name = sql_identifier.SqlIdentifier(
            snowpark_utils.random_name_for_temp_object(snowpark_utils.TempObjectType.STAGE)
        )
        self._stage_client.create_tmp_stage(
            database_name=database_name,
            schema_name=schema_name,
            stage_name=stage_name,
            statement_params=statement_params,
        )
        return f"@{self._stage_client.fully_qualified_object_name(database_name, schema_name, stage_name)}/model"

    def get_model_version_stage_path(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
    ) -> str:
        return (
            f"snow://model/{self._stage_client.fully_qualified_object_name(database_name, schema_name, model_name)}"
            f"/versions/{version_name}/"
        )

    def get_model_action_from_model_name_and_version(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> ModelAction:
        if self.validate_existence(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            statement_params=statement_params,
        ):
            if self.validate_existence(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                version_name=version_name,
                statement_params=statement_params,
            ):
                raise ValueError(
                    "Model "
                    f"{self._model_version_client.fully_qualified_object_name(database_name, schema_name, model_name)}"
                    f" version {version_name} already existed."
                )
            else:
                return ModelAction.ALTER
        else:
            return ModelAction.CREATE

    def create_live_version(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        self._model_version_client.create_live_version(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            statement_params=statement_params,
        )

    def add_live_version(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        self._model_version_client.add_live_version(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            statement_params=statement_params,
        )

    def add_or_create_live_version(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        model_action = self.get_model_action_from_model_name_and_version(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            statement_params=statement_params,
        )
        if model_action == ModelAction.CREATE:
            self.create_live_version(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                version_name=version_name,
                statement_params=statement_params,
            )
        elif model_action == ModelAction.ALTER:
            self.add_live_version(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                version_name=version_name,
                statement_params=statement_params,
            )
        else:
            raise AssertionError(f"The model_action is {model_action}. Expected CREATE or ALTER.")

    def commit_live_version(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        checkout_model_name: sql_identifier.SqlIdentifier,
        checkout_version_name: sql_identifier.SqlIdentifier,
        rename_model_to: sql_identifier.SqlIdentifier | None = None,
        rename_version_to: sql_identifier.SqlIdentifier | None = None,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        self._model_version_client.commit_version(
            database_name=database_name,
            schema_name=schema_name,
            model_name=checkout_model_name,
            version_name=checkout_version_name,
            rename_model_to=rename_model_to,
            rename_version_to=rename_version_to,
            statement_params=statement_params,
        )

    def create_from_stage(
        self,
        composed_model: model_composer.ModelComposer,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        stage_path = str(composed_model.stage_path)
        model_action = self.get_model_action_from_model_name_and_version(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            statement_params=statement_params,
        )
        if model_action == ModelAction.ALTER:
            self._model_version_client.add_version_from_stage(
                database_name=database_name,
                schema_name=schema_name,
                stage_path=stage_path,
                model_name=model_name,
                version_name=version_name,
                statement_params=statement_params,
            )
        elif model_action == ModelAction.CREATE:
            self._model_version_client.create_from_stage(
                database_name=database_name,
                schema_name=schema_name,
                stage_path=stage_path,
                model_name=model_name,
                version_name=version_name,
                statement_params=statement_params,
            )
        else:
            raise AssertionError(f"The model_action is {model_action}. Expected CREATE or ALTER.")

    def create_from_model_version(
        self,
        *,
        source_database_name: sql_identifier.SqlIdentifier | None,
        source_schema_name: sql_identifier.SqlIdentifier | None,
        source_model_name: sql_identifier.SqlIdentifier,
        source_version_name: sql_identifier.SqlIdentifier,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        model_exists: bool,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        if model_exists:
            return self._model_version_client.add_version_from_model_version(
                source_database_name=source_database_name,
                source_schema_name=source_schema_name,
                source_model_name=source_model_name,
                source_version_name=source_version_name,
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                version_name=version_name,
                statement_params=statement_params,
            )
        else:
            return self._model_version_client.create_from_model_version(
                source_database_name=source_database_name,
                source_schema_name=source_schema_name,
                source_model_name=source_model_name,
                source_version_name=source_version_name,
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                version_name=version_name,
                statement_params=statement_params,
            )

    def show_models_or_versions(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier | None = None,
        statement_params: dict[str, Any] | None = None,
    ) -> list[row.Row]:
        if model_name:
            return self._model_client.show_versions(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                validate_result=False,
                statement_params=statement_params,
            )
        else:
            return self._model_client.show_models(
                database_name=database_name,
                schema_name=schema_name,
                validate_result=False,
                statement_params=statement_params,
            )

    def list_models_or_versions(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier | None = None,
        statement_params: dict[str, Any] | None = None,
    ) -> list[sql_identifier.SqlIdentifier]:
        res = self.show_models_or_versions(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            statement_params=statement_params,
        )
        if model_name:
            col_name = self._model_client.MODEL_VERSION_NAME_COL_NAME
        else:
            col_name = self._model_client.MODEL_NAME_COL_NAME
        return [sql_identifier.SqlIdentifier(row[col_name], case_sensitive=True) for row in res]

    def validate_existence(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier | None = None,
        statement_params: dict[str, Any] | None = None,
    ) -> bool:
        if version_name:
            res = self._model_client.show_versions(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                version_name=version_name,
                validate_result=False,
                statement_params=statement_params,
            )
        else:
            res = self._model_client.show_models(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                validate_result=False,
                statement_params=statement_params,
            )
        return len(res) == 1

    def get_comment(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier | None = None,
        statement_params: dict[str, Any] | None = None,
    ) -> str:
        if version_name:
            res = self._model_client.show_versions(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                version_name=version_name,
                statement_params=statement_params,
            )
            col_name = self._model_client.MODEL_VERSION_COMMENT_COL_NAME
        else:
            res = self._model_client.show_models(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                statement_params=statement_params,
            )
            col_name = self._model_client.MODEL_COMMENT_COL_NAME
        return cast(str, res[0][col_name])

    def set_comment(
        self,
        *,
        comment: str,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier | None = None,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        if version_name:
            self._model_version_client.set_comment(
                comment=comment,
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                version_name=version_name,
                statement_params=statement_params,
            )
        else:
            self._model_client.set_comment(
                comment=comment,
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                statement_params=statement_params,
            )

    def set_alias(
        self,
        *,
        alias_name: sql_identifier.SqlIdentifier,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        self._model_version_client.set_alias(
            alias_name=alias_name,
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            statement_params=statement_params,
        )

    def unset_alias(
        self,
        *,
        version_or_alias_name: sql_identifier.SqlIdentifier,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        self._model_version_client.unset_alias(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_or_alias_name=version_or_alias_name,
            statement_params=statement_params,
        )

    def set_default_version(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        if not self.validate_existence(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            statement_params=statement_params,
        ):
            raise ValueError(f"You cannot set version {version_name} as default version as it does not exist.")
        self._model_version_client.set_default_version(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            statement_params=statement_params,
        )

    def get_default_version(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> sql_identifier.SqlIdentifier:
        res = self._model_client.show_models(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            statement_params=statement_params,
        )[0]
        return sql_identifier.SqlIdentifier(
            res[self._model_client.MODEL_DEFAULT_VERSION_NAME_COL_NAME], case_sensitive=True
        )

    def get_model_owner(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> sql_identifier.SqlIdentifier:
        res = self._model_client.show_models(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            statement_params=statement_params,
        )
        if len(res) != 1:
            raise ValueError(f"Model {model_name} does not exist or has been dropped.")
        return sql_identifier.SqlIdentifier(res[0][self._model_client.MODEL_OWNER_COL_NAME], case_sensitive=True)

    def get_version_by_alias(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        alias_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> sql_identifier.SqlIdentifier | None:
        res = self._model_client.show_versions(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            statement_params=statement_params,
        )
        for r in res:
            aliases_data = r[self._model_client.MODEL_VERSION_ALIASES_COL_NAME]
            if aliases_data:
                aliases_list = json.loads(aliases_data)

                # Compare using Snowflake identifier semantics for exact match
                for alias in aliases_list:
                    if sql_identifier.SqlIdentifier(alias) == alias_name:
                        return sql_identifier.SqlIdentifier(
                            r[self._model_client.MODEL_VERSION_NAME_COL_NAME], case_sensitive=True
                        )

        return None

    def get_tag_value(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        tag_database_name: sql_identifier.SqlIdentifier | None,
        tag_schema_name: sql_identifier.SqlIdentifier | None,
        tag_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> str | None:
        r = self._tag_client.get_tag_value(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            tag_database_name=tag_database_name,
            tag_schema_name=tag_schema_name,
            tag_name=tag_name,
            statement_params=statement_params,
        )
        value = r.TAG_VALUE
        if value is None:
            return value
        return str(value)

    def show_tags(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> dict[str, str]:
        tags_info = self._tag_client.get_tag_list(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            statement_params=statement_params,
        )
        res: dict[str, str] = {
            identifier.get_schema_level_object_identifier(
                sql_identifier.SqlIdentifier(r.TAG_DATABASE, case_sensitive=True),
                sql_identifier.SqlIdentifier(r.TAG_SCHEMA, case_sensitive=True),
                sql_identifier.SqlIdentifier(r.TAG_NAME, case_sensitive=True),
            ): str(r.TAG_VALUE)
            for r in tags_info
        }
        return res

    def set_tag(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        tag_database_name: sql_identifier.SqlIdentifier | None,
        tag_schema_name: sql_identifier.SqlIdentifier | None,
        tag_name: sql_identifier.SqlIdentifier,
        tag_value: str,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        self._tag_client.set_tag_on_model(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            tag_database_name=tag_database_name,
            tag_schema_name=tag_schema_name,
            tag_name=tag_name,
            tag_value=tag_value,
            statement_params=statement_params,
        )

    def unset_tag(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        tag_database_name: sql_identifier.SqlIdentifier | None,
        tag_schema_name: sql_identifier.SqlIdentifier | None,
        tag_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        self._tag_client.unset_tag_on_model(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            tag_database_name=tag_database_name,
            tag_schema_name=tag_schema_name,
            tag_name=tag_name,
            statement_params=statement_params,
        )

    def _is_privatelink_connection(self) -> bool:
        """Detect if the current session is using a privatelink connection."""
        try:
            host = self._session.connection.host
            return ModelOperator.PRIVATELINK_INGRESS_ENDPOINT_URL_SUBSTRING in host
        except AttributeError:
            return False

    def _extract_and_validate_ingress_url(self, res_row: "row.Row") -> str | None:
        """Extract and validate ingress URL from endpoint row."""
        url_value = res_row[self._service_client.MODEL_INFERENCE_SERVICE_ENDPOINT_INGRESS_URL_COL_NAME]
        if url_value is None:
            return None
        url_str = str(url_value)
        return url_str if url_str.endswith(ModelOperator.INGRESS_ENDPOINT_URL_SUFFIXES) else None

    def _extract_and_validate_privatelink_url(self, res_row: "row.Row") -> str | None:
        """Extract and validate privatelink ingress URL from endpoint row."""
        # Check if the privatelink_ingress_url column exists
        col_name = self._service_client.MODEL_INFERENCE_SERVICE_ENDPOINT_PRIVATELINK_INGRESS_URL_COL_NAME
        if col_name not in res_row:
            # Column doesn't exist in query result for non-Business Critical accounts
            return None

        url_value = res_row[col_name]
        if url_value is None:
            return None
        url_str = str(url_value)
        return url_str if ModelOperator.PRIVATELINK_INGRESS_ENDPOINT_URL_SUBSTRING in url_str else None

    def _extract_and_validate_port(self, res_row: "row.Row") -> int | None:
        """Extract and validate port from endpoint row."""
        port_value = res_row[self._service_client.MODEL_INFERENCE_SERVICE_ENDPOINT_PORT_COL_NAME]
        if port_value is None:
            return None
        return int(port_value)

    def show_services(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> list[ServiceInfo]:
        res = self._model_client.show_versions(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            statement_params=statement_params,
        )
        service_col_name = self._model_client.MODEL_VERSION_INFERENCE_SERVICES_COL_NAME
        if service_col_name not in res[0]:
            # User need to opt into BCR 2024_08
            raise exceptions.SnowflakeMLException(
                error_code=error_codes.OPT_IN_REQUIRED,
                original_exception=RuntimeError(
                    "Please opt in to BCR Bundle 2024_08 ("
                    "https://docs.snowflake.com/en/release-notes/bcr-bundles/2024_08_bundle)."
                ),
            )

        json_array = json.loads(res[0][service_col_name])
        # TODO(sdas): Figure out a better way to filter out MODEL_BUILD_ services server side.
        fully_qualified_service_names = [str(service) for service in json_array if "MODEL_BUILD_" not in service]

        result: list[ServiceInfo] = []
        is_privatelink_connection = self._is_privatelink_connection()

        for fully_qualified_service_name in fully_qualified_service_names:
            port: int | None = None
            inference_endpoint: str | None = None
            db, schema, service_name = sql_identifier.parse_fully_qualified_name(fully_qualified_service_name)
            statuses = self._service_client.get_service_container_statuses(
                database_name=db, schema_name=schema, service_name=service_name, statement_params=statement_params
            )
            if len(statuses) == 0:
                return result

            service_status = statuses[0].service_status
            service_description = self._service_client.describe_service(
                database_name=db, schema_name=schema, service_name=service_name, statement_params=statement_params
            )
            internal_dns = str(service_description[self._service_client.DESC_SERVICE_INTERNAL_DNS_COL_NAME])

            for res_row in self._service_client.show_endpoints(
                database_name=db, schema_name=schema, service_name=service_name, statement_params=statement_params
            ):
                if (
                    res_row[self._service_client.MODEL_INFERENCE_SERVICE_ENDPOINT_NAME_COL_NAME]
                    != self.INFERENCE_SERVICE_ENDPOINT_NAME
                ):
                    continue

                ingress_url = self._extract_and_validate_ingress_url(res_row)
                privatelink_ingress_url = self._extract_and_validate_privatelink_url(res_row)
                port = self._extract_and_validate_port(res_row)

                if is_privatelink_connection and privatelink_ingress_url is not None:
                    inference_endpoint = privatelink_ingress_url
                else:
                    inference_endpoint = ingress_url

            service_info = ServiceInfo(
                name=fully_qualified_service_name,
                status=service_status.value,
                inference_endpoint=inference_endpoint,
                internal_endpoint=f"http://{internal_dns}:{port}" if port is not None else None,
            )
            autocapture_enabled = self._service_client.is_autocapture_enabled(service_description)
            service_info["autocapture_enabled"] = autocapture_enabled

            result.append(service_info)

        return result

    def delete_service(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        service_database_name: sql_identifier.SqlIdentifier | None,
        service_schema_name: sql_identifier.SqlIdentifier | None,
        service_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        services = self.show_services(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            statement_params=statement_params,
        )

        # Fall back to the model's database and schema.
        # database_name or schema_name are set if the model is created or get using fully qualified name
        # Otherwise, the model's database and schema are same as registry's database and schema, which are set in the
        # self._model_client.

        service_database_name = service_database_name or database_name or self._model_client._database_name
        service_schema_name = service_schema_name or schema_name or self._model_client._schema_name
        fully_qualified_service_name = sql_identifier.get_fully_qualified_name(
            service_database_name, service_schema_name, service_name
        )

        for service_info in services:
            if service_info["name"] == fully_qualified_service_name:
                self._service_client.drop_service(
                    database_name=service_database_name,
                    schema_name=service_schema_name,
                    service_name=service_name,
                    statement_params=statement_params,
                )
                return
        raise ValueError(
            f"Service '{fully_qualified_service_name}' does not exist "
            "or unauthorized or not associated with this model version."
        )

    def get_model_version_manifest(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> model_manifest_schema.ModelManifestDict:
        # WARNING: This method uses GET to fetch files from the model's internal stage,
        # which requires READ privilege on the model. Do NOT call this from code paths
        # where only USAGE privilege is expected (e.g., model_version.run()).
        # Version 2.0 function metadata comes from the catalog model spec, not this file.
        with tempfile.TemporaryDirectory() as tmpdir:
            self._model_version_client.get_file(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                version_name=version_name,
                file_path=pathlib.PurePosixPath(model_manifest.ModelManifest.MANIFEST_FILE_REL_PATH),
                target_path=pathlib.Path(tmpdir),
                statement_params=statement_params,
            )
            mm = model_manifest.ModelManifest(pathlib.Path(tmpdir))
            return mm.load()

    @staticmethod
    def _match_model_spec_with_sql_functions(
        sql_functions_names: list[sql_identifier.SqlIdentifier], target_methods: list[str]
    ) -> dict[sql_identifier.SqlIdentifier, str]:
        res: dict[sql_identifier.SqlIdentifier, str] = {}

        for target_method in target_methods:
            # Here we need to find the SQL function corresponding to the Python function.
            # If the python function name is `abc`, then SQL function name can be `ABC` or `"abc"`.
            # We will try to match`"abc"` first, then `ABC`.
            # The reason why is because, if we have two python methods whose names are `abc` and `aBc`.
            # At most 1 of them can be `ABC`, so if we check `"abc"` or `"aBc"` first we could resolve them correctly.
            function_name = sql_identifier.SqlIdentifier(target_method, case_sensitive=True)
            if function_name not in sql_functions_names:
                function_name = sql_identifier.SqlIdentifier(target_method)
                assert (
                    function_name in sql_functions_names
                ), f"Unable to match {target_method} in {sql_functions_names}."
            res[function_name] = target_method
        return res

    def _fetch_model_spec_and_target_platforms(
        self,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> tuple[model_spec.ModelSpec, list[str] | None]:
        """Fetch both model spec and target platforms from a single SQL query.

        Args:
            database_name: The database name.
            schema_name: The schema name.
            model_name: The model name.
            version_name: The version name.
            statement_params: Optional dictionary of statement parameters.

        Returns:
            A tuple of (model_spec, target_platforms) where target_platforms is a list of
            platform strings (e.g., ["WAREHOUSE"]) or None if not available.
        """
        version_row = self._model_client.show_versions(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            check_model_details=True,
            statement_params={**(statement_params or {}), "SHOW_MODEL_DETAILS_IN_SHOW_VERSIONS_IN_MODEL": True},
        )[0]

        # Extract model spec
        raw_model_spec_res = version_row[self._model_client.MODEL_VERSION_MODEL_SPEC_COL_NAME]
        model_spec_dict = yaml.safe_load(raw_model_spec_res)
        parsed_model_spec = model_spec_parser.parse_model_spec(model_spec_dict)

        # Extract target platforms from runnable_in column
        target_platforms = None
        runnable_in_col = self._model_client.MODEL_VERSION_RUNNABLE_IN_COL_NAME
        if runnable_in_col in version_row:
            runnable_in_data = version_row[runnable_in_col]
            if runnable_in_data:
                target_platforms = json.loads(runnable_in_data)

        return parsed_model_spec, target_platforms

    def _fetch_model_spec(
        self,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> model_spec.ModelSpec:
        parsed_model_spec, _ = self._fetch_model_spec_and_target_platforms(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            statement_params=statement_params,
        )
        return parsed_model_spec

    def get_model_task(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> type_hints.Task:
        model_version = self._model_client.show_versions(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            validate_result=True,
            statement_params=statement_params,
        )[0]

        model_attributes = json.loads(model_version.model_attributes)
        task_val = model_attributes.get("task", type_hints.Task.UNKNOWN.value)
        return type_hints.Task(task_val)

    @staticmethod
    def _is_peft_adapter_spec(parsed_model_spec: model_spec.ModelSpec) -> bool:
        """Return whether the specification describes a PEFT adapter version.

        Args:
            parsed_model_spec: Parsed model specification from SHOW VERSIONS.

        Returns:
            True when the model type is peft_adapter or blob options name a pin.
        """
        try:
            if parsed_model_spec.model_type == "peft_adapter":
                return True
        except (KeyError, ValueError):
            pass
        return any(
            isinstance(options.get("base_model_name"), str)
            and options.get("base_model_name")
            and isinstance(options.get("base_model_version"), str)
            and options.get("base_model_version")
            for options in parsed_model_spec.model_options.values()
        )

    def _peft_pin_identity_from_lineage(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
    ) -> tuple[str, str] | Literal["absent", "blocked"]:
        """Resolve the adapter pin's current name from upstream model lineage.

        Args:
            database_name: Database of the adapter version.
            schema_name: Schema of the adapter version.
            model_name: Adapter model name.
            version_name: Adapter version name.

        Returns:
            Current pin fully-qualified name and version when exactly one ACTIVE
            upstream model exists; ``absent`` when lineage has no model upstream
            or cannot be read; ``blocked`` when the pin is MASKED, DELETED, incomplete,
            or not unique.
        """
        try:
            trace_df = self._session.lineage.trace(
                self._model_client.fully_qualified_object_name(database_name, schema_name, model_name),
                "MODEL",
                object_version=version_name.identifier(),
                direction="upstream",
                distance=1,
            )
            rows = trace_df.collect()
            model_nodes: list[tuple[str, str, str]] = []
            for lineage_row in rows:
                lineage_object = json.loads(lineage_row["SOURCE_OBJECT"])
                if str(lineage_object.get("domain", "")).lower() != "model":
                    continue
                raw_name = lineage_object.get("name")
                raw_version = lineage_object.get("version")
                status = str(lineage_object.get("status", ""))
                if not isinstance(raw_name, str) or not raw_name:
                    model_nodes.append(("", "", status))
                    continue
                parsed_name = ".".join(
                    identifier.rename_to_valid_snowflake_identifier(part)
                    for part in identifier.parse_schema_level_object_identifier(raw_name)
                    if part is not None
                )
                pin_version = raw_version if isinstance(raw_version, str) else ""
                model_nodes.append((parsed_name, pin_version, status))
        except (
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
            snowpark_exceptions.SnowparkSQLException,
        ) as err:
            logger.debug("adapter model: could not read pin lineage: %s", err)
            return "absent"
        if not model_nodes:
            return "absent"
        if len(model_nodes) != 1:
            return "blocked"
        pin_name, pin_version, status = model_nodes[0]
        if status.upper() != "ACTIVE" or not pin_name or not pin_version:
            return "blocked"
        return pin_name, pin_version

    @staticmethod
    def _peft_pin_identity_from_blob_options(
        parsed_model_spec: model_spec.ModelSpec,
    ) -> tuple[str, str] | None:
        """Return the pin name and version from adapter blob options.

        Args:
            parsed_model_spec: Adapter specification whose blob options may name the pin.

        Returns:
            Pin fully-qualified name and version, or None when those options are missing.
        """
        for options in parsed_model_spec.model_options.values():
            name = options.get("base_model_name")
            version = options.get("base_model_version")
            if isinstance(name, str) and name and isinstance(version, str) and version:
                return name, version
        return None

    def _fetch_model_spec_for_pin(
        self,
        pin_name: str,
        pin_version: str,
        *,
        statement_params: dict[str, Any] | None = None,
    ) -> model_spec.ModelSpec | None:
        """Load a pin specification by fully-qualified name and version.

        Args:
            pin_name: Fully-qualified pin model name.
            pin_version: Pin version name.
            statement_params: Optional dictionary of statement parameters.

        Returns:
            The pin specification, or None when the name is unparsable or the pin cannot be loaded.
        """
        try:
            database_name, schema_name, model_name = sql_identifier.parse_fully_qualified_name(pin_name)
        except ValueError:
            return None
        if database_name is None or schema_name is None:
            return None
        try:
            return self._fetch_model_spec(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                version_name=sql_identifier.SqlIdentifier(pin_version),
                statement_params=statement_params,
            )
        except (
            IndexError,
            KeyError,
            TypeError,
            ValueError,
            yaml.YAMLError,
            snowpark_exceptions.SnowparkSQLException,
        ) as err:
            logger.debug("adapter model: could not load pin specification: %s", err)
            return None

    def _fetch_peft_pin_spec(
        self,
        parsed_model_spec: model_spec.ModelSpec,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> model_spec.ModelSpec | None:
        """Load the pin model specification for an adapter version.

        Prefers the current names from the adapter's upstream model lineage so a pin
        rename still resolves. Blob options are used only when lineage has no model
        upstream (the pin edge is not visible yet).

        Args:
            parsed_model_spec: Adapter specification whose blob options may name the pin.
            database_name: Database of the adapter version.
            schema_name: Schema of the adapter version.
            model_name: Adapter model name.
            version_name: Adapter version name.
            statement_params: Optional dictionary of statement parameters.

        Returns:
            The pin specification, or None when the pin cannot be resolved or loaded.
        """
        lineage_pin = self._peft_pin_identity_from_lineage(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
        )
        if lineage_pin == "blocked":
            return None
        if lineage_pin == "absent":
            blob_pin = ModelOperator._peft_pin_identity_from_blob_options(parsed_model_spec)
            if blob_pin is None:
                return None
            pin_name, pin_version = blob_pin
        else:
            pin_name, pin_version = lineage_pin
        return self._fetch_model_spec_for_pin(
            pin_name,
            pin_version,
            statement_params=statement_params,
        )

    @staticmethod
    def _raise_unresolved_adapter_pin_signatures() -> NoReturn:
        """Raise when adapter catalog methods cannot be mapped onto pin signatures.

        Raises:
            SnowflakeMLException: Always. Catalog methods exist but pin signatures could not be used.
        """
        raise exceptions.SnowflakeMLException(
            error_code=error_codes.INVALID_ARGUMENT,
            original_exception=ValueError(
                "adapter model: catalog methods exist but method signatures could not be resolved from the pin."
            ),
        )

    @staticmethod
    def _is_packed_object_output(outputs: Any) -> bool:
        """Return whether outputs are packed into one OBJECT return value.

        Args:
            outputs: Signature or method output fields.

        Returns:
            False when a single non-OBJECT output is returned directly.
        """
        returns_single_native_value = len(outputs) == 1 and not str(
            outputs[0].get("type", "")
        ).strip().upper().startswith("OBJECT")
        return not returns_single_native_value

    def get_functions(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> list[model_manifest_schema.ModelFunctionInfo]:
        parsed_model_spec = self._fetch_model_spec(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            statement_params=statement_params,
        )
        show_functions_res = self._model_version_client.show_functions(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            version_name=version_name,
            statement_params=statement_params,
        )
        function_names_and_types: list[tuple[sql_identifier.SqlIdentifier, str, bool]] = []
        for r in show_functions_res:
            function_name = sql_identifier.SqlIdentifier(
                r[self._model_version_client.FUNCTION_NAME_COL_NAME], case_sensitive=True
            )

            function_type = model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value
            # Whether the function returns a single packed OBJECT that must be unpacked client-side.
            # Defaults to True (legacy/safe) when the return type is unavailable.
            is_object_output = True
            try:
                return_type = r[self._model_version_client.FUNCTION_RETURN_TYPE_COL_NAME]
            except KeyError:
                pass
            else:
                if "TABLE" in return_type:
                    function_type = model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value
                else:
                    # A scalar FUNCTION whose registered return type is not OBJECT returns its single output
                    # value directly; OBJECT means the outputs are packed and must be unpacked.
                    is_object_output = return_type.strip().upper().startswith("OBJECT")

            function_names_and_types.append((function_name, function_type, is_object_output))

        if not function_names_and_types:
            # SHOW FUNCTIONS returned no warehouse functions.
            if isinstance(parsed_model_spec, model_extension_spec.ModelExtensionSpecV2):
                serving_functions = parsed_model_spec.raw_spec["serving"]["functions"]
                for name, function in serving_functions.items():
                    signature = function["signature"]
                    function_names_and_types.append(
                        (
                            sql_identifier.SqlIdentifier(str(name)),
                            function["type"],
                            ModelOperator._is_packed_object_output(signature.get("outputs", [])),
                        )
                    )
            else:
                loaded_manifest = self.get_model_version_manifest(
                    database_name=database_name,
                    schema_name=schema_name,
                    model_name=model_name,
                    version_name=version_name,
                    statement_params=statement_params,
                )
                for method in loaded_manifest["methods"]:
                    function_names_and_types.append(
                        (
                            sql_identifier.SqlIdentifier(method["name"]),
                            method["type"],
                            ModelOperator._is_packed_object_output(method.get("outputs", [])),
                        )
                    )

        signatures = parsed_model_spec.signatures
        signature_spec = parsed_model_spec
        is_peft_adapter = False
        if not signatures and function_names_and_types:
            is_peft_adapter = ModelOperator._is_peft_adapter_spec(parsed_model_spec)
            if is_peft_adapter:
                pin_spec = self._fetch_peft_pin_spec(
                    parsed_model_spec,
                    database_name=database_name,
                    schema_name=schema_name,
                    model_name=model_name,
                    version_name=version_name,
                    statement_params=statement_params,
                )
                if pin_spec is None or not pin_spec.signatures:
                    ModelOperator._raise_unresolved_adapter_pin_signatures()
                signatures = pin_spec.signatures
                signature_spec = pin_spec

        function_names = [name for name, _, _ in function_names_and_types]
        try:
            function_name_mapping = ModelOperator._match_model_spec_with_sql_functions(
                function_names, list(signatures.keys())
            )
        except AssertionError:
            if is_peft_adapter:
                ModelOperator._raise_unresolved_adapter_pin_signatures()
            raise

        model_func_info = []

        for function_name, function_type, is_object_output in function_names_and_types:
            if function_name not in function_name_mapping:
                if is_peft_adapter:
                    ModelOperator._raise_unresolved_adapter_pin_signatures()
                raise KeyError(function_name)
            target_method = function_name_mapping[function_name]

            is_partitioned = False
            if function_type == model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value:
                # better to set default True here because worse case it will be slow but not error out
                is_partitioned = signature_spec.is_partitioned(target_method)

            model_func_info.append(
                model_manifest_schema.ModelFunctionInfo(
                    name=function_name.identifier(),
                    target_method=target_method,
                    target_method_function_type=function_type,
                    signature=model_signature.ModelSignature.from_dict(signatures[target_method]),
                    is_partitioned=is_partitioned,
                    is_object_output=is_object_output,
                )
            )

        return model_func_info

    @overload
    def invoke_method(
        self,
        *,
        method_name: sql_identifier.SqlIdentifier,
        method_function_type: str,
        signature: model_signature.ModelSignature,
        X: type_hints.SupportedDataType | dataframe.DataFrame,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        strict_input_validation: bool = False,
        partition_column: sql_identifier.SqlIdentifier | None = None,
        statement_params: dict[str, str] | None = None,
        is_partitioned: bool | None = None,
        explain_case_sensitive: bool = False,
        params: dict[str, Any] | None = None,
        is_object_output: bool = True,
    ) -> type_hints.SupportedDataType | dataframe.DataFrame:
        ...

    @overload
    def invoke_method(
        self,
        *,
        method_name: sql_identifier.SqlIdentifier,
        method_function_type: str | None = None,
        signature: model_signature.ModelSignature,
        X: type_hints.SupportedDataType | dataframe.DataFrame,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        service_name: sql_identifier.SqlIdentifier,
        strict_input_validation: bool = False,
        partition_column: sql_identifier.SqlIdentifier | None = None,
        statement_params: dict[str, str] | None = None,
        is_partitioned: bool | None = None,
        explain_case_sensitive: bool = False,
        params: dict[str, Any] | None = None,
        is_object_output: bool = True,
    ) -> type_hints.SupportedDataType | dataframe.DataFrame:
        ...

    def invoke_method(
        self,
        *,
        method_name: sql_identifier.SqlIdentifier,
        method_function_type: str | None = None,
        signature: model_signature.ModelSignature,
        X: type_hints.SupportedDataType | dataframe.DataFrame,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier | None = None,
        version_name: sql_identifier.SqlIdentifier | None = None,
        service_name: sql_identifier.SqlIdentifier | None = None,
        strict_input_validation: bool = False,
        partition_column: sql_identifier.SqlIdentifier | None = None,
        statement_params: dict[str, str] | None = None,
        is_partitioned: bool | None = None,
        explain_case_sensitive: bool = False,
        params: dict[str, Any] | None = None,
        is_object_output: bool = True,
    ) -> type_hints.SupportedDataType | dataframe.DataFrame:
        identifier_rule = model_signature.SnowparkIdentifierRule.INFERRED

        # Validate and prepare input
        if isinstance(X, dataframe.DataFrame):
            keep_order = False
            output_with_input_features = True
            identifier_rule = model_signature._validate_snowpark_data(
                X, signature.inputs, strict=strict_input_validation
            )
            s_df = X
        else:
            keep_order = True
            output_with_input_features = False
            df = model_signature._convert_and_validate_local_data(X, signature.inputs, strict=strict_input_validation)
            s_df = snowpark_handler.SnowparkDataFrameHandler.convert_from_df(
                self._session, df, keep_order=keep_order, features=signature.inputs, statement_params=statement_params
            )
        original_cols = s_df.columns
        # Compose input and output names
        quoted_identifiers_ignore_case = (
            snowpark_handler.SnowparkDataFrameHandler._is_quoted_identifiers_ignore_case_enabled(
                self._session, statement_params
            )
        )

        # Cast Snowpark DataFrame columns to match signature types.
        # Table functions have stricter type coercion than scalar functions,
        # so explicit casting is needed to avoid type mismatch errors.
        if isinstance(X, dataframe.DataFrame):
            cast_column_names = []
            cast_columns = []
            for input_feature in signature.inputs:
                col_name = identifier_rule.get_identifier_from_feature(input_feature.name)
                if quoted_identifiers_ignore_case:
                    col_name = col_name.upper()
                cast_column_names.append(col_name)
                cast_columns.append(F.col(col_name).cast(input_feature.as_snowpark_type()))
            if cast_column_names:
                s_df = s_df.with_columns(cast_column_names, cast_columns)

        input_args = []
        for input_feature in signature.inputs:
            col_name = identifier_rule.get_sql_identifier_from_feature(input_feature.name)
            if quoted_identifiers_ignore_case:
                col_name = sql_identifier.SqlIdentifier(input_feature.name.upper(), case_sensitive=True)
            input_args.append(col_name)

        method_parameters = param_utils.validate_and_resolve_params(params, signature.params)

        returns = []
        for output_feature in signature.outputs:
            output_name = identifier_rule.get_sql_identifier_from_feature(output_feature.name)
            returns.append((output_feature.name, output_feature.as_snowpark_type(), output_name))
            # Avoid removing output cols when output_with_input_features is False
            if output_name in original_cols:
                original_cols.remove(output_name)

        if service_name and method_function_type == model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value:
            df_res = self._service_client.invoke_table_function_method(
                method_name=method_name,
                input_df=s_df,
                input_args=input_args,
                partition_column=partition_column,
                returns=returns,
                database_name=database_name,
                schema_name=schema_name,
                service_name=service_name,
                statement_params=statement_params,
                is_partitioned=is_partitioned or False,
                explain_case_sensitive=explain_case_sensitive,
                params=method_parameters,
            )
        elif service_name:
            df_res = self._service_client.invoke_function_method(
                method_name=method_name,
                input_df=s_df,
                input_args=input_args,
                returns=returns,
                database_name=database_name,
                schema_name=schema_name,
                service_name=service_name,
                statement_params=statement_params,
                params=method_parameters,
                unpack_object=is_object_output,
            )
        else:
            assert model_name is not None
            assert version_name is not None
            if method_function_type == model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value:
                df_res = self._model_version_client.invoke_function_method(
                    method_name=method_name,
                    input_df=s_df,
                    input_args=input_args,
                    returns=returns,
                    database_name=database_name,
                    schema_name=schema_name,
                    model_name=model_name,
                    version_name=version_name,
                    statement_params=statement_params,
                    params=method_parameters,
                    unpack_object=is_object_output,
                )
            elif method_function_type == model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value:
                df_res = self._model_version_client.invoke_table_function_method(
                    method_name=method_name,
                    input_df=s_df,
                    input_args=input_args,
                    partition_column=partition_column,
                    returns=returns,
                    database_name=database_name,
                    schema_name=schema_name,
                    model_name=model_name,
                    version_name=version_name,
                    statement_params=statement_params,
                    is_partitioned=is_partitioned or False,
                    explain_case_sensitive=explain_case_sensitive,
                    params=method_parameters,
                )

        # For partitioned models, input columns come back as NULL from the table function.
        # Always drop them regardless of input type.
        if is_partitioned:
            output_with_input_features = False

        if keep_order:
            # if it's a partitioned table function, _ID will be null and we won't be able to sort.
            if df_res.select(snowpark_handler._KEEP_ORDER_COL_NAME).limit(1).collect()[0][0] is None:
                warnings.warn(
                    formatting.unwrap(
                        """
                        When invoking partitioned inference methods, ordering of rows in output dataframe will differ
                        from that of input dataframe.
                        """
                    ),
                    category=UserWarning,
                    stacklevel=1,
                )
            else:
                df_res = df_res.sort(
                    snowpark_handler._KEEP_ORDER_COL_NAME,
                    ascending=True,
                )

        if not output_with_input_features:
            cols_to_drop = original_cols
            if partition_column is not None:
                # don't drop partition column
                cols_to_drop.remove(partition_column.identifier())
            df_res = df_res.drop(*cols_to_drop)

        # Get final result
        if isinstance(X, dataframe.DataFrame):
            return df_res
        else:
            return snowpark_handler.SnowparkDataFrameHandler.convert_to_df(
                df_res, features=signature.outputs, statement_params=statement_params
            )

    def delete_model_or_version(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier | None = None,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        if version_name:
            self._model_version_client.drop_version(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                version_name=version_name,
                statement_params=statement_params,
            )
        else:
            self._model_client.drop_model(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                statement_params=statement_params,
            )

    def rename(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        new_model_db: sql_identifier.SqlIdentifier | None,
        new_model_schema: sql_identifier.SqlIdentifier | None,
        new_model_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        self._model_client.rename(
            database_name=database_name,
            schema_name=schema_name,
            model_name=model_name,
            new_model_db=new_model_db,
            new_model_schema=new_model_schema,
            new_model_name=new_model_name,
            statement_params=statement_params,
        )

    # Map indicating in different modes, the path to list and download.
    # The boolean value indicates if it is a directory,
    MODEL_FILE_DOWNLOAD_PATTERN = {
        "minimal": {
            pathlib.PurePosixPath(model_composer.ModelComposer.MODEL_DIR_REL_PATH)
            / model_meta.MODEL_METADATA_FILE: False,
            pathlib.PurePosixPath(model_composer.ModelComposer.MODEL_DIR_REL_PATH) / model_env._DEFAULT_ENV_DIR: True,
            pathlib.PurePosixPath(model_composer.ModelComposer.MODEL_DIR_REL_PATH)
            / model_runtime.ModelRuntime.RUNTIME_DIR_REL_PATH: True,
        },
        "model": {pathlib.PurePosixPath(model_composer.ModelComposer.MODEL_DIR_REL_PATH): True},
        "full": {pathlib.PurePosixPath(os.curdir): True},
    }

    def download_files(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        model_name: sql_identifier.SqlIdentifier,
        version_name: sql_identifier.SqlIdentifier,
        target_path: pathlib.Path,
        mode: Literal["full", "model", "minimal"] = "model",
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        for remote_rel_path, is_dir in self.MODEL_FILE_DOWNLOAD_PATTERN[mode].items():
            list_file_res = self._model_version_client.list_file(
                database_name=database_name,
                schema_name=schema_name,
                model_name=model_name,
                version_name=version_name,
                file_path=remote_rel_path,
                is_dir=is_dir,
                statement_params=statement_params,
            )
            file_list = [
                pathlib.PurePosixPath(*pathlib.PurePosixPath(row.name).parts[2:])  # versions/<version_name>/...
                for row in list_file_res
            ]
            for stage_file_path in file_list:
                local_file_dir = target_path / stage_file_path.parent
                local_file_dir.mkdir(parents=True, exist_ok=True)
                self._model_version_client.get_file(
                    database_name=database_name,
                    schema_name=schema_name,
                    model_name=model_name,
                    version_name=version_name,
                    file_path=stage_file_path,
                    target_path=local_file_dir,
                    statement_params=statement_params,
                )

    def run_import_model_query(
        self,
        *,
        database_name: str,
        schema_name: str,
        yaml_content: str,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        yaml_content_escaped = snowpark_utils.escape_single_quotes(yaml_content)  # type: ignore[no-untyped-call]

        async_job = self._session.sql(
            f"SELECT SYSTEM$IMPORT_MODEL('{yaml_content_escaped}')",
        ).collect(block=False, statement_params=statement_params)
        query_id = async_job.query_id  # type: ignore[attr-defined]

        logger.info(f"Remotely importing model, with the query id: {query_id}")
        model_logger_service_name = sql_identifier.SqlIdentifier(
            deployment_step.get_service_id_from_deployment_step(
                query_id,
                deployment_step.DeploymentStep.MODEL_LOGGING,
            )
        )

        logger_name = model_logger_service_name.identifier()
        job_url = f"{url.JOB_URL_PREFIX}/{database_name}/{schema_name}/{logger_name}"
        snowflake_url = url.get_snowflake_url(session=self._session, url_path=job_url)
        logger.info(
            f"To monitor the progress of the model logging job, head to the job monitoring page {snowflake_url}"
        )

        async_job.result()  # type: ignore[attr-defined]
