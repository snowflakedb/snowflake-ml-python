import contextlib
import dataclasses
import enum
import logging
import textwrap
from collections.abc import Generator
from typing import Any, cast

import yaml

from snowflake import snowpark
from snowflake.ml._internal.utils import (
    identifier,
    query_result_checker,
    sql_identifier,
)
from snowflake.ml.model._client.ops import param_utils
from snowflake.ml.model._client.sql import _base
from snowflake.ml.model._model_composer.model_method import constants
from snowflake.snowpark import dataframe, functions as F, row, types as spt
from snowflake.snowpark._internal import utils as snowpark_utils

logger = logging.getLogger(__name__)


# Using this token instead of '?' to avoid escaping issues
# After quotes are escaped, we replace this token with '|| ? ||'
QMARK_RESERVED_TOKEN = "<QMARK_RESERVED_TOKEN>"
QMARK_PARAMETER_TOKEN = "'|| ? ||'"


def build_execute_inference_job_service_sql(
    *,
    yaml_body: str,
    compute_pool_name: sql_identifier.SqlIdentifier,
    model_fqn: str,
    version: sql_identifier.SqlIdentifier | None,
    function_name: str | None,
    job_fqn: str | None,
    async_: bool,
    replicas: int | None,
    from_source: str,
) -> str:
    """Build the text of an ``EXECUTE INFERENCE JOB SERVICE`` command.

    Args:
        yaml_body: Batch inference YAML body. Inlined as a single-quoted
            SQL literal with embedded single quotes escaped. The server
            does not accept bind parameters in the ``WITH SPECIFICATION``
            clause, and dollar-quoting would collide with any ``$$`` that
            appears inside user-supplied content.
        compute_pool_name: Compute pool identifier for ``IN COMPUTE POOL``.
        model_fqn: Fully qualified model name for ``MODEL =``.
        version: Optional model version for ``VERSION =``.
        function_name: Optional model function for ``FUNCTION = '...'``. This is the
            model's target method, not the upper-cased SQL function name; the server
            accepts either spelling but only the target method resolves at run time.
        job_fqn: Optional fully qualified job name for ``NAME =``. When omitted the
            server generates a name.
        async_: ``ASYNC = TRUE`` if true, ``ASYNC = FALSE`` if false.
        replicas: Optional integer for ``REPLICAS =``.
        from_source: Rendered ``FROM`` source: either a stage path starting with ``@``
            and ending in ``/``, or a parenthesized subquery.

    Returns:
        The command text.
    """
    escaped_yaml = snowpark_utils.escape_single_quotes(yaml_body)  # type: ignore[no-untyped-call]
    clauses = [
        "EXECUTE INFERENCE JOB SERVICE",
        f"IN COMPUTE POOL {compute_pool_name.identifier()}",
        f"WITH SPECIFICATION '{escaped_yaml}'",
        f"FROM {from_source}",
        f"MODEL = {model_fqn}",
    ]
    if version is not None:
        clauses.append(f"VERSION = {version.identifier()}")
    if function_name is not None:
        escaped_fn = function_name.replace("'", "''")
        clauses.append(f"FUNCTION = '{escaped_fn}'")
    if job_fqn is not None:
        clauses.append(f"NAME = {job_fqn}")
    clauses.append(f"ASYNC = {'TRUE' if async_ else 'FALSE'}")
    if replicas is not None:
        clauses.append(f"REPLICAS = {replicas}")
    return "\n".join(clauses)


class ServiceStatus(enum.Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    DONE = "DONE"
    SUSPENDING = "SUSPENDING"
    SUSPENDED = "SUSPENDED"
    DELETING = "DELETING"
    DELETED = "DELETED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


@dataclasses.dataclass
class ServiceStatusInfo:
    """
    Class containing information about service container status.
    Reference: https://docs.snowflake.com/en/sql-reference/sql/show-service-containers-in-service
    """

    service_status: ServiceStatus
    instance_id: int | None = None
    instance_status: str | None = None
    container_status: str | None = None
    message: str | None = None


class ServiceSQLClient(_base._BaseSQLClient):
    MODEL_INFERENCE_SERVICE_ENDPOINT_NAME_COL_NAME = "name"
    MODEL_INFERENCE_SERVICE_ENDPOINT_PORT_COL_NAME = "port"
    MODEL_INFERENCE_SERVICE_ENDPOINT_INGRESS_URL_COL_NAME = "ingress_url"
    MODEL_INFERENCE_SERVICE_ENDPOINT_PRIVATELINK_INGRESS_URL_COL_NAME = "privatelink_ingress_url"
    SERVICE_STATUS = "service_status"
    INSTANCE_ID = "instance_id"
    INSTANCE_STATUS = "instance_status"
    CONTAINER_STATUS = "status"
    MESSAGE = "message"
    SHOW_SERVICES_NAME_COL = "name"
    SHOW_SERVICES_STATUS_COL = "status"
    DESC_SERVICE_INTERNAL_DNS_COL_NAME = "dns_name"
    DESC_SERVICE_SPEC_COL_NAME = "spec"
    DESC_SERVICE_CONTAINERS_SPEC_NAME = "containers"
    DESC_SERVICE_NAME_SPEC_NAME = "name"
    DESC_SERVICE_ENV_SPEC_NAME = "env"
    MODEL_INFERENCE_AUTOCAPTURE_ENV_NAME = "SPCS_MODEL_INFERENCE_SERVER__AUTOCAPTURE_ENABLED"

    @contextlib.contextmanager
    def _qmark_paramstyle(self) -> Generator[None, None, None]:
        """Context manager that temporarily changes paramstyle to qmark and restores original value on exit."""
        if not hasattr(self._session, "_options"):
            yield
        else:
            original_paramstyle = self._session._options["paramstyle"]
            try:
                self._session._options["paramstyle"] = "qmark"
                yield
            finally:
                self._session._options["paramstyle"] = original_paramstyle

    def deploy_model(
        self,
        *,
        stage_path: str | None = None,
        model_deployment_spec_yaml_str: str | None = None,
        model_deployment_spec_file_rel_path: str | None = None,
        query_params: list[Any] | None = None,
        statement_params: dict[str, Any] | None = None,
    ) -> tuple[str, snowpark.AsyncJob]:
        assert model_deployment_spec_yaml_str or model_deployment_spec_file_rel_path
        if model_deployment_spec_yaml_str:
            model_deployment_spec_yaml_str = snowpark_utils.escape_single_quotes(
                model_deployment_spec_yaml_str
            )  # type: ignore[no-untyped-call]
            model_deployment_spec_yaml_str = model_deployment_spec_yaml_str.replace(
                QMARK_RESERVED_TOKEN, QMARK_PARAMETER_TOKEN
            )
            logger.info(f"Deploying model with spec={model_deployment_spec_yaml_str}")
            sql_str = f"CALL SYSTEM$DEPLOY_MODEL('{model_deployment_spec_yaml_str}')"
        else:
            sql_str = f"CALL SYSTEM$DEPLOY_MODEL('@{stage_path}/{model_deployment_spec_file_rel_path}')"
        with self._qmark_paramstyle():
            async_job = self._session.sql(
                sql_str,
                params=query_params if query_params else None,
            ).collect(block=False, statement_params=statement_params)
        assert isinstance(async_job, snowpark.AsyncJob)
        return async_job.query_id, async_job

    def execute_inference_job_service(
        self,
        *,
        yaml_body: str,
        compute_pool_name: sql_identifier.SqlIdentifier,
        model_fqn: str,
        version: sql_identifier.SqlIdentifier | None,
        function_name: str | None,
        job_fqn: str | None,
        async_: bool,
        replicas: int | None,
        from_stage_path: str,
        statement_params: dict[str, Any] | None = None,
    ) -> tuple[str, snowpark.AsyncJob]:
        """Run an ``EXECUTE INFERENCE JOB SERVICE`` SQL command.

        Args:
            yaml_body: Batch inference YAML body. Inlined as a single-quoted
                SQL literal with embedded single quotes escaped. The server
                does not accept bind parameters in the ``WITH SPECIFICATION``
                clause, and dollar-quoting would collide with any ``$$`` that
                appears inside user-supplied content.
            compute_pool_name: Compute pool identifier for ``IN COMPUTE POOL``.
            model_fqn: Fully qualified model name for ``MODEL =``.
            version: Optional model version for ``VERSION =``.
            function_name: Optional model function for ``FUNCTION = '...'``.
            job_fqn: Optional fully qualified job name for ``NAME =``.
            async_: ``ASYNC = TRUE`` if true, ``ASYNC = FALSE`` if false.
            replicas: Optional integer for ``REPLICAS =``.
            from_stage_path: Stage path used as the ``FROM @<stage>`` source.
                Must already start with ``@``.
            statement_params: Optional statement params for telemetry.

        Returns:
            Tuple of (query id, AsyncJob) for the submitted SQL.
        """
        sql_str = build_execute_inference_job_service_sql(
            yaml_body=yaml_body,
            compute_pool_name=compute_pool_name,
            model_fqn=model_fqn,
            version=version,
            function_name=function_name,
            job_fqn=job_fqn,
            async_=async_,
            replicas=replicas,
            from_source=from_stage_path,
        )
        logger.info(f"Executing inference job service: {sql_str}")
        async_job = self._session.sql(sql_str).collect(block=False, statement_params=statement_params)
        assert isinstance(async_job, snowpark.AsyncJob)
        return async_job.query_id, async_job

    def invoke_function_method(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        service_name: sql_identifier.SqlIdentifier,
        method_name: sql_identifier.SqlIdentifier,
        input_df: dataframe.DataFrame,
        input_args: list[sql_identifier.SqlIdentifier],
        returns: list[tuple[str, spt.DataType, sql_identifier.SqlIdentifier]],
        statement_params: dict[str, Any] | None = None,
        params: list[tuple[sql_identifier.SqlIdentifier, Any]] | None = None,
        unpack_object: bool = True,
    ) -> dataframe.DataFrame:
        with_statements = []
        actual_database_name = database_name or self._database_name
        actual_schema_name = schema_name or self._schema_name

        if len(input_df.queries["queries"]) == 1 and len(input_df.queries["post_actions"]) == 0:
            INTERMEDIATE_TABLE_NAME = ServiceSQLClient.get_tmp_name_with_prefix("SNOWPARK_ML_MODEL_INFERENCE_INPUT")
            with_statements.append(f"{INTERMEDIATE_TABLE_NAME} AS ({input_df.queries['queries'][0]})")
        else:
            tmp_table_name = snowpark_utils.random_name_for_temp_object(snowpark_utils.TempObjectType.TABLE)
            INTERMEDIATE_TABLE_NAME = identifier.get_schema_level_object_identifier(
                actual_database_name.identifier(),
                actual_schema_name.identifier(),
                tmp_table_name,
            )
            input_df.write.save_as_table(
                table_name=INTERMEDIATE_TABLE_NAME,
                mode="errorifexists",
                table_type="temporary",
                statement_params=statement_params,
            )

        INTERMEDIATE_OBJ_NAME = ServiceSQLClient.get_tmp_name_with_prefix("TMP_RESULT")

        with_sql = f"WITH {','.join(with_statements)}" if with_statements else ""
        args_sql_list = []
        for input_arg_value in input_args:
            args_sql_list.append(input_arg_value)
        args_sql = ", ".join(args_sql_list)

        if params:
            param_sql = ", ".join(param_utils.format_param_value_for_sql(val) for _, val in params)
            args_sql = f"{args_sql}, {param_sql}" if args_sql else param_sql

        total_args = len(input_args) + (len(params) if params else 0)
        wide_input = total_args > constants.SNOWPARK_UDF_INPUT_COL_LIMIT
        if wide_input:
            parts = [f"'{arg}', {arg.identifier()}" for arg in input_args]
            if params:
                parts.extend(f"'{name}', {param_utils.format_param_value_for_sql(val)}" for name, val in params)
            args_sql = f"object_construct_keep_null({', '.join(parts)})"

        fully_qualified_service_name = self.fully_qualified_object_name(
            actual_database_name, actual_schema_name, service_name
        )
        fully_qualified_function_name = f"{fully_qualified_service_name}!{method_name.identifier()}"

        sql = textwrap.dedent(
            f"""{with_sql}
                SELECT *,
                    {fully_qualified_function_name}({args_sql}) AS {INTERMEDIATE_OBJ_NAME}
                FROM {INTERMEDIATE_TABLE_NAME}"""
        )

        output_df = self._session.sql(sql)

        # Prepare the output
        output_cols = []
        output_names = []

        if not unpack_object and len(returns) == 1:
            # Single, non-OBJECT output: the service function returns the value directly, so cast the result
            # column itself instead of extracting a field from a packed OBJECT.
            output_name, output_type, output_col_name = returns[0]
            output_cols.append(F.col(INTERMEDIATE_OBJ_NAME).astype(output_type))
            output_names.append(output_col_name)
        else:
            for output_name, output_type, output_col_name in returns:
                output_cols.append(F.col(INTERMEDIATE_OBJ_NAME)[output_name].astype(output_type))
                output_names.append(output_col_name)

        output_df = output_df.with_columns(
            col_names=output_names,
            values=output_cols,
        ).drop(INTERMEDIATE_OBJ_NAME)

        if statement_params:
            output_df._statement_params = statement_params

        return output_df  # type: ignore[no-any-return]

    def invoke_table_function_method(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        service_name: sql_identifier.SqlIdentifier,
        method_name: sql_identifier.SqlIdentifier,
        input_df: dataframe.DataFrame,
        input_args: list[sql_identifier.SqlIdentifier],
        returns: list[tuple[str, spt.DataType, sql_identifier.SqlIdentifier]],
        partition_column: sql_identifier.SqlIdentifier | None,
        statement_params: dict[str, Any] | None = None,
        is_partitioned: bool = True,
        explain_case_sensitive: bool = False,
        params: list[tuple[sql_identifier.SqlIdentifier, Any]] | None = None,
    ) -> dataframe.DataFrame:
        total_args = len(input_args) + (len(params) if params else 0)
        if total_args > constants.SNOWPARK_UDF_INPUT_COL_LIMIT:
            raise ValueError(
                f"Table function method {method_name} takes {total_args} arguments, but a table function "
                f"in a service accepts at most {constants.SNOWPARK_UDF_INPUT_COL_LIMIT}."
            )

        with_statements = []
        actual_database_name = database_name or self._database_name
        actual_schema_name = schema_name or self._schema_name

        if len(input_df.queries["queries"]) == 1 and len(input_df.queries["post_actions"]) == 0:
            INTERMEDIATE_TABLE_NAME = ServiceSQLClient.get_tmp_name_with_prefix("SNOWPARK_ML_MODEL_INFERENCE_INPUT")
            with_statements.append(f"{INTERMEDIATE_TABLE_NAME} AS ({input_df.queries['queries'][0]})")
        else:
            tmp_table_name = snowpark_utils.random_name_for_temp_object(snowpark_utils.TempObjectType.TABLE)
            INTERMEDIATE_TABLE_NAME = identifier.get_schema_level_object_identifier(
                actual_database_name.identifier(),
                actual_schema_name.identifier(),
                tmp_table_name,
            )
            input_df.write.save_as_table(
                table_name=INTERMEDIATE_TABLE_NAME,
                mode="errorifexists",
                table_type="temporary",
                statement_params=statement_params,
            )

        args_sql = ", ".join(input_args)
        if params:
            param_sql = ", ".join(param_utils.format_param_value_for_table_function_sql(val) for _, val in params)
            args_sql = f"{args_sql}, {param_sql}" if args_sql else param_sql

        fully_qualified_service_name = self.fully_qualified_object_name(
            actual_database_name, actual_schema_name, service_name
        )
        fully_qualified_function_name = f"{fully_qualified_service_name}!{method_name.identifier()}"

        # Without PARTITION BY, the service receives everything one query instance reads as a single request.
        over_sql = ""
        if is_partitioned or partition_column is not None:
            partition_by = partition_column.identifier() if partition_column is not None else "1"
            over_sql = f" OVER (PARTITION BY {partition_by})"

        with_sql = f"WITH {','.join(with_statements)}" if with_statements else ""
        sql = textwrap.dedent(
            f"""{with_sql}
                SELECT *,
                FROM {INTERMEDIATE_TABLE_NAME},
                    TABLE({fully_qualified_function_name}({args_sql}){over_sql})"""
        )

        output_df = self._session.sql(sql)

        output_cols = []
        output_names = []
        cols_to_drop = []

        for output_name, output_type, output_col_name in returns:
            case_sensitive = "explain" in method_name.resolved().lower() and explain_case_sensitive
            output_identifier = sql_identifier.SqlIdentifier(output_name, case_sensitive=case_sensitive).identifier()
            if output_identifier != output_col_name:
                cols_to_drop.append(output_identifier)
            output_cols.append(F.col(output_identifier).astype(output_type))
            output_names.append(output_col_name)

        if partition_column is not None:
            output_cols.append(F.col(partition_column.identifier()))
            output_names.append(partition_column)

        output_df = output_df.with_columns(
            col_names=output_names,
            values=output_cols,
        )
        if statement_params:
            output_df._statement_params = statement_params

        if cols_to_drop:
            output_df = output_df.drop(cols_to_drop)

        return output_df  # type: ignore[no-any-return]

    def get_service_logs(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        service_name: sql_identifier.SqlIdentifier,
        instance_id: str = "0",
        container_name: str,
        statement_params: dict[str, Any] | None = None,
    ) -> str:
        system_func = "SYSTEM$GET_SERVICE_LOGS"
        rows = (
            query_result_checker.SqlResultValidator(
                self._session,
                (
                    f"CALL {system_func}("
                    f"'{self.fully_qualified_object_name(database_name, schema_name, service_name)}', '{instance_id}', "
                    f"'{container_name}')"
                ),
                statement_params=statement_params,
            )
            .has_dimensions(expected_rows=1, expected_cols=1)
            .validate()
        )
        return str(rows[0][system_func])

    def get_service_container_statuses(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        service_name: sql_identifier.SqlIdentifier,
        include_message: bool = False,
        statement_params: dict[str, Any] | None = None,
    ) -> list[ServiceStatusInfo]:
        fully_qualified_object_name = self.fully_qualified_object_name(database_name, schema_name, service_name)
        query = f"SHOW SERVICE CONTAINERS IN SERVICE {fully_qualified_object_name}"
        rows = (
            query_result_checker.SqlResultValidator(self._session, query, statement_params=statement_params)
            .has_column(ServiceSQLClient.INSTANCE_STATUS)
            .has_column(ServiceSQLClient.CONTAINER_STATUS)
            .has_column(ServiceSQLClient.SERVICE_STATUS)
            .has_column(ServiceSQLClient.INSTANCE_ID)
            .has_column(ServiceSQLClient.MESSAGE)
            .validate()
        )
        statuses = []
        for r in rows:
            statuses.append(
                ServiceStatusInfo(
                    service_status=ServiceStatus(r[ServiceSQLClient.SERVICE_STATUS]),
                    instance_id=r[ServiceSQLClient.INSTANCE_ID],
                    instance_status=r[ServiceSQLClient.INSTANCE_STATUS],
                    container_status=r[ServiceSQLClient.CONTAINER_STATUS],
                    message=r[ServiceSQLClient.MESSAGE] if include_message else None,
                )
            )
        return statuses

    def show_services(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        starts_with: str | None = None,
        statement_params: dict[str, Any] | None = None,
    ) -> list[row.Row]:
        """Run ``SHOW SERVICES [STARTS WITH '<prefix>'] IN SCHEMA <db>.<schema>``.

        Returns 0 rows when no service matches; does not raise for "service not found".
        ``starts_with`` is a literal prefix match (no LIKE wildcards). Callers that need
        exact-name semantics should filter the returned rows by ``SHOW_SERVICES_NAME_COL``.

        Args:
            database_name: Database to scope the schema; falls back to the client default.
            schema_name: Schema to list services from; falls back to the client default.
            starts_with: Optional literal prefix to filter results server-side.
            statement_params: Optional Snowflake statement parameters.

        Returns:
            Rows returned by SHOW SERVICES (empty list when no service matches).
        """
        actual_database_name = database_name or self._database_name
        actual_schema_name = schema_name or self._schema_name
        fq_schema = f"{actual_database_name.identifier()}.{actual_schema_name.identifier()}"
        filter_clause = ""
        if starts_with is not None:
            escaped = starts_with.replace("'", "''")
            filter_clause = f" STARTS WITH '{escaped}'"
        query = f"SHOW SERVICES IN SCHEMA {fq_schema}{filter_clause}"
        return (
            query_result_checker.SqlResultValidator(self._session, query, statement_params=statement_params)
            .has_column(self.SHOW_SERVICES_NAME_COL, allow_empty=True)
            .has_column(self.SHOW_SERVICES_STATUS_COL, allow_empty=True)
            .validate()
        )

    def describe_service(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        service_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> row.Row:
        fully_qualified_object_name = self.fully_qualified_object_name(database_name, schema_name, service_name)
        query = f"DESCRIBE SERVICE {fully_qualified_object_name}"
        rows = (
            query_result_checker.SqlResultValidator(self._session, query, statement_params=statement_params)
            .has_dimensions(expected_rows=1)
            .has_column(ServiceSQLClient.DESC_SERVICE_INTERNAL_DNS_COL_NAME)
            .validate()
        )
        return rows[0]

    def is_autocapture_enabled(self, row: row.Row) -> bool:
        """Extract whether service has autocapture enabled in any container from service spec.

        Args:
            row: A row.Row object from DESCRIBE SERVICE containing the service YAML spec.

        Returns:
            True if autocapture is enabled in any container.
            False if autocapture is disabled or not set in any container.
        """
        spec_yaml = row.as_dict().get(ServiceSQLClient.DESC_SERVICE_SPEC_COL_NAME)
        if spec_yaml is None:
            return False
        spec_raw = yaml.safe_load(spec_yaml)
        if spec_raw is None:
            return False
        spec = cast(dict[str, Any], spec_raw)

        containers = spec[ServiceSQLClient.DESC_SERVICE_SPEC_COL_NAME][
            ServiceSQLClient.DESC_SERVICE_CONTAINERS_SPEC_NAME
        ]
        for container in containers:
            env = container.get(ServiceSQLClient.DESC_SERVICE_ENV_SPEC_NAME, {})
            autocapture_enabled = env.get(ServiceSQLClient.MODEL_INFERENCE_AUTOCAPTURE_ENV_NAME, "false")
            if str(autocapture_enabled).lower() == "true":
                return True
        return False

    def drop_service(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        service_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> None:
        query_result_checker.SqlResultValidator(
            self._session,
            f"DROP SERVICE {self.fully_qualified_object_name(database_name, schema_name, service_name)}",
            statement_params=statement_params,
        ).has_dimensions(expected_rows=1, expected_cols=1).validate()

    def show_endpoints(
        self,
        *,
        database_name: sql_identifier.SqlIdentifier | None,
        schema_name: sql_identifier.SqlIdentifier | None,
        service_name: sql_identifier.SqlIdentifier,
        statement_params: dict[str, Any] | None = None,
    ) -> list[row.Row]:
        fully_qualified_service_name = self.fully_qualified_object_name(database_name, schema_name, service_name)
        res = (
            query_result_checker.SqlResultValidator(
                self._session,
                (f"SHOW ENDPOINTS IN SERVICE {fully_qualified_service_name}"),
                statement_params=statement_params,
            )
            .has_column(ServiceSQLClient.MODEL_INFERENCE_SERVICE_ENDPOINT_NAME_COL_NAME, allow_empty=True)
            .has_column(ServiceSQLClient.MODEL_INFERENCE_SERVICE_ENDPOINT_PORT_COL_NAME, allow_empty=True)
            .has_column(ServiceSQLClient.MODEL_INFERENCE_SERVICE_ENDPOINT_INGRESS_URL_COL_NAME, allow_empty=True)
        )

        return res.validate()
