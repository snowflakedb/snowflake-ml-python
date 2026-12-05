import copy
import uuid
from typing import cast
from unittest import mock

from absl.testing import absltest

from snowflake import snowpark
from snowflake.ml._internal.utils import sql_identifier, string_matcher
from snowflake.ml.model._client.sql import service as service_sql
from snowflake.ml.model._model_composer.model_method import constants
from snowflake.ml.test_utils import mock_data_frame, mock_session
from snowflake.snowpark import DataFrame, Row, Session, functions as F, types as spt
from snowflake.snowpark._internal import utils as snowpark_utils


class ServiceSQLTest(absltest.TestCase):
    def setUp(self) -> None:
        self.m_session = mock_session.MockSession(conn=None, test_case=self)

    def test_deploy_model(self) -> None:
        m_statement_params = {"test": "1"}
        m_async_job = mock.MagicMock(spec=snowpark.AsyncJob)
        m_async_job.query_id = uuid.uuid4()
        m_df = mock_data_frame.MockDataFrame(
            collect_block=False,
            collect_result=m_async_job,
            collect_statement_params=m_statement_params,
        )

        self.m_session.add_mock_sql(
            query="""CALL SYSTEM$DEPLOY_MODEL('@stage_path/model_deployment_spec_file_rel_path')""",
            result=copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)

        service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).deploy_model(
            stage_path="stage_path",
            model_deployment_spec_file_rel_path="model_deployment_spec_file_rel_path",
            statement_params=m_statement_params,
        )

    def test_deploy_model_inline_yaml(self) -> None:
        m_statement_params = {"test": "1"}
        m_async_job = mock.MagicMock(spec=snowpark.AsyncJob)
        m_async_job.query_id = uuid.uuid4()
        m_df = mock_data_frame.MockDataFrame(
            collect_block=False,
            collect_result=m_async_job,
            collect_statement_params=m_statement_params,
        )

        self.m_session.add_mock_sql(
            query="""CALL SYSTEM$DEPLOY_MODEL('mock_yaml_str')""",
            result=copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)

        service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).deploy_model(
            model_deployment_spec_yaml_str="mock_yaml_str",
            statement_params=m_statement_params,
        )

    def test_execute_inference_job_service_minimal(self) -> None:
        m_statement_params = {"test": "1"}
        m_async_job = mock.MagicMock(spec=snowpark.AsyncJob)
        m_async_job.query_id = uuid.uuid4()
        m_df = mock_data_frame.MockDataFrame(
            collect_block=False,
            collect_result=m_async_job,
            collect_statement_params=m_statement_params,
        )

        expected = (
            "EXECUTE INFERENCE JOB SERVICE\n"
            "IN COMPUTE POOL POOL\n"
            "WITH SPECIFICATION 'minimal_body\n'\n"
            "FROM @DB.SCHEMA.STAGE/out/_snowflake_temporary/abc123/\n"
            "MODEL = DB.SCHEMA.MODEL\n"
            "ASYNC = TRUE"
        )
        self.m_session.add_mock_sql(query=expected, result=copy.deepcopy(m_df))
        c_session = cast(Session, self.m_session)

        service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).execute_inference_job_service(
            yaml_body="minimal_body\n",
            compute_pool_name=sql_identifier.SqlIdentifier("POOL"),
            model_fqn="DB.SCHEMA.MODEL",
            version=None,
            function_name=None,
            job_fqn=None,
            async_=True,
            replicas=None,
            from_stage_path="@DB.SCHEMA.STAGE/out/_snowflake_temporary/abc123/",
            statement_params=m_statement_params,
        )

    def test_execute_inference_job_service_all_clauses(self) -> None:
        m_statement_params = {"test": "1"}
        m_async_job = mock.MagicMock(spec=snowpark.AsyncJob)
        m_async_job.query_id = uuid.uuid4()
        m_df = mock_data_frame.MockDataFrame(
            collect_block=False,
            collect_result=m_async_job,
            collect_statement_params=m_statement_params,
        )

        expected = (
            "EXECUTE INFERENCE JOB SERVICE\n"
            "IN COMPUTE POOL POOL\n"
            "WITH SPECIFICATION 'yaml_body\n'\n"
            "FROM @stage/in/\n"
            "MODEL = DB.SCHEMA.MODEL\n"
            "VERSION = V1\n"
            "FUNCTION = 'predict'\n"
            "NAME = DB.SCHEMA.JOB\n"
            "ASYNC = FALSE\n"
            "REPLICAS = 2"
        )
        self.m_session.add_mock_sql(query=expected, result=copy.deepcopy(m_df))
        c_session = cast(Session, self.m_session)

        service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).execute_inference_job_service(
            yaml_body="yaml_body\n",
            compute_pool_name=sql_identifier.SqlIdentifier("POOL"),
            model_fqn="DB.SCHEMA.MODEL",
            version=sql_identifier.SqlIdentifier("V1"),
            function_name="predict",
            job_fqn="DB.SCHEMA.JOB",
            async_=False,
            replicas=2,
            from_stage_path="@stage/in/",
            statement_params=m_statement_params,
        )

    def test_execute_inference_job_service_escapes_function_name(self) -> None:
        m_statement_params = {"test": "1"}
        m_async_job = mock.MagicMock(spec=snowpark.AsyncJob)
        m_async_job.query_id = uuid.uuid4()
        m_df = mock_data_frame.MockDataFrame(
            collect_block=False,
            collect_result=m_async_job,
            collect_statement_params=m_statement_params,
        )

        expected = (
            "EXECUTE INFERENCE JOB SERVICE\n"
            "IN COMPUTE POOL POOL\n"
            "WITH SPECIFICATION 'yaml_body\n'\n"
            "FROM @stage/\n"
            "MODEL = M\n"
            "FUNCTION = 'pred''ict'\n"
            "ASYNC = TRUE"
        )
        self.m_session.add_mock_sql(query=expected, result=copy.deepcopy(m_df))
        c_session = cast(Session, self.m_session)

        service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).execute_inference_job_service(
            yaml_body="yaml_body\n",
            compute_pool_name=sql_identifier.SqlIdentifier("POOL"),
            model_fqn="M",
            version=None,
            function_name="pred'ict",
            job_fqn=None,
            async_=True,
            replicas=None,
            from_stage_path="@stage/",
            statement_params=m_statement_params,
        )

    def test_execute_inference_job_service_escapes_yaml_body_quotes_and_dollar(self) -> None:
        """YAML containing single quotes and ``$$`` must round-trip into a single-quoted SQL literal.

        Single quotes get backslash-escaped (snowpark_utils.escape_single_quotes);
        ``$$`` passes through untouched because we use single-quoted, not dollar-quoted,
        literals.
        """
        m_statement_params = {"test": "1"}
        m_async_job = mock.MagicMock(spec=snowpark.AsyncJob)
        m_async_job.query_id = uuid.uuid4()
        m_df = mock_data_frame.MockDataFrame(
            collect_block=False,
            collect_result=m_async_job,
            collect_statement_params=m_statement_params,
        )

        yaml_body = "input:\n  params:\n    prompt: 'has $$ and ' quote'\n"
        expected = (
            "EXECUTE INFERENCE JOB SERVICE\n"
            "IN COMPUTE POOL POOL\n"
            "WITH SPECIFICATION 'input:\n  params:\n    prompt: \\'has $$ and \\' quote\\'\n'\n"
            "FROM @stage/\n"
            "MODEL = M\n"
            "ASYNC = TRUE"
        )
        self.m_session.add_mock_sql(query=expected, result=copy.deepcopy(m_df))
        c_session = cast(Session, self.m_session)

        service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).execute_inference_job_service(
            yaml_body=yaml_body,
            compute_pool_name=sql_identifier.SqlIdentifier("POOL"),
            model_fqn="M",
            version=None,
            function_name=None,
            job_fqn=None,
            async_=True,
            replicas=None,
            from_stage_path="@stage/",
            statement_params=m_statement_params,
        )

    def test_invoke_function_method(self) -> None:
        m_statement_params = {"test": "1"}
        m_df = mock_data_frame.MockDataFrame()

        self.m_session.add_mock_sql(
            """SELECT *,
                TEMP."test".SERVICE!PREDICT(COL1, COL2) AS TMP_RESULT_ABCDEF0123
            FROM TEMP."test".SNOWPARK_TEMP_TABLE_ABCDEF0123""",
            m_df,
        )
        m_df.add_mock_with_columns(["OUTPUT_1"], [F.col("OUTPUT_1")]).add_mock_drop("TMP_RESULT_ABCDEF0123")
        c_session = cast(Session, self.m_session)
        mock_writer = mock.MagicMock()
        m_df.__setattr__("write", mock_writer)
        m_df.add_query("queries", "query_1")
        m_df.add_query("queries", "query_2")

        with (
            mock.patch.object(mock_writer, "save_as_table") as mock_save_as_table,
            mock.patch.object(snowpark_utils, "generate_random_alphanumeric", return_value="ABCDEF0123"),
        ):
            service_sql.ServiceSQLClient(
                c_session,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
            ).invoke_function_method(
                database_name=None,
                schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                input_df=cast(DataFrame, m_df),
                input_args=[sql_identifier.SqlIdentifier("COL1"), sql_identifier.SqlIdentifier("COL2")],
                returns=[("output_1", spt.IntegerType(), sql_identifier.SqlIdentifier("OUTPUT_1"))],
                statement_params=m_statement_params,
            )
            mock_save_as_table.assert_called_once_with(
                table_name='TEMP."test".SNOWPARK_TEMP_TABLE_ABCDEF0123',
                mode="errorifexists",
                table_type="temporary",
                statement_params=m_statement_params,
            )

    def test_invoke_table_function_method_partition_col(self) -> None:
        m_statement_params = {"test": "1"}
        m_df = mock_data_frame.MockDataFrame()
        self.m_session.add_mock_sql(
            """SELECT *,
            FROM TEMP."test".SNOWPARK_TEMP_TABLE_ABCDEF0123,
                TABLE(TEMP."test".SERVICE!PREDICT_TABLE(COL1, COL2) OVER (PARTITION BY PARTITION_COL))""",
            m_df,
            matcher=string_matcher.StringMatcherIgnoreWhitespace,
        )
        m_df.add_mock_with_columns(["OUTPUT_1"], [F.col("OUTPUT_1")])
        c_session = cast(Session, self.m_session)
        mock_writer = mock.MagicMock()
        m_df.__setattr__("write", mock_writer)
        m_df.add_query("queries", "query_1")
        m_df.add_query("queries", "query_2")

        with (
            mock.patch.object(mock_writer, "save_as_table") as mock_save_as_table,
            mock.patch.object(
                snowpark_utils, "random_name_for_temp_object", return_value="SNOWPARK_TEMP_TABLE_ABCDEF0123"
            ),
        ):
            service_sql.ServiceSQLClient(
                c_session,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
            ).invoke_table_function_method(
                database_name=None,
                schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                input_df=cast(DataFrame, m_df),
                input_args=[sql_identifier.SqlIdentifier("COL1"), sql_identifier.SqlIdentifier("COL2")],
                returns=[("output_1", spt.IntegerType(), sql_identifier.SqlIdentifier("OUTPUT_1"))],
                partition_column=sql_identifier.SqlIdentifier("PARTITION_COL"),
                statement_params=m_statement_params,
            )
            mock_save_as_table.assert_called_once_with(
                table_name='TEMP."test".SNOWPARK_TEMP_TABLE_ABCDEF0123',
                mode="errorifexists",
                table_type="temporary",
                statement_params=m_statement_params,
            )

    def test_invoke_table_function_method_not_partitioned(self) -> None:
        m_df = mock_data_frame.MockDataFrame()
        self.m_session.add_mock_sql(
            """WITH SNOWPARK_ML_MODEL_INFERENCE_INPUT_ABCDEF0123 AS (query_1)
            SELECT *,
            FROM SNOWPARK_ML_MODEL_INFERENCE_INPUT_ABCDEF0123,
                TABLE(TEMP."test".SERVICE!PREDICT_TABLE(COL1))""",
            m_df,
            matcher=string_matcher.StringMatcherIgnoreWhitespace,
        )
        m_df.add_mock_with_columns(["OUTPUT_1"], [F.col("OUTPUT_1")])
        m_df.add_query("queries", "query_1")
        c_session = cast(Session, self.m_session)

        with mock.patch.object(snowpark_utils, "generate_random_alphanumeric", return_value="ABCDEF0123"):
            service_sql.ServiceSQLClient(
                c_session,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
            ).invoke_table_function_method(
                database_name=None,
                schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                input_df=cast(DataFrame, m_df),
                input_args=[sql_identifier.SqlIdentifier("COL1")],
                returns=[("output_1", spt.IntegerType(), sql_identifier.SqlIdentifier("OUTPUT_1"))],
                partition_column=None,
                is_partitioned=False,
            )

    def test_invoke_table_function_method_rejects_wide_input(self) -> None:
        m_df = mock_data_frame.MockDataFrame()
        input_args = [
            sql_identifier.SqlIdentifier(f"COL{i}") for i in range(constants.SNOWPARK_UDF_INPUT_COL_LIMIT + 1)
        ]
        with self.assertRaisesRegex(ValueError, "table function in a service accepts at most"):
            service_sql.ServiceSQLClient(
                cast(Session, self.m_session),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
            ).invoke_table_function_method(
                database_name=None,
                schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                input_df=cast(DataFrame, m_df),
                input_args=input_args,
                returns=[("output_1", spt.IntegerType(), sql_identifier.SqlIdentifier("OUTPUT_1"))],
                partition_column=None,
            )

    def test_invoke_function_method_1(self) -> None:
        m_statement_params = {"test": "1"}
        m_df = mock_data_frame.MockDataFrame()
        # sqlparse library does not know ! syntax, hence use string matcher. We need to be careful about
        # upper/lower case of keywords in expected SQL statement.
        self.m_session.add_mock_sql(
            """SELECT *,
                FOO."bar"."service"!PREDICT(COL1, COL2) AS TMP_RESULT_ABCDEF0123
            FROM FOO."bar".SNOWPARK_TEMP_TABLE_ABCDEF0123""",
            m_df,
            matcher=string_matcher.StringMatcherIgnoreWhitespace,
        )
        m_df.add_mock_with_columns(["OUTPUT_1"], [F.col("OUTPUT_1")]).add_mock_drop("TMP_RESULT_ABCDEF0123")
        c_session = cast(Session, self.m_session)
        mock_writer = mock.MagicMock()
        m_df.__setattr__("write", mock_writer)
        m_df.add_query("queries", "query_1")
        m_df.add_query("queries", "query_2")

        with (
            mock.patch.object(mock_writer, "save_as_table") as mock_save_as_table,
            mock.patch.object(
                snowpark_utils, "random_name_for_temp_object", return_value="SNOWPARK_TEMP_TABLE_ABCDEF0123"
            ) as mock_random_name_for_temp_object,
            mock.patch.object(snowpark_utils, "generate_random_alphanumeric", return_value="ABCDEF0123"),
        ):
            service_sql.ServiceSQLClient(
                c_session,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
            ).invoke_function_method(
                database_name=sql_identifier.SqlIdentifier("FOO"),
                schema_name=sql_identifier.SqlIdentifier("bar", case_sensitive=True),
                service_name=sql_identifier.SqlIdentifier("service", case_sensitive=True),
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                input_df=cast(DataFrame, m_df),
                input_args=[sql_identifier.SqlIdentifier("COL1"), sql_identifier.SqlIdentifier("COL2")],
                returns=[("output_1", spt.IntegerType(), sql_identifier.SqlIdentifier("OUTPUT_1"))],
                statement_params=m_statement_params,
            )
            mock_random_name_for_temp_object.assert_called_once_with(snowpark_utils.TempObjectType.TABLE)
            mock_save_as_table.assert_called_once_with(
                table_name='FOO."bar".SNOWPARK_TEMP_TABLE_ABCDEF0123',
                mode="errorifexists",
                table_type="temporary",
                statement_params=m_statement_params,
            )

    def test_invoke_function_method_2(self) -> None:
        m_statement_params = {"test": "1"}
        m_df = mock_data_frame.MockDataFrame()
        self.m_session.add_mock_sql(
            """WITH SNOWPARK_ML_MODEL_INFERENCE_INPUT_ABCDEF0123 AS (query_1)
            SELECT *,
                TEMP."test".SERVICE!PREDICT(COL1, COL2) AS TMP_RESULT_ABCDEF0123
            FROM SNOWPARK_ML_MODEL_INFERENCE_INPUT_ABCDEF0123""",
            m_df,
        )
        m_df.add_mock_with_columns(["OUTPUT_1"], [F.col("OUTPUT_1")]).add_mock_drop("TMP_RESULT_ABCDEF0123")
        c_session = cast(Session, self.m_session)
        m_df.add_query("queries", "query_1")
        with mock.patch.object(snowpark_utils, "generate_random_alphanumeric", return_value="ABCDEF0123"):
            service_sql.ServiceSQLClient(
                c_session,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
            ).invoke_function_method(
                database_name=None,
                schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                input_df=cast(DataFrame, m_df),
                input_args=[sql_identifier.SqlIdentifier("COL1"), sql_identifier.SqlIdentifier("COL2")],
                returns=[("output_1", spt.IntegerType(), sql_identifier.SqlIdentifier("OUTPUT_1"))],
                statement_params=m_statement_params,
            )

    def test_invoke_function_method_with_parameters(self) -> None:
        """Test invoke_function_method with optional parameters."""
        m_statement_params = {"test": "1"}
        m_df = mock_data_frame.MockDataFrame()
        self.m_session.add_mock_sql(
            """WITH SNOWPARK_ML_MODEL_INFERENCE_INPUT_ABCDEF0123 AS (query_1)
            SELECT *,
                TEMP."test".SERVICE!PREDICT(COL1, COL2, 0.7, 50) AS TMP_RESULT_ABCDEF0123
            FROM SNOWPARK_ML_MODEL_INFERENCE_INPUT_ABCDEF0123""",
            m_df,
        )
        m_df.add_mock_with_columns(["OUTPUT_1"], [F.col("OUTPUT_1")]).add_mock_drop("TMP_RESULT_ABCDEF0123")
        c_session = cast(Session, self.m_session)
        m_df.add_query("queries", "query_1")
        with mock.patch.object(snowpark_utils, "generate_random_alphanumeric", return_value="ABCDEF0123"):
            service_sql.ServiceSQLClient(
                c_session,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
            ).invoke_function_method(
                database_name=None,
                schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                input_df=cast(DataFrame, m_df),
                input_args=[sql_identifier.SqlIdentifier("COL1"), sql_identifier.SqlIdentifier("COL2")],
                returns=[("output_1", spt.IntegerType(), sql_identifier.SqlIdentifier("OUTPUT_1"))],
                statement_params=m_statement_params,
                params=[
                    (sql_identifier.SqlIdentifier("TEMPERATURE"), 0.7),
                    (sql_identifier.SqlIdentifier("TOP_K"), 50),
                ],
            )

    def test_invoke_function_method_with_string_parameter(self) -> None:
        """Test invoke_function_method with string parameter value."""
        m_statement_params = {"test": "1"}
        m_df = mock_data_frame.MockDataFrame()
        self.m_session.add_mock_sql(
            """WITH SNOWPARK_ML_MODEL_INFERENCE_INPUT_ABCDEF0123 AS (query_1)
            SELECT *,
                TEMP."test".SERVICE!PREDICT(COL1, 'gpt-4') AS TMP_RESULT_ABCDEF0123
            FROM SNOWPARK_ML_MODEL_INFERENCE_INPUT_ABCDEF0123""",
            m_df,
        )
        m_df.add_mock_with_columns(["OUTPUT_1"], [F.col("OUTPUT_1")]).add_mock_drop("TMP_RESULT_ABCDEF0123")
        c_session = cast(Session, self.m_session)
        m_df.add_query("queries", "query_1")
        with mock.patch.object(snowpark_utils, "generate_random_alphanumeric", return_value="ABCDEF0123"):
            service_sql.ServiceSQLClient(
                c_session,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
            ).invoke_function_method(
                database_name=None,
                schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                input_df=cast(DataFrame, m_df),
                input_args=[sql_identifier.SqlIdentifier("COL1")],
                returns=[("output_1", spt.IntegerType(), sql_identifier.SqlIdentifier("OUTPUT_1"))],
                statement_params=m_statement_params,
                params=[
                    (sql_identifier.SqlIdentifier("MODEL_NAME"), "gpt-4"),
                ],
            )

    def test_invoke_function_method_wide_input_with_params(self) -> None:
        """Test invoke_function_method with wide input format including params."""
        m_statement_params = {"test": "1"}
        m_df = mock_data_frame.MockDataFrame()
        self.m_session.add_mock_sql(
            """WITH SNOWPARK_ML_MODEL_INFERENCE_INPUT_ABCDEF0123 AS (query_1)
            SELECT *,
                TEMP."test".SERVICE!PREDICT(object_construct_keep_null("""
            """'COL1', COL1, 'COL2', COL2, 'TEMPERATURE', 0.7, 'TOP_K', 50)) AS TMP_RESULT_ABCDEF0123
            FROM SNOWPARK_ML_MODEL_INFERENCE_INPUT_ABCDEF0123""",
            m_df,
        )
        m_df.add_mock_with_columns(["OUTPUT_1"], [F.col("OUTPUT_1")]).add_mock_drop("TMP_RESULT_ABCDEF0123")
        c_session = cast(Session, self.m_session)
        m_df.add_query("queries", "query_1")
        with mock.patch.object(snowpark_utils, "generate_random_alphanumeric", return_value="ABCDEF0123"):
            with mock.patch.object(constants, "SNOWPARK_UDF_INPUT_COL_LIMIT", 2):
                service_sql.ServiceSQLClient(
                    c_session,
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                ).invoke_function_method(
                    database_name=None,
                    schema_name=None,
                    service_name=sql_identifier.SqlIdentifier("SERVICE"),
                    method_name=sql_identifier.SqlIdentifier("PREDICT"),
                    input_df=cast(DataFrame, m_df),
                    input_args=[sql_identifier.SqlIdentifier("COL1"), sql_identifier.SqlIdentifier("COL2")],
                    returns=[("output_1", spt.IntegerType(), sql_identifier.SqlIdentifier("OUTPUT_1"))],
                    statement_params=m_statement_params,
                    params=[
                        (sql_identifier.SqlIdentifier("TEMPERATURE"), 0.7),
                        (sql_identifier.SqlIdentifier("TOP_K"), 50),
                    ],
                )

    def test_get_service_logs(self) -> None:
        m_statement_params = {"test": "1"}
        row = Row("SYSTEM$GET_SERVICE_LOGS")
        m_res = "INFO: Test"
        m_df = mock_data_frame.MockDataFrame(collect_result=[row(m_res)], collect_statement_params=m_statement_params)

        self.m_session.add_mock_sql(
            """CALL SYSTEM$GET_SERVICE_LOGS('TEMP."test".MYSERVICE', '0', 'model-container')""",
            copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)

        res = service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).get_service_logs(
            database_name=None,
            schema_name=None,
            service_name=sql_identifier.SqlIdentifier("MYSERVICE"),
            instance_id="0",
            container_name="model-container",
            statement_params=m_statement_params,
        )
        self.assertEqual(res, m_res)

    def test_get_service_container_statuses_include_message(self) -> None:
        m_statement_params = {"test": "1"}
        m_service_status = service_sql.ServiceStatus("RUNNING")
        m_message = "test message"
        Outcome = Row("service_status", "instance_id", "instance_status", "status", "message")
        rows = [
            Outcome(
                m_service_status,
                0,
                "READY",
                "READY",
                m_message,
            ),
            Outcome(
                m_service_status,
                1,
                "TERMINATING",
                "UNKNOWN",
                m_message,
            ),
        ]
        m_df = mock_data_frame.MockDataFrame(collect_result=rows, collect_statement_params=m_statement_params)
        self.m_session.add_mock_sql(
            """SHOW SERVICE CONTAINERS IN SERVICE TEMP."test".MYSERVICE""",
            copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)
        res = service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).get_service_container_statuses(
            database_name=None,
            schema_name=None,
            service_name=sql_identifier.SqlIdentifier("MYSERVICE"),
            include_message=True,
            statement_params=m_statement_params,
        )
        m_res = [
            service_sql.ServiceStatusInfo(
                service_status=m_service_status,
                instance_id=0,
                instance_status="READY",
                container_status="READY",
                message=m_message,
            ),
            service_sql.ServiceStatusInfo(
                service_status=m_service_status,
                instance_id=1,
                instance_status="TERMINATING",
                container_status="UNKNOWN",
                message=m_message,
            ),
        ]
        self.assertEqual(res, m_res)

    def test_get_service_container_statuses_exclude_message(self) -> None:
        m_statement_params = {"test": "1"}
        m_service_status = service_sql.ServiceStatus("RUNNING")
        m_message = "test message"
        Outcome = Row("service_status", "instance_id", "instance_status", "status", "message")
        rows = [
            Outcome(
                m_service_status,
                0,
                "READY",
                "READY",
                m_message,
            ),
        ]
        m_df = mock_data_frame.MockDataFrame(collect_result=rows, collect_statement_params=m_statement_params)
        self.m_session.add_mock_sql(
            """SHOW SERVICE CONTAINERS IN SERVICE TEMP."test".MYSERVICE""",
            copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)
        res = service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).get_service_container_statuses(
            database_name=None,
            schema_name=None,
            service_name=sql_identifier.SqlIdentifier("MYSERVICE"),
            include_message=False,
            statement_params=m_statement_params,
        )
        m_res = [
            service_sql.ServiceStatusInfo(
                service_status=m_service_status,
                instance_id=0,
                instance_status="READY",
                container_status="READY",
                message=None,
            ),
        ]
        self.assertEqual(res, m_res)

    def test_get_service_container_statuses_suspended_service(self) -> None:
        m_statement_params = {"test": "1"}
        m_service_status = service_sql.ServiceStatus("SUSPENDED")
        Outcome = Row("service_status", "instance_id", "instance_status", "status", "message")
        rows = [
            Outcome(m_service_status, None, None, None, None),
        ]
        m_df = mock_data_frame.MockDataFrame(collect_result=rows, collect_statement_params=m_statement_params)
        self.m_session.add_mock_sql(
            """SHOW SERVICE CONTAINERS IN SERVICE TEMP."test".MYSERVICE""",
            copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)
        res = service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).get_service_container_statuses(
            database_name=None,
            schema_name=None,
            service_name=sql_identifier.SqlIdentifier("MYSERVICE"),
            include_message=True,
            statement_params=m_statement_params,
        )
        m_res = [
            service_sql.ServiceStatusInfo(
                service_status=m_service_status,
                instance_id=None,
                instance_status=None,
                container_status=None,
                message=None,
            )
        ]
        self.assertEqual(res, m_res)

    def test_show_services(self) -> None:
        m_statement_params = {"test": "1"}
        Outcome = Row("name", "status", "database_name", "schema_name")
        rows = [
            Outcome("SVC_A", "RUNNING", "TEMP", "test"),
            Outcome("SVC_B", "SUSPENDED", "TEMP", "test"),
        ]
        m_df = mock_data_frame.MockDataFrame(collect_result=rows, collect_statement_params=m_statement_params)
        self.m_session.add_mock_sql(
            'SHOW SERVICES IN SCHEMA TEMP."test"',
            copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)
        res = service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).show_services(
            database_name=None,
            schema_name=None,
            starts_with=None,
            statement_params=m_statement_params,
        )
        self.assertEqual(len(res), 2)

    def test_show_services_empty(self) -> None:
        m_df = mock_data_frame.MockDataFrame(collect_result=[])
        self.m_session.add_mock_sql(
            'SHOW SERVICES IN SCHEMA TEMP."test"',
            copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)
        res = service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).show_services(
            database_name=None,
            schema_name=None,
            starts_with=None,
        )
        self.assertEqual(res, [])

    def test_show_services_starts_with(self) -> None:
        m_statement_params = {"test": "1"}
        Outcome = Row("name", "status", "database_name", "schema_name")
        rows = [
            Outcome("MYSERVICE", "RUNNING", "TEMP", "test"),
        ]
        m_df = mock_data_frame.MockDataFrame(collect_result=rows, collect_statement_params=m_statement_params)
        self.m_session.add_mock_sql(
            "SHOW SERVICES IN SCHEMA TEMP.\"test\" STARTS WITH 'MYSERVICE'",
            copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)
        res = service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).show_services(
            database_name=None,
            schema_name=None,
            starts_with="MYSERVICE",
            statement_params=m_statement_params,
        )
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["name"], "MYSERVICE")
        self.assertEqual(res[0]["status"], "RUNNING")

    def test_drop_service(self) -> None:
        m_statement_params = {"test": "1"}
        m_df = mock_data_frame.MockDataFrame(
            collect_result=[Row("Service MYSERVICE successfully dropped.")], collect_statement_params=m_statement_params
        )
        self.m_session.add_mock_sql(
            """DROP SERVICE TEMP."test".MYSERVICE""",
            copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)

        service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).drop_service(
            database_name=None,
            schema_name=None,
            service_name=sql_identifier.SqlIdentifier("MYSERVICE"),
            statement_params=m_statement_params,
        )

    def test_show_endpoints(self) -> None:
        m_statement_params = {"test": "1"}
        m_df = mock_data_frame.MockDataFrame(
            collect_result=[
                Row(
                    name="inference",
                    port=8000,
                    ingress_url="foo.snowflakecomputing.app",
                    privatelink_ingress_url="privatelink.foo.privatelink.snowflakecomputing.com",
                )
            ],
            collect_statement_params=m_statement_params,
        )
        self.m_session.add_mock_sql(
            """SHOW ENDPOINTS IN SERVICE TEMP."test".MYSERVICE""",
            copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)

        service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).show_endpoints(
            database_name=None,
            schema_name=None,
            service_name=sql_identifier.SqlIdentifier("MYSERVICE"),
            statement_params=m_statement_params,
        )

        self.m_session.add_mock_sql(
            """SHOW ENDPOINTS IN SERVICE TEMP."test".MYSERVICE""",
            copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)

        service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("foo"),
            schema_name=sql_identifier.SqlIdentifier("bar", case_sensitive=True),
        ).show_endpoints(
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
            service_name=sql_identifier.SqlIdentifier("MYSERVICE"),
            statement_params=m_statement_params,
        )

    def test_show_endpoints_non_business_critical(self) -> None:
        """Test show_endpoints for non-Business Critical accounts where privatelink_ingress_url column doesn't exist."""
        m_statement_params = {"test": "1"}
        # Row without privatelink_ingress_url field
        m_df = mock_data_frame.MockDataFrame(
            collect_result=[
                Row(
                    name="inference",
                    port=8000,
                    ingress_url="foo.snowflakecomputing.app",
                )
            ],
            collect_statement_params=m_statement_params,
        )
        self.m_session.add_mock_sql(
            """SHOW ENDPOINTS IN SERVICE TEMP."test".MYSERVICE""",
            copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)

        # This should work without errors even though privatelink_ingress_url column is missing
        result = service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).show_endpoints(
            database_name=None,
            schema_name=None,
            service_name=sql_identifier.SqlIdentifier("MYSERVICE"),
            statement_params=m_statement_params,
        )

        # Verify the result contains the row with only name and ingress_url
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["name"], "inference")
        self.assertEqual(result[0]["ingress_url"], "foo.snowflakecomputing.app")
        self.assertNotIn("privatelink_ingress_url", result[0])

    def test_describe_service(self) -> None:
        """Test describe_service returns the correct row with dns_name and spec."""
        m_statement_params = {"test": "1"}
        service_spec = """
            spec:
            containers:
                - name: "main"
                  image: "test-image"
                - name: "proxy"
                  env:
                    SPCS_MODEL_INFERENCE_SERVER__AUTOCAPTURE_ENABLED: "true"
            """
        m_df = mock_data_frame.MockDataFrame(
            collect_result=[
                Row(
                    name="MYSERVICE",
                    dns_name="my-service.test.e6nv.svc.spcs.internal",
                    status="RUNNING",
                    spec=service_spec,
                )
            ],
            collect_statement_params=m_statement_params,
        )
        self.m_session.add_mock_sql(
            """DESCRIBE SERVICE TEMP."test".MYSERVICE""",
            copy.deepcopy(m_df),
        )
        c_session = cast(Session, self.m_session)

        res = service_sql.ServiceSQLClient(
            c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        ).describe_service(
            database_name=None,
            schema_name=None,
            service_name=sql_identifier.SqlIdentifier("MYSERVICE"),
            statement_params=m_statement_params,
        )

        self.assertEqual(res["dns_name"], "my-service.test.e6nv.svc.spcs.internal")
        self.assertEqual(res["spec"], service_spec)


if __name__ == "__main__":
    absltest.main()
