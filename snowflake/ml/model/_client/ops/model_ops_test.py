import json
import pathlib
from typing import Any, cast
from unittest import mock

import numpy as np
import pandas as pd
import yaml
from absl.testing import absltest, parameterized

from snowflake.ml._internal import platform_capabilities
from snowflake.ml._internal.exceptions import exceptions
from snowflake.ml._internal.utils import sql_identifier
from snowflake.ml.model import model_signature, type_hints
from snowflake.ml.model._client.model_spec import model_extension_spec
from snowflake.ml.model._client.ops import model_ops
from snowflake.ml.model._client.sql import service as service_sql
from snowflake.ml.model._model_composer.model_manifest import model_manifest_schema
from snowflake.ml.model._packager.model_meta import model_meta, model_meta_schema
from snowflake.ml.model._signatures import snowpark_handler
from snowflake.ml.test_utils import mock_data_frame, mock_session
from snowflake.snowpark import DataFrame, Row, Session, types as spt
from snowflake.snowpark._internal import utils as snowpark_utils

_DUMMY_SIG = {
    "predict": model_signature.ModelSignature(
        inputs=[
            model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input"),
        ],
        outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
    ),
    "predict_table": model_signature.ModelSignature(
        inputs=[
            model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input"),
        ],
        outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
    ),
}

_SERVICE_SPEC_AUTOCAPTURE_ENABLED = """
spec:
  containers:
    - name: "main"
      image: "test-image"
    - name: "proxy"
      env:
        SPCS_MODEL_INFERENCE_SERVER__AUTOCAPTURE_ENABLED: "true"
"""

_SERVICE_SPEC_AUTOCAPTURE_DISABLED = """
spec:
  containers:
    - name: "proxy"
      env:
        SPCS_MODEL_INFERENCE_SERVER__AUTOCAPTURE_ENABLED: "false"
"""

_SERVICE_SPEC_NO_PROXY = """
spec:
  containers:
    - name: "main"
      image: "test-image"
"""

_SERVICE_SPEC_NO_AUTOCAPTURE_ENV_VAR = """
spec:
  containers:
    - name: "proxy"
      env:
        SOME_OTHER_VAR: "value"
"""


class ModelOpsTest(parameterized.TestCase):
    def setUp(self) -> None:
        self.m_session = mock_session.MockSession(conn=None, test_case=self)
        self.m_statement_params = {"test": "1"}
        self.c_session = cast(Session, self.m_session)

        mock_connection = mock.Mock()
        mock_connection.host = "account.snowflakecomputing.com"
        self.m_session.connection = mock_connection

        self.m_ops = model_ops.ModelOperator(
            self.c_session,
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
        )

    def _add_id_check_mock_operations(
        self, m_df: mock_data_frame.MockDataFrame, collect_result: list[Row]
    ) -> mock_data_frame.MockDataFrame:
        m_df.add_operation(operation="select", args=("_ID",))
        m_df.add_operation(operation="limit", args=(1,))
        m_df.add_collect_result(collect_result)
        return m_df

    def test_prepare_model_temp_stage_path(self) -> None:
        with (
            mock.patch.object(self.m_ops._stage_client, "create_tmp_stage") as mock_create_stage,
            mock.patch.object(
                snowpark_utils, "random_name_for_temp_object", return_value="SNOWPARK_TEMP_STAGE_ABCDEF0123"
            ) as mock_random_name_for_temp_object,
        ):
            stage_path = self.m_ops.prepare_model_temp_stage_path(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(stage_path, '@TEMP."test".SNOWPARK_TEMP_STAGE_ABCDEF0123/model')
            mock_random_name_for_temp_object.assert_called_once_with(snowpark_utils.TempObjectType.STAGE)
            mock_create_stage.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                stage_name=sql_identifier.SqlIdentifier("SNOWPARK_TEMP_STAGE_ABCDEF0123"),
                statement_params=self.m_statement_params,
            )

    def _make_mock_describe_service_row(
        self,
        dns_name: str,
        spec: str | None = None,
    ) -> Row:
        """Helper to create a mock Row for describe_service results."""
        row_data = {
            "name": "TEST_SERVICE",
            "dns_name": dns_name,
            "status": "RUNNING",
        }
        if spec is not None:
            row_data["spec"] = spec

        return Row(**row_data)

    def test_show_models_or_versions_1(self) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="MODEL",
                comment="This is a comment",
                model_name="MODEL",
                database_name="TEMP",
                schema_name="test",
                default_version_name="V1",
            ),
            Row(
                created_on="06/01",
                name="Model",
                comment="This is a comment",
                model_name="MODEL",
                database_name="TEMP",
                schema_name="test",
                default_version_name="v1",
            ),
        ]
        with mock.patch.object(self.m_ops._model_client, "show_models", return_value=m_list_res) as mock_show_models:
            res = self.m_ops.show_models_or_versions(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            self.assertListEqual(
                res,
                m_list_res,
            )
            mock_show_models.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                validate_result=False,
                statement_params=self.m_statement_params,
            )

    def test_show_models_or_versions_2(self) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="v1",
                comment="This is a comment",
                model_name="MODEL",
                is_default_version=True,
            ),
            Row(
                created_on="06/01",
                name="V1",
                comment="This is a comment",
                model_name="MODEL",
                is_default_version=False,
            ),
        ]
        with mock.patch.object(
            self.m_ops._model_client, "show_versions", return_value=m_list_res
        ) as mock_show_versions:
            res = self.m_ops.show_models_or_versions(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )
            self.assertListEqual(
                res,
                m_list_res,
            )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                validate_result=False,
                statement_params=self.m_statement_params,
            )

    def test_list_models_or_versions_1(self) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="MODEL",
                comment="This is a comment",
                model_name="MODEL",
                database_name="TEMP",
                schema_name="test",
                default_version_name="V1",
            ),
            Row(
                created_on="06/01",
                name="Model",
                comment="This is a comment",
                model_name="MODEL",
                database_name="TEMP",
                schema_name="test",
                default_version_name="v1",
            ),
        ]
        with mock.patch.object(self.m_ops._model_client, "show_models", return_value=m_list_res) as mock_show_models:
            res = self.m_ops.list_models_or_versions(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            self.assertListEqual(
                res,
                [
                    sql_identifier.SqlIdentifier("MODEL", case_sensitive=True),
                    sql_identifier.SqlIdentifier("Model", case_sensitive=True),
                ],
            )
            mock_show_models.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                validate_result=False,
                statement_params=self.m_statement_params,
            )

    def test_list_models_or_versions_2(self) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="v1",
                comment="This is a comment",
                model_name="MODEL",
                is_default_version=True,
            ),
            Row(
                created_on="06/01",
                name="V1",
                comment="This is a comment",
                model_name="MODEL",
                is_default_version=False,
            ),
        ]
        with mock.patch.object(
            self.m_ops._model_client, "show_versions", return_value=m_list_res
        ) as mock_show_versions:
            res = self.m_ops.list_models_or_versions(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )
            self.assertListEqual(
                res,
                [
                    sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                    sql_identifier.SqlIdentifier("V1", case_sensitive=True),
                ],
            )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                validate_result=False,
                statement_params=self.m_statement_params,
            )

    def test_validate_existence_1(self) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="Model",
                comment="This is a comment",
                model_name="MODEL",
                database_name="TEMP",
                schema_name="test",
                default_version_name="V1",
            ),
        ]
        with mock.patch.object(self.m_ops._model_client, "show_models", return_value=m_list_res) as mock_show_models:
            res = self.m_ops.validate_existence(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("Model", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            self.assertTrue(res)
            mock_show_models.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("Model", case_sensitive=True),
                validate_result=False,
                statement_params=self.m_statement_params,
            )

    def test_validate_existence_2(self) -> None:
        m_list_res: list[Row] = []
        with mock.patch.object(self.m_ops._model_client, "show_models", return_value=m_list_res) as mock_show_models:
            res = self.m_ops.validate_existence(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("Model", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            self.assertFalse(res)
            mock_show_models.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("Model", case_sensitive=True),
                validate_result=False,
                statement_params=self.m_statement_params,
            )

    def test_validate_existence_3(self) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="v1",
                comment="This is a comment",
                model_name="MODEL",
                is_default_version=True,
            ),
        ]
        with mock.patch.object(
            self.m_ops._model_client, "show_versions", return_value=m_list_res
        ) as mock_show_versions:
            res = self.m_ops.validate_existence(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            self.assertTrue(res)
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                validate_result=False,
                statement_params=self.m_statement_params,
            )

    def test_validate_existence_4(self) -> None:
        m_list_res: list[Row] = []
        with mock.patch.object(
            self.m_ops._model_client, "show_versions", return_value=m_list_res
        ) as mock_show_versions:
            res = self.m_ops.validate_existence(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            self.assertFalse(res)
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                validate_result=False,
                statement_params=self.m_statement_params,
            )

    def test_get_tag_value_1(self) -> None:
        m_list_res: Row = Row(TAG_VALUE="a")
        with mock.patch.object(self.m_ops._tag_client, "get_tag_value", return_value=m_list_res) as mock_get_tag_value:
            res = self.m_ops.get_tag_value(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                tag_database_name=sql_identifier.SqlIdentifier("DB"),
                tag_schema_name=sql_identifier.SqlIdentifier("schema", case_sensitive=True),
                tag_name=sql_identifier.SqlIdentifier("MYTAG"),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(res, "a")
            mock_get_tag_value.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                tag_database_name=sql_identifier.SqlIdentifier("DB"),
                tag_schema_name=sql_identifier.SqlIdentifier("schema", case_sensitive=True),
                tag_name=sql_identifier.SqlIdentifier("MYTAG"),
                statement_params=self.m_statement_params,
            )

    def test_get_tag_value_2(self) -> None:
        m_list_res: Row = Row(TAG_VALUE=1)
        with mock.patch.object(self.m_ops._tag_client, "get_tag_value", return_value=m_list_res) as mock_get_tag_value:
            res = self.m_ops.get_tag_value(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                tag_database_name=sql_identifier.SqlIdentifier("DB"),
                tag_schema_name=sql_identifier.SqlIdentifier("schema", case_sensitive=True),
                tag_name=sql_identifier.SqlIdentifier("MYTAG"),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(res, "1")
            mock_get_tag_value.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                tag_database_name=sql_identifier.SqlIdentifier("DB"),
                tag_schema_name=sql_identifier.SqlIdentifier("schema", case_sensitive=True),
                tag_name=sql_identifier.SqlIdentifier("MYTAG"),
                statement_params=self.m_statement_params,
            )

    def test_get_tag_value_3(self) -> None:
        m_list_res: Row = Row(TAG_VALUE=None)
        with mock.patch.object(self.m_ops._tag_client, "get_tag_value", return_value=m_list_res) as mock_get_tag_value:
            res = self.m_ops.get_tag_value(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                tag_database_name=sql_identifier.SqlIdentifier("DB"),
                tag_schema_name=sql_identifier.SqlIdentifier("schema", case_sensitive=True),
                tag_name=sql_identifier.SqlIdentifier("MYTAG"),
                statement_params=self.m_statement_params,
            )
            self.assertIsNone(res)
            mock_get_tag_value.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                tag_database_name=sql_identifier.SqlIdentifier("DB"),
                tag_schema_name=sql_identifier.SqlIdentifier("schema", case_sensitive=True),
                tag_name=sql_identifier.SqlIdentifier("MYTAG"),
                statement_params=self.m_statement_params,
            )

    def test_show_tags(self) -> None:
        m_list_res: list[Row] = [
            Row(TAG_DATABASE="DB", TAG_SCHEMA="schema", TAG_NAME="MYTAG", TAG_VALUE="tag content"),
            Row(TAG_DATABASE="MYDB", TAG_SCHEMA="SCHEMA", TAG_NAME="my_another_tag", TAG_VALUE=1),
        ]
        with mock.patch.object(self.m_ops._tag_client, "get_tag_list", return_value=m_list_res) as mock_get_tag_list:
            res = self.m_ops.show_tags(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )
            self.assertDictEqual(res, {'DB."schema".MYTAG': "tag content", 'MYDB.SCHEMA."my_another_tag"': "1"})
            mock_get_tag_list.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )

    def test_set_tag(self) -> None:
        with mock.patch.object(self.m_ops._tag_client, "set_tag_on_model") as mock_set_tag:
            self.m_ops.set_tag(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                tag_database_name=sql_identifier.SqlIdentifier("DB"),
                tag_schema_name=sql_identifier.SqlIdentifier("schema", case_sensitive=True),
                tag_name=sql_identifier.SqlIdentifier("MYTAG"),
                tag_value="tag content",
                statement_params=self.m_statement_params,
            )
            mock_set_tag.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                tag_database_name=sql_identifier.SqlIdentifier("DB"),
                tag_schema_name=sql_identifier.SqlIdentifier("schema", case_sensitive=True),
                tag_name=sql_identifier.SqlIdentifier("MYTAG"),
                tag_value="tag content",
                statement_params=self.m_statement_params,
            )

    def test_unset_tag(self) -> None:
        with mock.patch.object(self.m_ops._tag_client, "unset_tag_on_model") as mock_unset_tag:
            self.m_ops.unset_tag(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                tag_database_name=sql_identifier.SqlIdentifier("DB"),
                tag_schema_name=sql_identifier.SqlIdentifier("schema", case_sensitive=True),
                tag_name=sql_identifier.SqlIdentifier("MYTAG"),
                statement_params=self.m_statement_params,
            )
            mock_unset_tag.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                tag_database_name=sql_identifier.SqlIdentifier("DB"),
                tag_schema_name=sql_identifier.SqlIdentifier("schema", case_sensitive=True),
                tag_name=sql_identifier.SqlIdentifier("MYTAG"),
                statement_params=self.m_statement_params,
            )

    @parameterized.named_parameters(  # type: ignore[misc]
        dict(
            testcase_name="legacy_url",
            ingress_url="foo.snowflakecomputing.app",
            expected="foo.snowflakecomputing.app",
        ),
        dict(
            testcase_name="per_account_url",
            ingress_url="inference-spcs.myorg-myaccount.us-west-2.snowflake.app",
            expected="inference-spcs.myorg-myaccount.us-west-2.snowflake.app",
        ),
        dict(testcase_name="provisioning_placeholder", ingress_url="Waiting", expected=None),
        dict(
            testcase_name="provisioning_message",
            ingress_url="Endpoints provisioning in progress... check back in a few minutes",
            expected=None,
        ),
        dict(testcase_name="missing_url", ingress_url=None, expected=None),
    )
    def test_extract_and_validate_ingress_url(self, ingress_url: str | None, expected: str | None) -> None:
        res_row = Row(name="inference", ingress_url=ingress_url, port=8080)

        self.assertEqual(self.m_ops._extract_and_validate_ingress_url(res_row), expected)

    def test_show_services_1(self) -> None:
        m_services_list_res = [Row(inference_services='["a.b.c", "d.e.f"]')]
        # Row objects with privatelink_ingress_url field for Business Critical accounts
        m_endpoints_list_res_0 = [Row(name="inference", ingress_url="Waiting", privatelink_ingress_url=None, port=8080)]
        m_endpoints_list_res_1 = [
            Row(
                name="inference",
                ingress_url="foo.snowflakecomputing.app",
                privatelink_ingress_url="bar.privatelink.snowflakecomputing.com",
                port=9090,
            )
        ]
        m_statuses_0 = [
            service_sql.ServiceStatusInfo(
                service_status=service_sql.ServiceStatus.PENDING,
                instance_id=0,
                instance_status="PENDING",
                container_status="PENDING",
                message=None,
            )
        ]
        m_statuses_1 = [
            service_sql.ServiceStatusInfo(
                service_status=service_sql.ServiceStatus.RUNNING,
                instance_id=1,
                instance_status="READY",
                container_status="READY",
                message=None,
            )
        ]

        with (
            mock.patch.object(
                self.m_ops._model_client, "show_versions", return_value=m_services_list_res
            ) as mock_show_versions,
            mock.patch.object(
                self.m_ops._service_client,
                "get_service_container_statuses",
                side_effect=[m_statuses_0, m_statuses_1, m_statuses_0, m_statuses_1],
            ) as mock_get_service_container_statuses,
            mock.patch.object(
                self.m_ops._service_client,
                "show_endpoints",
                side_effect=[
                    m_endpoints_list_res_0,
                    m_endpoints_list_res_1,
                    m_endpoints_list_res_0,
                    m_endpoints_list_res_1,
                ],
            ) as mock_show_endpoints,
            mock.patch.object(
                self.m_ops._service_client,
                "describe_service",
                side_effect=[
                    self._make_mock_describe_service_row(
                        dns_name="abc.internal", spec=_SERVICE_SPEC_AUTOCAPTURE_ENABLED
                    ),
                    self._make_mock_describe_service_row(
                        dns_name="def.internal", spec=_SERVICE_SPEC_AUTOCAPTURE_DISABLED
                    ),
                    self._make_mock_describe_service_row(
                        dns_name="abc.internal", spec=_SERVICE_SPEC_AUTOCAPTURE_ENABLED
                    ),
                    self._make_mock_describe_service_row(
                        dns_name="def.internal", spec=_SERVICE_SPEC_AUTOCAPTURE_DISABLED
                    ),
                ],
            ) as mock_describe_service,
        ):
            # Test with regular connection - should display the ingress_url
            with mock.patch.object(self.m_ops._session.connection, "host", "account.snowflakecomputing.com"):
                res = self.m_ops.show_services(
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                    statement_params=self.m_statement_params,
                )
                self.assertListEqual(
                    res,
                    [
                        {
                            "name": "a.b.c",
                            "status": "PENDING",
                            "inference_endpoint": None,
                            "internal_endpoint": "http://abc.internal:8080",
                            "autocapture_enabled": True,
                        },
                        {
                            "name": "d.e.f",
                            "status": "RUNNING",
                            "inference_endpoint": "foo.snowflakecomputing.app",
                            "internal_endpoint": "http://def.internal:9090",
                            "autocapture_enabled": False,
                        },
                    ],
                )

            # Test with privatelink connection - should display the privatelink_ingress_url
            with mock.patch.object(
                self.m_ops._session.connection, "host", "account.privatelink.snowflakecomputing.com"
            ):
                res = self.m_ops.show_services(
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                    statement_params=self.m_statement_params,
                )
                self.assertListEqual(
                    res,
                    [
                        {
                            "name": "a.b.c",
                            "status": "PENDING",
                            "inference_endpoint": None,
                            "internal_endpoint": "http://abc.internal:8080",
                            "autocapture_enabled": True,
                        },
                        {
                            "name": "d.e.f",
                            "status": "RUNNING",
                            "inference_endpoint": "bar.privatelink.snowflakecomputing.com",
                            "internal_endpoint": "http://def.internal:9090",
                            "autocapture_enabled": False,
                        },
                    ],
                )
            expected_show_versions_call = mock.call(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            mock_show_versions.assert_has_calls([expected_show_versions_call, expected_show_versions_call])

            expected_status_calls = [
                mock.call(
                    database_name=sql_identifier.SqlIdentifier("a"),
                    schema_name=sql_identifier.SqlIdentifier("b"),
                    service_name=sql_identifier.SqlIdentifier("c"),
                    statement_params=self.m_statement_params,
                ),
                mock.call(
                    database_name=sql_identifier.SqlIdentifier("d"),
                    schema_name=sql_identifier.SqlIdentifier("e"),
                    service_name=sql_identifier.SqlIdentifier("f"),
                    statement_params=self.m_statement_params,
                ),
            ]
            mock_get_service_container_statuses.assert_has_calls(expected_status_calls * 2)

            expected_endpoint_calls = [
                mock.call(
                    database_name=sql_identifier.SqlIdentifier("a"),
                    schema_name=sql_identifier.SqlIdentifier("b"),
                    service_name=sql_identifier.SqlIdentifier("c"),
                    statement_params=self.m_statement_params,
                ),
                mock.call(
                    database_name=sql_identifier.SqlIdentifier("d"),
                    schema_name=sql_identifier.SqlIdentifier("e"),
                    service_name=sql_identifier.SqlIdentifier("f"),
                    statement_params=self.m_statement_params,
                ),
            ]
            mock_show_endpoints.assert_has_calls(expected_endpoint_calls * 2)

            expected_describe_service_calls = [
                mock.call(
                    database_name=sql_identifier.SqlIdentifier("a"),
                    schema_name=sql_identifier.SqlIdentifier("b"),
                    service_name=sql_identifier.SqlIdentifier("c"),
                    statement_params=self.m_statement_params,
                ),
                mock.call(
                    database_name=sql_identifier.SqlIdentifier("d"),
                    schema_name=sql_identifier.SqlIdentifier("e"),
                    service_name=sql_identifier.SqlIdentifier("f"),
                    statement_params=self.m_statement_params,
                ),
            ]
            mock_describe_service.assert_has_calls(expected_describe_service_calls * 2)

    def test_show_services_2(self) -> None:
        m_services_list_res = [Row(inference_services='["a.b.c"]')]
        m_endpoints_list_res = [Row(name="inference", ingress_url=None, privatelink_ingress_url=None, port=None)]
        m_statuses = [
            service_sql.ServiceStatusInfo(
                service_status=service_sql.ServiceStatus.PENDING,
                instance_id=0,
                instance_status="PENDING",
                container_status="PENDING",
                message=None,
            )
        ]

        with (
            mock.patch.object(
                self.m_ops._model_client, "show_versions", return_value=m_services_list_res
            ) as mock_show_versions,
            mock.patch.object(
                self.m_ops._service_client, "get_service_container_statuses", return_value=m_statuses
            ) as mock_get_service_container_statuses,
            mock.patch.object(
                self.m_ops._service_client, "show_endpoints", return_value=m_endpoints_list_res
            ) as mock_show_endpoints,
            mock.patch.object(
                self.m_ops._service_client,
                "describe_service",
                return_value=self._make_mock_describe_service_row(
                    dns_name="abc.internal", spec=_SERVICE_SPEC_NO_AUTOCAPTURE_ENV_VAR
                ),
            ) as mock_describe_service,
        ):
            res = self.m_ops.show_services(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            # Test with regular connection
            # Inference endpoint will be None as both ingress_url and privatelink_ingress_url are None
            self.assertListEqual(
                res,
                [
                    {
                        "name": "a.b.c",
                        "status": "PENDING",
                        "inference_endpoint": None,
                        "internal_endpoint": None,
                        "autocapture_enabled": False,
                    },
                ],
            )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            mock_get_service_container_statuses.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("a"),
                schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("c"),
                statement_params=self.m_statement_params,
            )
            mock_show_endpoints.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("a"),
                schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("c"),
                statement_params=self.m_statement_params,
            )
            mock_describe_service.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("a"),
                schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("c"),
                statement_params=self.m_statement_params,
            )

    def test_show_services_3(self) -> None:
        m_services_list_res = [Row(inference_services='["a.b.c"]')]
        m_endpoints_list_res = [
            Row(
                name="inference",
                port=8000,
                ingress_url="foo.snowflakecomputing.app",
                privatelink_ingress_url="foo.privatelink.snowflakecomputing.com",
            ),
            Row(
                name="another",
                port=9000,
                ingress_url="bar.snowflakecomputing.app",
                privatelink_ingress_url="bar.privatelink.snowflakecomputing.com",
            ),
        ]
        m_statuses = [
            service_sql.ServiceStatusInfo(
                service_status=service_sql.ServiceStatus.PENDING,
                instance_id=0,
                instance_status="PENDING",
                container_status="PENDING",
                message=None,
            )
        ]

        with (
            mock.patch.object(
                self.m_ops._model_client, "show_versions", return_value=m_services_list_res
            ) as mock_show_versions,
            mock.patch.object(
                self.m_ops._service_client, "get_service_container_statuses", return_value=m_statuses
            ) as mock_get_service_container_statuses,
            mock.patch.object(
                self.m_ops._service_client, "show_endpoints", return_value=m_endpoints_list_res
            ) as mock_show_endpoints,
            mock.patch.object(
                self.m_ops._service_client,
                "describe_service",
                return_value=self._make_mock_describe_service_row(dns_name="abc.internal", spec=_SERVICE_SPEC_NO_PROXY),
            ) as mock_describe_service,
        ):
            res = self.m_ops.show_services(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            # Test with regular connection
            # Inference endpoint will take the ingress_url value only if the name field contains "inference"
            self.assertListEqual(
                res,
                [
                    {
                        "name": "a.b.c",
                        "status": "PENDING",
                        "inference_endpoint": "foo.snowflakecomputing.app",
                        "internal_endpoint": "http://abc.internal:8000",
                        "autocapture_enabled": False,
                    },
                ],
            )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            mock_get_service_container_statuses.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("a"),
                schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("c"),
                statement_params=self.m_statement_params,
            )
            mock_show_endpoints.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("a"),
                schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("c"),
                statement_params=self.m_statement_params,
            )
            mock_describe_service.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("a"),
                schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("c"),
                statement_params=self.m_statement_params,
            )

    def test_show_services_4(self) -> None:
        m_services_list_res = [Row(inference_services='["a.b.c"]')]
        m_endpoints_list_res = [
            Row(
                name="custom",
                port=7000,
                ingress_url="foo.snowflakecomputing.app",
                privatelink_ingress_url="foo.privatelink.snowflakecomputing.com",
            )
        ]
        m_statuses = [
            service_sql.ServiceStatusInfo(
                service_status=service_sql.ServiceStatus.PENDING,
                instance_id=0,
                instance_status="PENDING",
                container_status="PENDING",
                message=None,
            )
        ]

        with (
            mock.patch.object(
                self.m_ops._model_client, "show_versions", return_value=m_services_list_res
            ) as mock_show_versions,
            mock.patch.object(
                self.m_ops._service_client, "get_service_container_statuses", return_value=m_statuses
            ) as mock_get_service_container_statuses,
            mock.patch.object(
                self.m_ops._service_client, "show_endpoints", return_value=m_endpoints_list_res
            ) as mock_show_endpoints,
            mock.patch.object(
                self.m_ops._service_client,
                "describe_service",
                return_value=self._make_mock_describe_service_row(dns_name="abc.internal"),
            ) as mock_describe_service,
        ):
            res = self.m_ops.show_services(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            # Test with regular connection
            # Inference endpoint will be None as the name field does not contain "inference"
            self.assertListEqual(
                res,
                [
                    {
                        "name": "a.b.c",
                        "status": "PENDING",
                        "inference_endpoint": None,
                        "internal_endpoint": None,
                        "autocapture_enabled": False,
                    },
                ],
            )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            mock_get_service_container_statuses.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("a"),
                schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("c"),
                statement_params=self.m_statement_params,
            )
            mock_show_endpoints.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("a"),
                schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("c"),
                statement_params=self.m_statement_params,
            )
            mock_describe_service.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("a"),
                schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("c"),
                statement_params=self.m_statement_params,
            )

    def test_show_services_5(self) -> None:
        """Test show_services for non-Business Critical accounts where privatelink_ingress_url column doesn't exist."""
        m_services_list_res = [Row(inference_services='["a.b.c", "d.e.f"]')]
        # Row objects without privatelink_ingress_url field
        m_endpoints_list_res_0 = [Row(name="inference", port=8080, ingress_url="bar.snowflakecomputing.app")]
        m_endpoints_list_res_1 = [Row(name="inference", port=9090, ingress_url="foo.snowflakecomputing.app")]
        m_statuses_0 = [
            service_sql.ServiceStatusInfo(
                service_status=service_sql.ServiceStatus.PENDING,
                instance_id=0,
                instance_status="PENDING",
                container_status="PENDING",
                message=None,
            )
        ]
        m_statuses_1 = [
            service_sql.ServiceStatusInfo(
                service_status=service_sql.ServiceStatus.RUNNING,
                instance_id=1,
                instance_status="READY",
                container_status="READY",
                message=None,
            )
        ]

        with (
            mock.patch.object(
                self.m_ops._model_client, "show_versions", return_value=m_services_list_res
            ) as mock_show_versions,
            mock.patch.object(
                self.m_ops._service_client,
                "get_service_container_statuses",
                side_effect=[m_statuses_0, m_statuses_1, m_statuses_0, m_statuses_1],
            ) as mock_get_service_container_statuses,
            mock.patch.object(
                self.m_ops._service_client,
                "show_endpoints",
                side_effect=[
                    m_endpoints_list_res_0,
                    m_endpoints_list_res_1,
                    m_endpoints_list_res_0,
                    m_endpoints_list_res_1,
                ],
            ) as mock_show_endpoints,
            mock.patch.object(
                self.m_ops._service_client,
                "describe_service",
                side_effect=[
                    self._make_mock_describe_service_row(dns_name="abc.internal"),
                    self._make_mock_describe_service_row(dns_name="def.internal"),
                    self._make_mock_describe_service_row(dns_name="abc.internal"),
                    self._make_mock_describe_service_row(dns_name="def.internal"),
                ],
            ) as mock_describe_service,
        ):
            # Test with regular connection
            with mock.patch.object(self.m_ops._session.connection, "host", "account.snowflakecomputing.com"):
                res = self.m_ops.show_services(
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                    statement_params=self.m_statement_params,
                )
                self.assertListEqual(
                    res,
                    [
                        {
                            "name": "a.b.c",
                            "status": "PENDING",
                            "inference_endpoint": "bar.snowflakecomputing.app",
                            "internal_endpoint": "http://abc.internal:8080",
                            "autocapture_enabled": False,
                        },
                        {
                            "name": "d.e.f",
                            "status": "RUNNING",
                            "inference_endpoint": "foo.snowflakecomputing.app",
                            "internal_endpoint": "http://def.internal:9090",
                            "autocapture_enabled": False,
                        },
                    ],
                )

            # Test with privatelink connection - should still use ingress_url since privatelink column doesn't exist
            with mock.patch.object(
                self.m_ops._session.connection, "host", "account.privatelink.snowflakecomputing.com"
            ):
                res = self.m_ops.show_services(
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                    statement_params=self.m_statement_params,
                )
                self.assertListEqual(
                    res,
                    [
                        {
                            "name": "a.b.c",
                            "status": "PENDING",
                            "inference_endpoint": "bar.snowflakecomputing.app",
                            "internal_endpoint": "http://abc.internal:8080",
                            "autocapture_enabled": False,
                        },
                        {
                            "name": "d.e.f",
                            "status": "RUNNING",
                            "inference_endpoint": "foo.snowflakecomputing.app",
                            "internal_endpoint": "http://def.internal:9090",
                            "autocapture_enabled": False,
                        },
                    ],
                )

            expected_show_versions_call = mock.call(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            mock_show_versions.assert_has_calls([expected_show_versions_call, expected_show_versions_call])

            expected_status_calls = [
                mock.call(
                    database_name=sql_identifier.SqlIdentifier("a"),
                    schema_name=sql_identifier.SqlIdentifier("b"),
                    service_name=sql_identifier.SqlIdentifier("c"),
                    statement_params=self.m_statement_params,
                ),
                mock.call(
                    database_name=sql_identifier.SqlIdentifier("d"),
                    schema_name=sql_identifier.SqlIdentifier("e"),
                    service_name=sql_identifier.SqlIdentifier("f"),
                    statement_params=self.m_statement_params,
                ),
            ]
            mock_get_service_container_statuses.assert_has_calls(expected_status_calls * 2)

            expected_endpoint_calls = [
                mock.call(
                    database_name=sql_identifier.SqlIdentifier("a"),
                    schema_name=sql_identifier.SqlIdentifier("b"),
                    service_name=sql_identifier.SqlIdentifier("c"),
                    statement_params=self.m_statement_params,
                ),
                mock.call(
                    database_name=sql_identifier.SqlIdentifier("d"),
                    schema_name=sql_identifier.SqlIdentifier("e"),
                    service_name=sql_identifier.SqlIdentifier("f"),
                    statement_params=self.m_statement_params,
                ),
            ]
            mock_show_endpoints.assert_has_calls(expected_endpoint_calls * 2)

            expected_describe_service_calls = [
                mock.call(
                    database_name=sql_identifier.SqlIdentifier("a"),
                    schema_name=sql_identifier.SqlIdentifier("b"),
                    service_name=sql_identifier.SqlIdentifier("c"),
                    statement_params=self.m_statement_params,
                ),
                mock.call(
                    database_name=sql_identifier.SqlIdentifier("d"),
                    schema_name=sql_identifier.SqlIdentifier("e"),
                    service_name=sql_identifier.SqlIdentifier("f"),
                    statement_params=self.m_statement_params,
                ),
            ]
            mock_describe_service.assert_has_calls(expected_describe_service_calls * 2)

    def test_show_services_pre_bcr(self) -> None:
        m_list_res = [Row(comment="mycomment")]
        with mock.patch.object(
            self.m_ops._model_client, "show_versions", return_value=m_list_res
        ) as mock_show_versions:
            with self.assertRaises(exceptions.SnowflakeMLException) as context:
                self.m_ops.show_services(
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                    statement_params=self.m_statement_params,
                )
            self.assertEqual(
                str(context.exception),
                "RuntimeError('(2104) Please opt in to BCR Bundle 2024_08 "
                "(https://docs.snowflake.com/en/release-notes/bcr-bundles/2024_08_bundle).')",
            )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )

    def test_show_services_skip_build(self) -> None:
        m_list_res = [Row(inference_services='["A.B.MODEL_BUILD_34d35ew", "A.B.SERVICE"]')]
        m_endpoints_list_res = [Row(name="fooendpoint"), Row(name="barendpoint")]
        m_statuses = [
            service_sql.ServiceStatusInfo(
                service_status=service_sql.ServiceStatus.PENDING,
                instance_id=0,
                instance_status="PENDING",
                container_status="PENDING",
                message=None,
            )
        ]

        with (
            mock.patch.object(self.m_ops._model_client, "show_versions", return_value=m_list_res) as mock_show_versions,
            mock.patch.object(
                self.m_ops._service_client, "get_service_container_statuses", return_value=m_statuses
            ) as mock_get_service_container_statuses,
            mock.patch.object(
                self.m_ops._service_client, "show_endpoints", side_effect=[m_endpoints_list_res]
            ) as mock_show_endpoints,
            mock.patch.object(
                self.m_ops._service_client,
                "describe_service",
                return_value=self._make_mock_describe_service_row(dns_name="service.test.e6nv.svc.spcs.internal"),
            ) as mock_describe_service,
        ):
            res = self.m_ops.show_services(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            self.assertListEqual(
                res,
                [
                    {
                        "name": "A.B.SERVICE",
                        "status": "PENDING",
                        "inference_endpoint": None,
                        "internal_endpoint": None,
                        "autocapture_enabled": False,
                    },
                ],
            )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=self.m_statement_params,
            )
            mock_get_service_container_statuses.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("a"),
                schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                statement_params=self.m_statement_params,
            )
            mock_show_endpoints.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("a"),
                schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                statement_params=self.m_statement_params,
            )
            mock_describe_service.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("a"),
                schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                statement_params=self.m_statement_params,
            )

    def test_delete_service_non_existent(self) -> None:
        m_list_res = [Row(inference_services='["A.B.C", "D.E.F"]')]
        m_endpoints_list_res = [Row(name="fooendpoint"), Row(name="barendpoint")]
        m_statuses = [
            service_sql.ServiceStatusInfo(
                service_status=service_sql.ServiceStatus.PENDING,
                instance_id=0,
                instance_status="PENDING",
                container_status="PENDING",
                message=None,
            )
        ]

        with (
            mock.patch.object(self.m_ops._model_client, "show_versions", return_value=m_list_res) as mock_show_versions,
            mock.patch.object(self.m_ops._service_client, "get_service_container_statuses", return_value=m_statuses),
            mock.patch.object(self.m_ops._service_client, "show_endpoints", return_value=m_endpoints_list_res),
            mock.patch.object(
                self.m_ops._service_client,
                "describe_service",
                side_effect=[
                    self._make_mock_describe_service_row(dns_name="abc.internal"),
                    self._make_mock_describe_service_row(dns_name="def.internal"),
                ],
            ),
            platform_capabilities.PlatformCapabilities.mock_features(),
        ):
            with self.assertRaisesRegex(
                ValueError, "Service 'A.B.A' does not exist or unauthorized or not associated with this model version."
            ):
                self.m_ops.delete_service(
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                    service_database_name=sql_identifier.SqlIdentifier("A"),
                    service_schema_name=sql_identifier.SqlIdentifier("B"),
                    service_name=sql_identifier.SqlIdentifier("A"),
                )
            mock_show_versions.assert_called_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

        with (
            mock.patch.object(self.m_ops._model_client, "show_versions", return_value=m_list_res) as mock_show_versions,
            mock.patch.object(self.m_ops._service_client, "get_service_container_statuses", return_value=m_statuses),
            mock.patch.object(self.m_ops._service_client, "show_endpoints", return_value=m_endpoints_list_res),
            mock.patch.object(
                self.m_ops._service_client,
                "describe_service",
                side_effect=[
                    self._make_mock_describe_service_row(dns_name="abc.internal"),
                    self._make_mock_describe_service_row(dns_name="def.internal"),
                ],
            ),
            platform_capabilities.PlatformCapabilities.mock_features(),
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Service 'FOO.\"bar\".B' does not exist or unauthorized or not associated with this model version.",
            ):
                self.m_ops.delete_service(
                    database_name=sql_identifier.SqlIdentifier("foo"),
                    schema_name=sql_identifier.SqlIdentifier("bar", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                    service_database_name=None,
                    service_schema_name=None,
                    service_name=sql_identifier.SqlIdentifier("B"),
                )
            mock_show_versions.assert_called_with(
                database_name=sql_identifier.SqlIdentifier("foo"),
                schema_name=sql_identifier.SqlIdentifier("bar", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

        with (
            mock.patch.object(self.m_ops._model_client, "show_versions", return_value=m_list_res) as mock_show_versions,
            mock.patch.object(self.m_ops._service_client, "get_service_container_statuses", return_value=m_statuses),
            mock.patch.object(self.m_ops._service_client, "show_endpoints", return_value=m_endpoints_list_res),
            mock.patch.object(
                self.m_ops._service_client,
                "describe_service",
                side_effect=[
                    self._make_mock_describe_service_row(dns_name="abc.internal"),
                    self._make_mock_describe_service_row(dns_name="def.internal"),
                ],
            ),
            platform_capabilities.PlatformCapabilities.mock_features(),
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Service 'TEMP.\"test\".D' does not exist or unauthorized or not associated with this model version.",
            ):
                self.m_ops.delete_service(
                    database_name=None,
                    schema_name=None,
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                    service_database_name=None,
                    service_schema_name=None,
                    service_name=sql_identifier.SqlIdentifier("D"),
                )
            mock_show_versions.assert_called_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_delete_service_exists(self) -> None:
        m_list_res = [Row(inference_services='["A.B.C", "D.E.F"]')]
        m_endpoints_list_res = [Row(name="fooendpoint"), Row(name="barendpoint")]
        m_statuses = [
            service_sql.ServiceStatusInfo(
                service_status=service_sql.ServiceStatus.PENDING,
                instance_id=0,
                instance_status="PENDING",
                container_status="PENDING",
                message=None,
            )
        ]

        with (
            mock.patch.object(self.m_ops._model_client, "show_versions", return_value=m_list_res) as mock_show_versions,
            mock.patch.object(self.m_ops._service_client, "drop_service") as mock_drop_service,
            mock.patch.object(self.m_ops._service_client, "get_service_container_statuses", return_value=m_statuses),
            mock.patch.object(self.m_ops._service_client, "show_endpoints", return_value=m_endpoints_list_res),
            mock.patch.object(
                self.m_ops._service_client,
                "describe_service",
                side_effect=[
                    self._make_mock_describe_service_row(dns_name="abc.internal"),
                    self._make_mock_describe_service_row(dns_name="def.internal"),
                ],
            ),
            platform_capabilities.PlatformCapabilities.mock_features(),
        ):
            self.m_ops.delete_service(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                service_database_name=sql_identifier.SqlIdentifier("A"),
                service_schema_name=sql_identifier.SqlIdentifier("B"),
                service_name=sql_identifier.SqlIdentifier("C"),
            )
            mock_show_versions.assert_called_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )
            mock_drop_service.assert_called_with(
                database_name=sql_identifier.SqlIdentifier("A"),
                schema_name=sql_identifier.SqlIdentifier("B"),
                service_name=sql_identifier.SqlIdentifier("C"),
                statement_params=mock.ANY,
            )

        with (
            mock.patch.object(self.m_ops._model_client, "show_versions", return_value=m_list_res) as mock_show_versions,
            mock.patch.object(self.m_ops._service_client, "drop_service") as mock_drop_service,
            mock.patch.object(self.m_ops._service_client, "get_service_container_statuses", return_value=m_statuses),
            mock.patch.object(self.m_ops._service_client, "show_endpoints", return_value=m_endpoints_list_res),
            mock.patch.object(
                self.m_ops._service_client,
                "describe_service",
                side_effect=[
                    self._make_mock_describe_service_row(dns_name="abc.internal"),
                    self._make_mock_describe_service_row(dns_name="def.internal"),
                ],
            ),
            platform_capabilities.PlatformCapabilities.mock_features(),
        ):
            self.m_ops.delete_service(
                database_name=sql_identifier.SqlIdentifier("A"),
                schema_name=sql_identifier.SqlIdentifier("B"),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                service_database_name=None,
                service_schema_name=None,
                service_name=sql_identifier.SqlIdentifier("C"),
            )
            mock_show_versions.assert_called_with(
                database_name=sql_identifier.SqlIdentifier("A"),
                schema_name=sql_identifier.SqlIdentifier("B"),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )
            mock_drop_service.assert_called_with(
                database_name=sql_identifier.SqlIdentifier("A"),
                schema_name=sql_identifier.SqlIdentifier("B"),
                service_name=sql_identifier.SqlIdentifier("C"),
                statement_params=mock.ANY,
            )
        with (
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                return_value=[Row(inference_services='["TEMP.\\"test\\".C", "D.E.F"]')],
            ) as mock_show_versions,
            mock.patch.object(self.m_ops._service_client, "drop_service") as mock_drop_service,
            mock.patch.object(self.m_ops._service_client, "get_service_container_statuses", return_value=m_statuses),
            mock.patch.object(self.m_ops._service_client, "show_endpoints", return_value=m_endpoints_list_res),
            mock.patch.object(
                self.m_ops._service_client,
                "describe_service",
                side_effect=[
                    self._make_mock_describe_service_row(dns_name="test_internal.dns"),
                    self._make_mock_describe_service_row(dns_name="def.internal"),
                ],
            ),
            platform_capabilities.PlatformCapabilities.mock_features(),
        ):
            self.m_ops.delete_service(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                service_database_name=None,
                service_schema_name=None,
                service_name=sql_identifier.SqlIdentifier("C"),
            )
            mock_show_versions.assert_called_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )
            mock_drop_service.assert_called_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                service_name=sql_identifier.SqlIdentifier("C"),
                statement_params=mock.ANY,
            )

    def test_create_from_stage_1(self) -> None:
        mock_composer = mock.MagicMock()
        mock_composer.stage_path = '@TEMP."test".MODEL/V1'

        with (
            mock.patch.object(
                self.m_ops._model_version_client, "create_from_stage", return_value='TEMP."test".MODEL'
            ) as mock_create_from_stage,
            mock.patch.object(
                self.m_ops._model_version_client, "add_version_from_stage", return_value='TEMP."test".MODEL'
            ) as mock_add_version_from_stage,
            mock.patch.object(self.m_ops._model_client, "show_models", return_value=[]),
        ):
            self.m_ops.create_from_stage(
                composed_model=mock_composer,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )
            mock_create_from_stage.assert_called_once_with(
                stage_path='@TEMP."test".MODEL/V1',
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )
            mock_add_version_from_stage.assert_not_called()

    def test_create_from_stage_2(self) -> None:
        mock_composer = mock.MagicMock()
        mock_composer.stage_path = '@TEMP."test".MODEL/V1'
        m_list_res = [
            Row(
                created_on="06/01",
                name="Model",
                comment="This is a comment",
                model_name="MODEL",
                database_name="TEMP",
                schema_name="test",
                default_version_name="V1",
            ),
        ]
        with (
            mock.patch.object(
                self.m_ops._model_version_client, "create_from_stage", return_value='TEMP."test".MODEL'
            ) as mock_create_from_stage,
            mock.patch.object(
                self.m_ops._model_version_client, "add_version_from_stage", return_value='TEMP."test".MODEL'
            ) as mock_add_version_from_stage,
            mock.patch.object(self.m_ops._model_client, "show_models", return_value=m_list_res),
            mock.patch.object(self.m_ops._model_client, attribute="show_versions", return_value=[]),
        ):
            self.m_ops.create_from_stage(
                composed_model=mock_composer,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )
            mock_create_from_stage.assert_not_called()
            mock_add_version_from_stage.assert_called_once_with(
                stage_path='@TEMP."test".MODEL/V1',
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )

    def test_create_from_stage_3(self) -> None:
        mock_composer = mock.MagicMock()
        mock_composer.stage_path = '@TEMP."test".MODEL/V1'
        m_list_res_models = (
            Row(
                created_on="06/01",
                name="Model",
                comment="This is a comment",
                model_name="MODEL",
                database_name="TEMP",
                schema_name="test",
                default_version_name="V1",
            ),
        )
        m_list_res_versions = [
            Row(
                create_on="06/01",
                name="v1",
                comment="This is a comment",
                model_name="MODEL",
                is_default_version=True,
            ),
        ]
        with (
            mock.patch.object(
                self.m_ops._model_version_client, "create_from_stage", return_value='TEMP."test".MODEL'
            ) as mock_create_from_stage,
            mock.patch.object(
                self.m_ops._model_version_client, "add_version_from_stage", return_value='TEMP."test".MODEL'
            ) as mock_add_version_from_stagel,
            mock.patch.object(self.m_ops._model_client, "show_models", return_value=m_list_res_models),
            mock.patch.object(self.m_ops._model_client, attribute="show_versions", return_value=m_list_res_versions),
        ):
            with self.assertRaisesRegex(ValueError, 'Model TEMP."test".MODEL version V1 already existed.'):
                self.m_ops.create_from_stage(
                    composed_model=mock_composer,
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("V1"),
                    statement_params=self.m_statement_params,
                )
            mock_create_from_stage.assert_not_called()
            mock_add_version_from_stagel.assert_not_called()

    def test_create_live_version(self) -> None:
        with mock.patch.object(self.m_ops._model_version_client, "create_live_version") as mock_create_live_version:
            self.m_ops.create_live_version(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("PENDING_A1B2C3D4_MODEL"),
                version_name=sql_identifier.SqlIdentifier("LIVE_E5F6A7B8_VERSION"),
                statement_params=self.m_statement_params,
            )
            mock_create_live_version.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("PENDING_A1B2C3D4_MODEL"),
                version_name=sql_identifier.SqlIdentifier("LIVE_E5F6A7B8_VERSION"),
                statement_params=self.m_statement_params,
            )

    def test_add_live_version(self) -> None:
        with mock.patch.object(self.m_ops._model_version_client, "add_live_version") as mock_add_live_version:
            self.m_ops.add_live_version(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("LIVE_E5F6A7B8_VERSION"),
                statement_params=self.m_statement_params,
            )
            mock_add_live_version.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("LIVE_E5F6A7B8_VERSION"),
                statement_params=self.m_statement_params,
            )

    def test_commit_live_version_create_path(self) -> None:
        with mock.patch.object(self.m_ops._model_version_client, "commit_version") as mock_commit_version:
            self.m_ops.commit_live_version(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                checkout_model_name=sql_identifier.SqlIdentifier("PENDING_A1B2C3D4_MODEL"),
                checkout_version_name=sql_identifier.SqlIdentifier("LIVE_E5F6A7B8_VERSION"),
                rename_model_to=sql_identifier.SqlIdentifier("MODEL"),
                rename_version_to=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )
            mock_commit_version.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("PENDING_A1B2C3D4_MODEL"),
                version_name=sql_identifier.SqlIdentifier("LIVE_E5F6A7B8_VERSION"),
                rename_model_to=sql_identifier.SqlIdentifier("MODEL"),
                rename_version_to=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )

    def test_commit_live_version_alter_path(self) -> None:
        with mock.patch.object(self.m_ops._model_version_client, "commit_version") as mock_commit_version:
            self.m_ops.commit_live_version(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                checkout_model_name=sql_identifier.SqlIdentifier("MODEL"),
                checkout_version_name=sql_identifier.SqlIdentifier("LIVE_E5F6A7B8_VERSION"),
                rename_version_to=sql_identifier.SqlIdentifier("V2"),
                statement_params=self.m_statement_params,
            )
            mock_commit_version.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("LIVE_E5F6A7B8_VERSION"),
                rename_model_to=None,
                rename_version_to=sql_identifier.SqlIdentifier("V2"),
                statement_params=self.m_statement_params,
            )

    def test_create_from_model_version_create(self) -> None:
        with mock.patch.object(
            self.m_ops._model_version_client, "create_from_model_version"
        ) as mock_create_from_model_version:
            self.m_ops.create_from_model_version(
                source_database_name=sql_identifier.SqlIdentifier("TEMP"),
                source_schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                source_model_name=sql_identifier.SqlIdentifier("SOURCE_MODEL"),
                source_version_name=sql_identifier.SqlIdentifier("SOURCE_VERSION"),
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                model_exists=False,
                statement_params=self.m_statement_params,
            )
            mock_create_from_model_version.assert_called_once_with(
                source_database_name=sql_identifier.SqlIdentifier("TEMP"),
                source_schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                source_model_name=sql_identifier.SqlIdentifier("SOURCE_MODEL"),
                source_version_name=sql_identifier.SqlIdentifier("SOURCE_VERSION"),
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )

    def test_create_from_model_version_add(self) -> None:
        with mock.patch.object(
            self.m_ops._model_version_client, "add_version_from_model_version"
        ) as mock_add_version_from_model_version:
            self.m_ops.create_from_model_version(
                source_database_name=sql_identifier.SqlIdentifier("TEMP"),
                source_schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                source_model_name=sql_identifier.SqlIdentifier("SOURCE_MODEL"),
                source_version_name=sql_identifier.SqlIdentifier("SOURCE_VERSION"),
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                model_exists=True,
                statement_params=self.m_statement_params,
            )
            mock_add_version_from_model_version.assert_called_once_with(
                source_database_name=sql_identifier.SqlIdentifier("TEMP"),
                source_schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                source_model_name=sql_identifier.SqlIdentifier("SOURCE_MODEL"),
                source_version_name=sql_identifier.SqlIdentifier("SOURCE_VERSION"),
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )

    def test_invoke_method_1(self) -> None:
        pd_df = pd.DataFrame([["1.0"]], columns=["input"], dtype=np.float32)
        m_sig = _DUMMY_SIG["predict"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("_statement_params", None)
        m_df.__setattr__("columns", ["COL1", "COL2"])
        self._add_id_check_mock_operations(m_df, [Row(1)])
        m_df.add_mock_sort("_ID", ascending=True).add_mock_drop("COL1", "COL2")
        with (
            mock.patch.object(
                snowpark_handler.SnowparkDataFrameHandler, "convert_from_df", return_value=m_df
            ) as mock_convert_from_df,
            mock.patch.object(
                self.m_ops._model_version_client, "invoke_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(
                snowpark_handler.SnowparkDataFrameHandler, "convert_to_df", return_value=pd_df
            ) as mock_convert_to_df,
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                signature=m_sig,
                X=pd_df,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )
            mock_convert_from_df.assert_called_once_with(
                self.c_session,
                mock.ANY,
                keep_order=True,
                features=m_sig.inputs,
                statement_params=self.m_statement_params,
            )
            mock_invoke_method.assert_called_once_with(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                input_df=m_df,
                input_args=['"input"'],
                returns=[("output", spt.FloatType(), '"output"')],
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                params=None,
                unpack_object=True,
            )
            mock_convert_to_df.assert_called_once_with(
                m_df, features=m_sig.outputs, statement_params=self.m_statement_params
            )

    def test_invoke_method_native_single_output(self) -> None:
        # is_object_output=False (single native output) must be threaded to invoke_function_method as
        # unpack_object=False, so the SQL client casts the result column directly instead of unpacking an OBJECT.
        pd_df = pd.DataFrame([["1.0"]], columns=["input"], dtype=np.float32)
        m_sig = _DUMMY_SIG["predict"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("_statement_params", None)
        m_df.__setattr__("columns", ["COL1", "COL2"])
        self._add_id_check_mock_operations(m_df, [Row(1)])
        m_df.add_mock_sort("_ID", ascending=True).add_mock_drop("COL1", "COL2")
        with (
            mock.patch.object(
                snowpark_handler.SnowparkDataFrameHandler, "convert_from_df", return_value=m_df
            ) as mock_convert_from_df,
            mock.patch.object(
                self.m_ops._model_version_client, "invoke_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_to_df", return_value=pd_df),
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                signature=m_sig,
                X=pd_df,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                is_object_output=False,
            )
            mock_convert_from_df.assert_called_once_with(
                self.c_session,
                mock.ANY,
                keep_order=True,
                features=m_sig.inputs,
                statement_params=self.m_statement_params,
            )
            mock_invoke_method.assert_called_once_with(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                input_df=m_df,
                input_args=['"input"'],
                returns=[("output", spt.FloatType(), '"output"')],
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                params=None,
                unpack_object=False,
            )

    def test_invoke_method_1_no_sort(self) -> None:
        pd_df = pd.DataFrame([["1.0"]], columns=["input"], dtype=np.float32)
        m_sig = _DUMMY_SIG["predict"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("_statement_params", None)
        m_df.__setattr__("columns", ["COL1", "COL2"])
        self._add_id_check_mock_operations(m_df, [Row(None)])
        m_df.add_mock_drop("COL1", "COL2")
        with self.assertWarns(Warning):
            with (
                mock.patch.object(
                    snowpark_handler.SnowparkDataFrameHandler, "convert_from_df", return_value=m_df
                ) as mock_convert_from_df,
                mock.patch.object(
                    self.m_ops._model_version_client, "invoke_function_method", return_value=m_df
                ) as mock_invoke_method,
                mock.patch.object(
                    snowpark_handler.SnowparkDataFrameHandler, "convert_to_df", return_value=pd_df
                ) as mock_convert_to_df,
            ):
                self.m_ops.invoke_method(
                    method_name=sql_identifier.SqlIdentifier("PREDICT"),
                    method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                    signature=m_sig,
                    X=pd_df,
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("V1"),
                    statement_params=self.m_statement_params,
                )
                mock_convert_from_df.assert_called_once_with(
                    self.c_session,
                    mock.ANY,
                    keep_order=True,
                    features=m_sig.inputs,
                    statement_params=self.m_statement_params,
                )
                mock_invoke_method.assert_called_once_with(
                    method_name=sql_identifier.SqlIdentifier("PREDICT"),
                    input_df=m_df,
                    input_args=['"input"'],
                    returns=[("output", spt.FloatType(), '"output"')],
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("V1"),
                    statement_params=self.m_statement_params,
                    params=None,
                    unpack_object=True,
                )
                mock_convert_to_df.assert_called_once_with(
                    m_df, features=m_sig.outputs, statement_params=self.m_statement_params
                )

    def test_invoke_method_1_no_drop(self) -> None:
        pd_df = pd.DataFrame([["1.0"]], columns=["input"], dtype=np.float32)
        m_sig = _DUMMY_SIG["predict"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("_statement_params", None)
        m_df.__setattr__("columns", ["COL1", '"output"'])
        self._add_id_check_mock_operations(m_df, [Row(1)])
        m_df.add_mock_sort("_ID", ascending=True).add_mock_drop("COL1")
        with (
            mock.patch.object(
                snowpark_handler.SnowparkDataFrameHandler, "convert_from_df", return_value=m_df
            ) as mock_convert_from_df,
            mock.patch.object(
                self.m_ops._model_version_client, "invoke_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(
                snowpark_handler.SnowparkDataFrameHandler, "convert_to_df", return_value=pd_df
            ) as mock_convert_to_df,
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                signature=m_sig,
                X=pd_df,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )
            mock_convert_from_df.assert_called_once_with(
                self.c_session,
                mock.ANY,
                keep_order=True,
                features=m_sig.inputs,
                statement_params=self.m_statement_params,
            )
            mock_invoke_method.assert_called_once_with(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                input_df=m_df,
                input_args=['"input"'],
                returns=[("output", spt.FloatType(), '"output"')],
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                params=None,
                unpack_object=True,
            )
            mock_convert_to_df.assert_called_once_with(
                m_df, features=m_sig.outputs, statement_params=self.m_statement_params
            )

    def test_invoke_method_snowpark_casts_columns_to_signature_types(self) -> None:
        """Verify Snowpark DataFrame columns are cast to match model signature types."""
        m_sig = model_signature.ModelSignature(
            inputs=[
                model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="feat_a"),
                model_signature.FeatureSpec(dtype=model_signature.DataType.INT64, name="feat_b"),
            ],
            outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
        )
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("columns", ["FEAT_A", "FEAT_B"])
        m_df.add_mock_with_columns(col_names=[], values=[])
        with (
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ),
            mock.patch.object(self.m_ops._model_version_client, "invoke_function_method", return_value=m_df),
            mock.patch("snowflake.ml.model._client.ops.model_ops.F.col") as mock_col,
        ):
            mock_cast = mock.MagicMock()
            mock_col.return_value.cast = mock_cast

            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                signature=m_sig,
                X=cast(DataFrame, m_df),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )

            # Verify F.col was called with the correct column names
            col_calls = [call.args[0] for call in mock_col.call_args_list]
            self.assertEqual(col_calls, ["FEAT_A", "FEAT_B"])

            # Verify .cast() was called with the correct Snowpark types
            cast_calls = [call.args[0] for call in mock_cast.call_args_list]
            self.assertEqual(cast_calls, [spt.FloatType(), spt.LongType()])

    def test_invoke_method_2(self) -> None:
        m_sig = _DUMMY_SIG["predict"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("columns", ["COL1", "COL2"])
        m_df.add_mock_with_columns(col_names=[], values=[])
        with (
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_from_df") as mock_convert_from_df,
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ) as mock_validate_snowpark_data,
            mock.patch.object(
                self.m_ops._model_version_client, "invoke_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_to_df") as mock_convert_to_df,
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                signature=m_sig,
                X=cast(DataFrame, m_df),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )
            mock_convert_from_df.assert_not_called()
            mock_validate_snowpark_data.assert_called_once_with(m_df, m_sig.inputs, strict=False)

            mock_invoke_method.assert_called_once_with(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                input_df=m_df,
                input_args=["INPUT"],
                returns=[("output", spt.FloatType(), "OUTPUT")],
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                params=None,
                unpack_object=True,
            )
            mock_convert_to_df.assert_not_called()

    def test_invoke_method_3(self) -> None:
        m_sig = _DUMMY_SIG["predict"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("columns", ["COL1", "COL2"])
        m_df.add_mock_with_columns(col_names=[], values=[])
        with (
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_from_df") as mock_convert_from_df,
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ) as mock_validate_snowpark_data,
            mock.patch.object(
                self.m_ops._model_version_client, "invoke_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_to_df") as mock_convert_to_df,
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                signature=m_sig,
                X=cast(DataFrame, m_df),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                strict_input_validation=True,
                statement_params=self.m_statement_params,
            )
            mock_convert_from_df.assert_not_called()
            mock_validate_snowpark_data.assert_called_once_with(m_df, m_sig.inputs, strict=True)

            mock_invoke_method.assert_called_once_with(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                input_df=m_df,
                input_args=["INPUT"],
                returns=[("output", spt.FloatType(), "OUTPUT")],
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                params=None,
                unpack_object=True,
            )
            mock_convert_to_df.assert_not_called()

    def test_invoke_method_table_function_pandas_partitioned(self) -> None:
        """Pandas input, partitioned, no partition_column: should drop input cols."""
        pd_df = pd.DataFrame([["1.0"]], columns=["input"], dtype=np.float32)
        m_sig = _DUMMY_SIG["predict_table"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("_statement_params", None)
        m_df.__setattr__("columns", ["COL1", "COL2"])
        self._add_id_check_mock_operations(m_df, [Row(1)])
        m_df.add_mock_sort("_ID", ascending=True).add_mock_drop("COL1", "COL2")
        with (
            mock.patch.object(
                snowpark_handler.SnowparkDataFrameHandler, "convert_from_df", return_value=m_df
            ) as mock_convert_from_df,
            mock.patch.object(
                self.m_ops._model_version_client, "invoke_table_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(
                snowpark_handler.SnowparkDataFrameHandler, "convert_to_df", return_value=pd_df
            ) as mock_convert_to_df,
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value,
                signature=m_sig,
                X=pd_df,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                is_partitioned=True,
                explain_case_sensitive=False,
            )
            mock_convert_from_df.assert_called_once_with(
                self.c_session,
                mock.ANY,
                keep_order=True,
                features=m_sig.inputs,
                statement_params=self.m_statement_params,
            )
            mock_invoke_method.assert_called_once_with(
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                input_df=m_df,
                input_args=['"input"'],
                partition_column=None,
                returns=[("output", spt.FloatType(), '"output"')],
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                is_partitioned=True,
                explain_case_sensitive=False,
                params=None,
            )
            mock_convert_to_df.assert_called_once_with(
                m_df, features=m_sig.outputs, statement_params=self.m_statement_params
            )

    def test_invoke_method_table_function_pandas_partitioned_with_partition_column(self) -> None:
        """Pandas input, partitioned, with partition_column: should drop input cols, keep partition col."""
        pd_df = pd.DataFrame([["1.0"]], columns=["input"], dtype=np.float32)
        m_sig = _DUMMY_SIG["predict_table"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("_statement_params", None)
        m_df.__setattr__("columns", ["COL1", "COL2", "PARTITION_COLUMN"])
        self._add_id_check_mock_operations(m_df, [Row(1)])
        m_df.add_mock_sort("_ID", ascending=True).add_mock_drop("COL1", "COL2")
        partition_column = sql_identifier.SqlIdentifier("PARTITION_COLUMN")
        with (
            mock.patch.object(
                snowpark_handler.SnowparkDataFrameHandler, "convert_from_df", return_value=m_df
            ) as mock_convert_from_df,
            mock.patch.object(
                self.m_ops._model_version_client, "invoke_table_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(
                snowpark_handler.SnowparkDataFrameHandler, "convert_to_df", return_value=pd_df
            ) as mock_convert_to_df,
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value,
                signature=m_sig,
                X=pd_df,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                partition_column=partition_column,
                statement_params=self.m_statement_params,
                is_partitioned=True,
                explain_case_sensitive=False,
            )
            mock_convert_from_df.assert_called_once_with(
                self.c_session,
                mock.ANY,
                keep_order=True,
                features=m_sig.inputs,
                statement_params=self.m_statement_params,
            )
            mock_invoke_method.assert_called_once_with(
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                input_df=m_df,
                input_args=['"input"'],
                partition_column=partition_column,
                returns=[("output", spt.FloatType(), '"output"')],
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                is_partitioned=True,
                explain_case_sensitive=False,
                params=None,
            )
            mock_convert_to_df.assert_called_once_with(
                m_df, features=m_sig.outputs, statement_params=self.m_statement_params
            )

    def test_invoke_method_table_function_snowpark_partitioned_without_partition_column(self) -> None:
        """Snowpark input, partitioned, no partition_column: should drop input cols."""
        m_sig = _DUMMY_SIG["predict_table"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("_statement_params", None)
        m_df.__setattr__("columns", ["COL1", "COL2"])
        m_df.add_mock_with_columns(col_names=[], values=[])
        m_df.add_mock_drop("COL1", "COL2")
        with (
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_from_df") as mock_convert_from_df,
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ) as mock_validate_snowpark_data,
            mock.patch.object(
                self.m_ops._model_version_client, "invoke_table_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_to_df") as mock_convert_to_df,
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value,
                signature=m_sig,
                X=cast(DataFrame, m_df),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                is_partitioned=True,
                explain_case_sensitive=False,
            )
            mock_convert_from_df.assert_not_called()
            mock_validate_snowpark_data.assert_called_once_with(m_df, m_sig.inputs, strict=False)
            mock_invoke_method.assert_called_once_with(
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                input_df=m_df,
                input_args=["INPUT"],
                partition_column=None,
                returns=[("output", spt.FloatType(), "OUTPUT")],
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                is_partitioned=True,
                explain_case_sensitive=False,
                params=None,
            )
            mock_convert_to_df.assert_not_called()
            m_df.finalize()

    def test_invoke_method_table_function_snowpark_partitioned_with_partition_column(self) -> None:
        """Snowpark input, partitioned, with partition_column: should drop input cols, keep partition col."""
        m_sig = _DUMMY_SIG["predict_table"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("_statement_params", None)
        m_df.__setattr__("columns", ["COL1", "COL2", "PARTITION_COLUMN"])
        m_df.add_mock_with_columns(col_names=[], values=[])
        m_df.add_mock_drop("COL1", "COL2")
        partition_column = sql_identifier.SqlIdentifier("PARTITION_COLUMN")
        with (
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_from_df") as mock_convert_from_df,
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ) as mock_validate_snowpark_data,
            mock.patch.object(
                self.m_ops._model_version_client, "invoke_table_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_to_df") as mock_convert_to_df,
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value,
                signature=m_sig,
                X=cast(DataFrame, m_df),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                partition_column=partition_column,
                statement_params=self.m_statement_params,
                is_partitioned=True,
                explain_case_sensitive=False,
            )
            mock_convert_from_df.assert_not_called()
            mock_validate_snowpark_data.assert_called_once_with(m_df, m_sig.inputs, strict=False)
            mock_invoke_method.assert_called_once_with(
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                input_df=m_df,
                input_args=["INPUT"],
                partition_column=partition_column,
                returns=[("output", spt.FloatType(), "OUTPUT")],
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                is_partitioned=True,
                explain_case_sensitive=False,
                params=None,
            )
            # Snowpark DF input should NOT convert to pandas
            mock_convert_to_df.assert_not_called()
            # Verify that the expected drop() was called on the result DataFrame
            m_df.finalize()

    def test_invoke_method_table_function_snowpark_not_partitioned_with_partition_column(self) -> None:
        """Snowpark input, not partitioned, with partition_column: should keep input cols."""
        m_sig = _DUMMY_SIG["predict_table"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("_statement_params", None)
        m_df.__setattr__("columns", ["COL1", "COL2", "PARTITION_COLUMN"])
        m_df.add_mock_with_columns(col_names=[], values=[])
        # No add_mock_drop — input cols should NOT be dropped
        partition_column = sql_identifier.SqlIdentifier("PARTITION_COLUMN")
        with (
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_from_df") as mock_convert_from_df,
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ) as mock_validate_snowpark_data,
            mock.patch.object(
                self.m_ops._model_version_client, "invoke_table_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_to_df") as mock_convert_to_df,
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value,
                signature=m_sig,
                X=cast(DataFrame, m_df),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                partition_column=partition_column,
                statement_params=self.m_statement_params,
                is_partitioned=False,
                explain_case_sensitive=False,
            )
            mock_convert_from_df.assert_not_called()
            mock_validate_snowpark_data.assert_called_once_with(m_df, m_sig.inputs, strict=False)
            mock_invoke_method.assert_called_once_with(
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                input_df=m_df,
                input_args=["INPUT"],
                partition_column=partition_column,
                returns=[("output", spt.FloatType(), "OUTPUT")],
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                is_partitioned=False,
                explain_case_sensitive=False,
                params=None,
            )
            mock_convert_to_df.assert_not_called()

    def test_invoke_method_service(self) -> None:
        m_sig = _DUMMY_SIG["predict"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("columns", ["COL1", "COL2"])
        m_df.add_mock_with_columns(col_names=[], values=[])
        with (
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_from_df") as mock_convert_from_df,
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ) as mock_validate_snowpark_data,
            mock.patch.object(
                self.m_ops._service_client, "invoke_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_to_df") as mock_convert_to_df,
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                signature=m_sig,
                X=cast(DataFrame, m_df),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                statement_params=self.m_statement_params,
            )
            mock_convert_from_df.assert_not_called()
            mock_validate_snowpark_data.assert_called_once_with(m_df, m_sig.inputs, strict=False)

            mock_invoke_method.assert_called_once_with(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                input_df=m_df,
                input_args=["INPUT"],
                returns=[("output", spt.FloatType(), "OUTPUT")],
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                statement_params=self.m_statement_params,
                params=None,
                unpack_object=True,
            )
            mock_convert_to_df.assert_not_called()

    def test_invoke_method_service_table_function(self) -> None:
        m_sig = _DUMMY_SIG["predict_table"]
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("columns", ["COL1", "COL2", "PARTITION_COL"])
        m_df.add_mock_with_columns(col_names=[], values=[]).add_mock_drop("COL1", "COL2")
        with (
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ),
            mock.patch.object(
                self.m_ops._service_client, "invoke_table_function_method", return_value=m_df
            ) as mock_invoke_table_function_method,
            mock.patch.object(self.m_ops._service_client, "invoke_function_method") as mock_invoke_function_method,
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value,
                signature=m_sig,
                X=cast(DataFrame, m_df),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                partition_column=sql_identifier.SqlIdentifier("PARTITION_COL"),
                statement_params=self.m_statement_params,
                is_partitioned=True,
            )

            mock_invoke_function_method.assert_not_called()
            mock_invoke_table_function_method.assert_called_once_with(
                method_name=sql_identifier.SqlIdentifier("PREDICT_TABLE"),
                input_df=m_df,
                input_args=mock.ANY,
                partition_column=sql_identifier.SqlIdentifier("PARTITION_COL"),
                returns=mock.ANY,
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                statement_params=self.m_statement_params,
                is_partitioned=True,
                explain_case_sensitive=False,
                params=None,
            )

    def test_invoke_method_with_params(self) -> None:
        """Test that method parameters are correctly passed through invoke_method."""
        # Create a signature with params
        m_sig = model_signature.ModelSignature(
            inputs=[
                model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input"),
            ],
            outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
            params=[
                model_signature.ParamSpec(name="temperature", dtype=model_signature.DataType.FLOAT, default_value=1.0),
                model_signature.ParamSpec(name="top_k", dtype=model_signature.DataType.INT64, default_value=10),
                model_signature.ParamSpec(
                    name="message", dtype=model_signature.DataType.STRING, default_value="default"
                ),
            ],
        )
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("columns", ["COL1", "COL2"])
        m_df.add_mock_with_columns(col_names=[], values=[])

        with (
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_from_df") as mock_convert_from_df,
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ) as mock_validate_snowpark_data,
            mock.patch.object(
                self.m_ops._model_version_client, "invoke_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_to_df") as mock_convert_to_df,
        ):
            # Pass runtime params that override defaults
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                signature=m_sig,
                X=cast(DataFrame, m_df),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                params={"temperature": 0.7, "message": "it's a test"},  # Override some defaults
            )
            mock_convert_from_df.assert_not_called()
            mock_validate_snowpark_data.assert_called_once_with(m_df, m_sig.inputs, strict=False)

            # Verify parameters were passed correctly
            mock_invoke_method.assert_called_once()
            call_kwargs = mock_invoke_method.call_args.kwargs
            self.assertEqual(call_kwargs["method_name"], sql_identifier.SqlIdentifier("PREDICT"))
            self.assertEqual(call_kwargs["input_df"], m_df)
            self.assertEqual(call_kwargs["input_args"], ["INPUT"])

            # Check parameters: should have all three params with overrides applied
            parameters = call_kwargs["params"]
            self.assertIsNotNone(parameters)
            self.assertEqual(len(parameters), 3)

            # Convert to dict for easier assertion
            params_dict = {param_name.identifier(): param_value for param_name, param_value in parameters}
            self.assertEqual(params_dict["TEMPERATURE"], 0.7)  # Overridden
            self.assertEqual(params_dict["TOP_K"], 10)  # Default
            self.assertEqual(params_dict["MESSAGE"], "it's a test")  # Overridden with single quote

            mock_convert_to_df.assert_not_called()

    def test_invoke_method_service_with_params(self) -> None:
        """Test that method parameters are correctly passed through invoke_method for service invocation."""
        # Create a signature with params
        m_sig = model_signature.ModelSignature(
            inputs=[
                model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input"),
            ],
            outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
            params=[
                model_signature.ParamSpec(name="temperature", dtype=model_signature.DataType.FLOAT, default_value=1.0),
                model_signature.ParamSpec(name="top_k", dtype=model_signature.DataType.INT64, default_value=10),
                model_signature.ParamSpec(
                    name="message", dtype=model_signature.DataType.STRING, default_value="default"
                ),
            ],
        )
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("columns", ["COL1", "COL2"])
        m_df.add_mock_with_columns(col_names=[], values=[])

        with (
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_from_df") as mock_convert_from_df,
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ) as mock_validate_snowpark_data,
            mock.patch.object(
                self.m_ops._service_client, "invoke_function_method", return_value=m_df
            ) as mock_invoke_method,
            mock.patch.object(snowpark_handler.SnowparkDataFrameHandler, "convert_to_df") as mock_convert_to_df,
        ):
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                signature=m_sig,
                X=cast(DataFrame, m_df),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                statement_params=self.m_statement_params,
                params={"temperature": 0.5},
            )
            mock_convert_from_df.assert_not_called()
            mock_validate_snowpark_data.assert_called_once_with(m_df, m_sig.inputs, strict=False)

            # Verify parameters were passed correctly to service client
            mock_invoke_method.assert_called_once()
            call_kwargs = mock_invoke_method.call_args.kwargs
            parameters = call_kwargs["params"]
            self.assertIsNotNone(parameters)
            self.assertEqual(len(parameters), 3)

            param_name, param_value = parameters[0]
            self.assertEqual(param_name.identifier(), "TEMPERATURE")
            self.assertEqual(param_value, 0.5)

            param_name, param_value = parameters[1]
            self.assertEqual(param_name.identifier(), "TOP_K")
            self.assertEqual(param_value, 10)

            param_name, param_value = parameters[2]
            self.assertEqual(param_name.identifier(), "MESSAGE")
            self.assertEqual(param_value, "default")

            mock_convert_to_df.assert_not_called()

    def test_invoke_method_with_unknown_param(self) -> None:
        """Test that invoke_method raises an error when unknown params are provided."""
        m_sig = model_signature.ModelSignature(
            inputs=[
                model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input"),
            ],
            outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
            params=[
                model_signature.ParamSpec(name="temperature", dtype=model_signature.DataType.FLOAT, default_value=1.0),
            ],
        )
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("columns", ["COL1", "COL2"])
        m_df.add_mock_with_columns(col_names=[], values=[])

        with (
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ),
        ):
            with self.assertRaisesRegex(
                exceptions.SnowflakeMLException,
                r"Unknown parameter\(s\): \['unknown_param'\].*Valid parameters are: \['temperature'\]",
            ):
                self.m_ops.invoke_method(
                    method_name=sql_identifier.SqlIdentifier("PREDICT"),
                    method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                    signature=m_sig,
                    X=cast(DataFrame, m_df),
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("V1"),
                    statement_params=self.m_statement_params,
                    params={"unknown_param": 0.5},
                )

    def test_invoke_method_with_invalid_param_type(self) -> None:
        """Test that invoke_method raises an error when param value has incompatible type."""
        m_sig = model_signature.ModelSignature(
            inputs=[
                model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input"),
            ],
            outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
            params=[
                model_signature.ParamSpec(name="temperature", dtype=model_signature.DataType.FLOAT, default_value=1.0),
            ],
        )
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("columns", ["COL1", "COL2"])
        m_df.add_mock_with_columns(col_names=[], values=[])

        with (
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ),
        ):
            with self.assertRaisesRegex(
                exceptions.SnowflakeMLException,
                r"not compatible with dtype",
            ):
                self.m_ops.invoke_method(
                    method_name=sql_identifier.SqlIdentifier("PREDICT"),
                    method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                    signature=m_sig,
                    X=cast(DataFrame, m_df),
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("V1"),
                    statement_params=self.m_statement_params,
                    params={"temperature": "not_a_float"},  # String cannot be converted to float
                )

    def test_invoke_method_with_params_but_no_signature_params(self) -> None:
        """Test that invoke_method raises an error when params provided but signature has none."""
        m_sig = model_signature.ModelSignature(
            inputs=[
                model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input"),
            ],
            outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
            # No params in signature
        )
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("columns", ["COL1", "COL2"])
        m_df.add_mock_with_columns(col_names=[], values=[])

        with (
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ),
        ):
            with self.assertRaisesRegex(
                exceptions.SnowflakeMLException,
                r"Parameters were provided.*but this method does not accept any parameters",
            ):
                self.m_ops.invoke_method(
                    method_name=sql_identifier.SqlIdentifier("PREDICT"),
                    method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                    signature=m_sig,
                    X=cast(DataFrame, m_df),
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("V1"),
                    statement_params=self.m_statement_params,
                    params={"temperature": 0.5},
                )

    def test_invoke_method_with_case_insensitive_param_matching(self) -> None:
        """Test that param names are matched case-insensitively."""
        m_sig = model_signature.ModelSignature(
            inputs=[
                model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input"),
            ],
            outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
            params=[
                model_signature.ParamSpec(name="temperature", dtype=model_signature.DataType.FLOAT, default_value=1.0),
            ],
        )
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("columns", ["INPUT"])
        m_df.add_mock_with_columns(col_names=[], values=[])

        with (
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ),
            mock.patch.object(
                snowpark_handler.SnowparkDataFrameHandler,
                "convert_to_df",
            ) as mock_convert_to_df,
            mock.patch.object(
                self.m_ops._model_version_client,
                "invoke_function_method",
                return_value=cast(DataFrame, m_df),
            ) as mock_invoke_method,
        ):
            # User provides "TEMPERATURE" (upper case), signature has "temperature" (lower case)
            self.m_ops.invoke_method(
                method_name=sql_identifier.SqlIdentifier("PREDICT"),
                method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                signature=m_sig,
                X=cast(DataFrame, m_df),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
                params={"TEMPERATURE": 0.5},  # Upper case should match "temperature"
            )
            mock_invoke_method.assert_called_once()
            call_kwargs = mock_invoke_method.call_args.kwargs
            parameters = call_kwargs["params"]
            self.assertIsNotNone(parameters)
            self.assertEqual(len(parameters), 1)
            # Parameter name should use the signature's original case
            param_name, param_value = parameters[0]
            self.assertEqual(param_name.identifier(), "TEMPERATURE")
            self.assertEqual(param_value, 0.5)
            mock_convert_to_df.assert_not_called()

    def test_invoke_method_with_duplicate_params_different_cases(self) -> None:
        """Test that duplicate params with different cases raises an error."""
        m_sig = model_signature.ModelSignature(
            inputs=[
                model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input"),
            ],
            outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
            params=[
                model_signature.ParamSpec(name="temperature", dtype=model_signature.DataType.FLOAT, default_value=1.0),
            ],
        )
        m_df = mock_data_frame.MockDataFrame()
        m_df.__setattr__("columns", ["COL1", "COL2"])
        m_df.add_mock_with_columns(col_names=[], values=[])

        with (
            mock.patch.object(
                model_signature,
                "_validate_snowpark_data",
                return_value=model_signature.SnowparkIdentifierRule.NORMALIZED,
            ),
        ):
            with self.assertRaisesRegex(
                exceptions.SnowflakeMLException,
                r"Duplicate parameter\(s\) provided with different cases.*case-insensitive",
            ):
                self.m_ops.invoke_method(
                    method_name=sql_identifier.SqlIdentifier("PREDICT"),
                    method_function_type=model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
                    signature=m_sig,
                    X=cast(DataFrame, m_df),
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("V1"),
                    statement_params=self.m_statement_params,
                    params={"temperature": 0.5, "TEMPERATURE": 0.7},  # Duplicate with different cases
                )

    def test_get_comment_1(self) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="v1",
                comment="This is a comment",
                model_name="MODEL",
                is_default_version=True,
            ),
        ]
        with mock.patch.object(self.m_ops._model_client, "show_models", return_value=m_list_res) as mock_show_models:
            res = self.m_ops.get_comment(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(res, "This is a comment")
            mock_show_models.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )

    def test_get_comment_2(self) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="V1",
                comment="This is a comment",
                model_name="MODEL",
                database_name="TEMP",
                schema_name="test",
                default_version_name="V1",
            ),
        ]
        with mock.patch.object(
            self.m_ops._model_client, "show_versions", return_value=m_list_res
        ) as mock_show_versions:
            res = self.m_ops.get_comment(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(res, "This is a comment")
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )

    def test_set_comment_1(self) -> None:
        with mock.patch.object(self.m_ops._model_client, "set_comment") as mock_set_comment:
            self.m_ops.set_comment(
                comment="This is a comment",
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )
            mock_set_comment.assert_called_once_with(
                comment="This is a comment",
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )

    def test_set_comment_2(self) -> None:
        with mock.patch.object(self.m_ops._model_version_client, "set_comment") as mock_set_comment:
            self.m_ops.set_comment(
                comment="This is a comment",
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )
            mock_set_comment.assert_called_once_with(
                comment="This is a comment",
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )

    def test_get_default_version(self) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="MODEL",
                comment="This is a comment",
                model_name="MODEL",
                database_name="TEMP",
                schema_name="test",
                default_version_name="v1",
            ),
        ]
        with mock.patch.object(self.m_ops._model_client, "show_models", return_value=m_list_res) as mock_show_models:
            res = self.m_ops.get_default_version(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(res, sql_identifier.SqlIdentifier("v1", case_sensitive=True))
            mock_show_models.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )

    def test_get_model_owner(self) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="MODEL",
                comment="This is a comment",
                model_name="MODEL",
                database_name="TEMP",
                schema_name="test",
                default_version_name="v1",
                owner="PROD_OWNER",
            ),
        ]
        with mock.patch.object(self.m_ops._model_client, "show_models", return_value=m_list_res) as mock_show_models:
            res = self.m_ops.get_model_owner(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(res, sql_identifier.SqlIdentifier("PROD_OWNER", case_sensitive=False))
            mock_show_models.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )

    @parameterized.parameters(  # type: ignore[misc]
        ("APP-INF-SNF_FRDM_DATA_SCIENCE",),
        ("APP INF ROLE",),
        ("123ROLE",),
    )
    def test_get_model_owner_quoted_role(self, stored_role: str) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="MODEL",
                comment="This is a comment",
                model_name="MODEL",
                database_name="TEMP",
                schema_name="test",
                default_version_name="v1",
                owner=stored_role,
            ),
        ]
        with mock.patch.object(self.m_ops._model_client, "show_models", return_value=m_list_res):
            res = self.m_ops.get_model_owner(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(res, sql_identifier.SqlIdentifier(stored_role, case_sensitive=True))

    def test_system_aliases(self) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="v1",
                comment="This is a comment",
                model_name="MODEL",
                aliases=json.dumps(["FIRST", "DEFAULT"]),
            ),
            Row(
                created_on="06/01",
                name="v2",
                comment="This is a comment",
                model_name="MODEL",
                aliases=json.dumps(["LAST"]),
            ),
        ]
        with mock.patch.object(
            self.m_ops._model_client, "show_versions", return_value=m_list_res
        ) as mock_show_versions:
            res = self.m_ops.get_version_by_alias(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                alias_name=sql_identifier.SqlIdentifier("FIRST"),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(res, sql_identifier.SqlIdentifier("v1", case_sensitive=True))

            res = self.m_ops.get_version_by_alias(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                alias_name=sql_identifier.SqlIdentifier("LAST"),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(res, sql_identifier.SqlIdentifier("v2", case_sensitive=True))
            self.assertEqual(mock_show_versions.call_count, 2)

    def test_get_version_by_alias_exact_match_only(self) -> None:
        """Test that partial matches are rejected and only exact matches work."""
        m_list_res = [
            Row(
                created_on="06/01",
                name="v1",
                comment="This is a comment",
                model_name="MODEL",
                aliases=json.dumps(["Production", "DEFAULT"]),
            ),
        ]
        with mock.patch.object(
            self.m_ops._model_client, "show_versions", return_value=m_list_res
        ) as mock_show_versions:
            # Exact match should work
            res = self.m_ops.get_version_by_alias(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                alias_name=sql_identifier.SqlIdentifier("Production"),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(res, sql_identifier.SqlIdentifier("v1", case_sensitive=True))

            # Partial match should NOT work
            res = self.m_ops.get_version_by_alias(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                alias_name=sql_identifier.SqlIdentifier("P"),
                statement_params=self.m_statement_params,
            )
            self.assertIsNone(res)

            self.assertEqual(mock_show_versions.call_count, 2)

    def test_get_version_by_alias_case_insensitive(self) -> None:
        """Test that alias matching follows Snowflake identifier semantics."""
        m_list_res = [
            Row(
                created_on="06/01",
                name="v1",
                comment="This is a comment",
                model_name="MODEL",
                aliases=json.dumps(["Production", "DEFAULT", "Staging"]),
            ),
        ]
        with mock.patch.object(self.m_ops._model_client, "show_versions", return_value=m_list_res):
            # Test case-insensitive matching for unquoted identifiers
            res = self.m_ops.get_version_by_alias(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                alias_name=sql_identifier.SqlIdentifier("production"),  # lowercase should match "Production"
                statement_params=self.m_statement_params,
            )
            self.assertIsNotNone(res, "Unquoted identifiers should be case-insensitive")
            self.assertEqual(res, sql_identifier.SqlIdentifier("v1", case_sensitive=True))

    def test_get_version_by_alias_quoted_identifiers(self) -> None:
        """Test that quoted identifiers are case-sensitive and exact match only."""
        m_list_res = [
            Row(
                created_on="06/01",
                name="v1",
                comment="This is a comment",
                model_name="MODEL",
                aliases=json.dumps(['"production"', '"Staging"', "DEFAULT"]),
            ),
            Row(
                created_on="06/02",
                name="v2",
                comment="This is a comment",
                model_name="MODEL",
                aliases=json.dumps(['"Production"']),
            ),
        ]
        with mock.patch.object(self.m_ops._model_client, "show_versions", return_value=m_list_res):
            # Quoted identifier - exact case match should work
            res = self.m_ops.get_version_by_alias(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                alias_name=sql_identifier.SqlIdentifier('"production"'),
                statement_params=self.m_statement_params,
            )
            self.assertIsNotNone(res, "Quoted identifier with exact case should match")
            self.assertEqual(res, sql_identifier.SqlIdentifier("v1", case_sensitive=True))

            # Quoted identifier - case-sensitive match with different case matches different version
            res = self.m_ops.get_version_by_alias(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                alias_name=sql_identifier.SqlIdentifier('"Production"'),
                statement_params=self.m_statement_params,
            )
            self.assertIsNotNone(res, "Quoted identifier 'Production' should match v2")
            self.assertEqual(res, sql_identifier.SqlIdentifier("v2", case_sensitive=True))

            # Unquoted identifier should NOT match quoted lowercase identifier
            res = self.m_ops.get_version_by_alias(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                alias_name=sql_identifier.SqlIdentifier("production"),  # Unquoted normalizes to PRODUCTION
                statement_params=self.m_statement_params,
            )
            self.assertIsNone(res, "Unquoted 'production' should not match quoted identifier")

            # Unquoted identifier should match unquoted identifier (case-insensitive)
            res = self.m_ops.get_version_by_alias(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                alias_name=sql_identifier.SqlIdentifier("default"),
                statement_params=self.m_statement_params,
            )
            self.assertIsNotNone(res, "Unquoted 'default' should match 'DEFAULT'")
            self.assertEqual(res, sql_identifier.SqlIdentifier("v1", case_sensitive=True))

    def test_set_default_version_1(self) -> None:
        m_list_res = [
            Row(
                created_on="06/01",
                name="v1",
                comment="This is a comment",
                model_name="MODEL",
                is_default_version=True,
            ),
        ]
        with (
            mock.patch.object(self.m_ops._model_client, "show_versions", return_value=m_list_res) as mock_show_versions,
            mock.patch.object(self.m_ops._model_version_client, "set_default_version") as mock_set_default_version,
        ):
            self.m_ops.set_default_version(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                validate_result=False,
                statement_params=self.m_statement_params,
            )
            mock_set_default_version.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )

    def test_set_default_version_2(self) -> None:
        with (
            mock.patch.object(self.m_ops._model_client, "show_versions", return_value=[]) as mock_show_versions,
            mock.patch.object(self.m_ops._model_version_client, "set_default_version") as mock_set_default_version,
        ):
            with self.assertRaisesRegex(
                ValueError, "You cannot set version V1 as default version as it does not exist."
            ):
                self.m_ops.set_default_version(
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("V1"),
                    statement_params=self.m_statement_params,
                )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                validate_result=False,
                statement_params=self.m_statement_params,
            )
            mock_set_default_version.assert_not_called()

    def test_delete_model_or_version_1(self) -> None:
        with mock.patch.object(
            self.m_ops._model_client,
            "drop_model",
        ) as mock_drop_model:
            self.m_ops.delete_model_or_version(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )
            mock_drop_model.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )

    def test_delete_model_or_version_2(self) -> None:
        with mock.patch.object(
            self.m_ops._model_version_client,
            "drop_version",
        ) as mock_drop_version:
            self.m_ops.delete_model_or_version(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V2"),
                statement_params=self.m_statement_params,
            )
            mock_drop_version.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V2"),
                statement_params=self.m_statement_params,
            )

    def test_rename(self) -> None:
        with mock.patch.object(
            self.m_ops._model_client,
            "rename",
        ) as mock_rename:
            self.m_ops.rename(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                new_model_db=None,
                new_model_schema=None,
                new_model_name=sql_identifier.SqlIdentifier("MODEL2"),
                statement_params=self.m_statement_params,
            )
            mock_rename.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                new_model_db=None,
                new_model_schema=None,
                new_model_name=sql_identifier.SqlIdentifier("MODEL2"),
                statement_params=self.m_statement_params,
            )

    def test_rename_fully_qualified_name(self) -> None:
        with mock.patch.object(
            self.m_ops._model_client,
            "rename",
        ) as mock_rename:
            self.m_ops.rename(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                new_model_db=sql_identifier.SqlIdentifier("TEMP"),
                new_model_schema=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                new_model_name=sql_identifier.SqlIdentifier("MODEL2"),
                statement_params=self.m_statement_params,
            )
            mock_rename.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                new_model_db=sql_identifier.SqlIdentifier("TEMP"),
                new_model_schema=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                new_model_name=sql_identifier.SqlIdentifier("MODEL2"),
                statement_params=self.m_statement_params,
            )

    def test_match_model_spec_with_sql_functions(self) -> None:
        with self.assertRaises(AssertionError):
            model_ops.ModelOperator._match_model_spec_with_sql_functions(
                [sql_identifier.SqlIdentifier("ABC")], ["predict"]
            )

        with self.assertRaises(AssertionError):
            self.assertDictEqual(
                {},
                model_ops.ModelOperator._match_model_spec_with_sql_functions([], ["predict"]),
            )

        self.assertDictEqual(
            {sql_identifier.SqlIdentifier("PREDICT"): "predict"},
            model_ops.ModelOperator._match_model_spec_with_sql_functions(
                [sql_identifier.SqlIdentifier("PREDICT")], ["predict"]
            ),
        )

        self.assertDictEqual(
            {sql_identifier.SqlIdentifier('"predict"'): "predict"},
            model_ops.ModelOperator._match_model_spec_with_sql_functions(
                [sql_identifier.SqlIdentifier('"predict"')], ["predict"]
            ),
        )

        self.assertDictEqual(
            {sql_identifier.SqlIdentifier('"predict"'): "predict", sql_identifier.SqlIdentifier("PREDICT"): "PREDICT"},
            model_ops.ModelOperator._match_model_spec_with_sql_functions(
                [sql_identifier.SqlIdentifier("PREDICT"), sql_identifier.SqlIdentifier('"predict"')],
                ["predict", "PREDICT"],
            ),
        )

    def test_get_functions(self) -> None:
        m_spec = {
            "signatures": {
                "predict": _DUMMY_SIG["predict"].to_dict(),
                "predict_table": _DUMMY_SIG["predict_table"].to_dict(),
            }
        }
        m_show_versions_result = [Row(model_spec=yaml.safe_dump(m_spec))]
        m_show_functions_result = [
            Row(name="predict", return_type="NUMBER"),
            Row(name="predict_table", return_type="TABLE (RESULTS VARCHAR)"),
        ]
        with (
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                return_value=m_show_versions_result,
            ) as mock_show_versions,
            mock.patch.object(
                self.m_ops._model_version_client, "show_functions", return_value=m_show_functions_result
            ) as mock_show_functions,
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                return_value=cast(model_meta_schema.ModelMetadataDict, m_spec),
            ) as mock_validate_model_metadata,
        ):
            result = self.m_ops.get_functions(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                check_model_details=True,
                statement_params={**self.m_statement_params, "SHOW_MODEL_DETAILS_IN_SHOW_VERSIONS_IN_MODEL": True},
            )
            mock_show_functions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )
            mock_validate_model_metadata.assert_called_once_with(m_spec)

            function_info_by_method = {f["target_method"]: f for f in result}
            # "NUMBER" is a native scalar return -> value returned directly (not packed in an OBJECT).
            self.assertEqual(
                function_info_by_method["predict"]["target_method_function_type"],
                model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
            )
            self.assertFalse(function_info_by_method["predict"]["is_object_output"])
            # A TABLE (...) return type is a table function.
            self.assertEqual(
                function_info_by_method["predict_table"]["target_method_function_type"],
                model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value,
            )

    def _patch_adapter_lineage(self, source_objects: list[dict[str, str]]) -> Any:
        trace_df = mock.Mock()
        trace_df.collect.return_value = [Row(SOURCE_OBJECT=json.dumps(obj)) for obj in source_objects]
        mock_lineage = mock.Mock()
        mock_lineage.trace.return_value = trace_df
        return mock.patch.object(self.m_ops._session, "lineage", mock_lineage, create=True)

    def _peft_adapter_spec(self, *, pin_name: str = 'TEMP."test".PIN') -> dict[str, object]:
        return {
            "signatures": {},
            "model_type": "peft_adapter",
            "models": {
                "model": {
                    "options": {
                        "base_model_name": pin_name,
                        "base_model_version": "V1",
                    }
                }
            },
        }

    def _peft_pin_spec(self) -> dict[str, object]:
        return {
            "signatures": {"__call__": _DUMMY_SIG["predict"].to_dict()},
            "model_type": "huggingface_pipeline",
            "models": {},
        }

    def _call_get_functions(self) -> list[model_manifest_schema.ModelFunctionInfo]:
        return self.m_ops.get_functions(
            database_name=sql_identifier.SqlIdentifier("TEMP"),
            schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
            model_name=sql_identifier.SqlIdentifier("MODEL"),
            version_name=sql_identifier.SqlIdentifier("V1"),
            statement_params=self.m_statement_params,
        )

    def test_get_functions_peft_adapter_uses_pin_signatures(self) -> None:
        pin_call_sig = _DUMMY_SIG["predict"]
        adapter_spec = self._peft_adapter_spec()
        pin_spec = self._peft_pin_spec()
        adapter_show_versions = [Row(model_spec=yaml.safe_dump(adapter_spec))]
        pin_show_versions = [Row(model_spec=yaml.safe_dump(pin_spec))]
        show_functions_result = [Row(name="__CALL__", return_type="OBJECT")]

        def show_versions_side_effect(*args: object, **kwargs: object) -> list[Row]:
            model_name = kwargs["model_name"]
            assert isinstance(model_name, sql_identifier.SqlIdentifier)
            if model_name.identifier() == "PIN":
                return pin_show_versions
            return adapter_show_versions

        with (
            self._patch_adapter_lineage([]),
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                autospec=True,
                side_effect=show_versions_side_effect,
            ) as mock_show_versions,
            mock.patch.object(
                self.m_ops._model_version_client,
                "show_functions",
                autospec=True,
                return_value=show_functions_result,
            ),
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                autospec=True,
                side_effect=lambda *args: args[-1],
            ),
        ):
            result = self._call_get_functions()

        self.assertLen(result, 1)
        self.assertEqual(result[0]["target_method"], "__call__")
        self.assertEqual(result[0]["signature"], pin_call_sig)
        self.assertEqual(
            result[0]["target_method_function_type"],
            model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
        )
        self.assertTrue(result[0]["is_object_output"])
        pin_calls = [
            call for call in mock_show_versions.call_args_list if call.kwargs["model_name"].identifier() == "PIN"
        ]
        self.assertLen(pin_calls, 1)
        self.assertEqual(pin_calls[0].kwargs["version_name"], sql_identifier.SqlIdentifier("V1"))

    def test_get_functions_peft_adapter_lineage_pin_survives_blob_rename(self) -> None:
        adapter_spec = self._peft_adapter_spec(pin_name='TEMP."test".PIN')
        pin_spec = self._peft_pin_spec()
        renamed_source = {
            "domain": "MODEL",
            "name": 'TEMP."test".RENAMED_PIN',
            "version": "V1",
            "status": "ACTIVE",
        }

        def show_versions_side_effect(*args: object, **kwargs: object) -> list[Row]:
            model_name = kwargs["model_name"]
            assert isinstance(model_name, sql_identifier.SqlIdentifier)
            ident = model_name.identifier()
            if ident == "PIN":
                raise AssertionError("stale blob option pin name must not be fetched")
            if ident == "RENAMED_PIN":
                return [Row(model_spec=yaml.safe_dump(pin_spec))]
            return [Row(model_spec=yaml.safe_dump(adapter_spec))]

        with (
            self._patch_adapter_lineage([renamed_source]) as mock_lineage,
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                autospec=True,
                side_effect=show_versions_side_effect,
            ) as mock_show_versions,
            mock.patch.object(
                self.m_ops._model_version_client,
                "show_functions",
                autospec=True,
                return_value=[Row(name="__CALL__", return_type="OBJECT")],
            ),
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                autospec=True,
                side_effect=lambda *args: args[-1],
            ),
        ):
            result = self._call_get_functions()

        self.assertLen(result, 1)
        self.assertEqual(result[0]["target_method"], "__call__")
        self.assertEqual(result[0]["signature"], _DUMMY_SIG["predict"])
        renamed_calls = [
            call
            for call in mock_show_versions.call_args_list
            if call.kwargs["model_name"].identifier() == "RENAMED_PIN"
        ]
        self.assertLen(renamed_calls, 1)
        mock_lineage.trace.assert_called_once()
        self.assertEqual(mock_lineage.trace.call_args.kwargs["direction"], "upstream")
        self.assertEqual(mock_lineage.trace.call_args.kwargs["distance"], 1)
        self.assertEqual(mock_lineage.trace.call_args.kwargs["object_version"], "V1")

    def test_get_functions_peft_adapter_masked_pin_does_not_use_blob_options(self) -> None:
        adapter_spec = self._peft_adapter_spec()
        masked_source = {
            "domain": "MODEL",
            "name": 'TEMP."test".PIN',
            "version": "V1",
            "status": "MASKED",
        }

        def show_versions_side_effect(*args: object, **kwargs: object) -> list[Row]:
            model_name = kwargs["model_name"]
            assert isinstance(model_name, sql_identifier.SqlIdentifier)
            if model_name.identifier() == "PIN":
                raise AssertionError("MASKED lineage pin must not fall back to blob options")
            return [Row(model_spec=yaml.safe_dump(adapter_spec))]

        with (
            self._patch_adapter_lineage([masked_source]),
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                autospec=True,
                side_effect=show_versions_side_effect,
            ),
            mock.patch.object(
                self.m_ops._model_version_client,
                "show_functions",
                autospec=True,
                return_value=[Row(name="__CALL__", return_type="OBJECT")],
            ),
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                autospec=True,
                side_effect=lambda *args: args[-1],
            ),
        ):
            with self.assertRaisesRegex(
                exceptions.SnowflakeMLException,
                r"adapter model: catalog methods exist but method signatures could not be resolved from the pin",
            ):
                self._call_get_functions()

    def test_get_functions_peft_adapter_multiple_upstream_models_raises(self) -> None:
        adapter_spec = self._peft_adapter_spec()
        sources = [
            {
                "domain": "MODEL",
                "name": 'TEMP."test".PIN',
                "version": "V1",
                "status": "ACTIVE",
            },
            {
                "domain": "MODEL",
                "name": 'TEMP."test".OTHER',
                "version": "V1",
                "status": "ACTIVE",
            },
        ]

        def show_versions_side_effect(*args: object, **kwargs: object) -> list[Row]:
            model_name = kwargs["model_name"]
            assert isinstance(model_name, sql_identifier.SqlIdentifier)
            if model_name.identifier() in {"PIN", "OTHER"}:
                raise AssertionError("multiple upstream models must not fetch a pin spec")
            return [Row(model_spec=yaml.safe_dump(adapter_spec))]

        with (
            self._patch_adapter_lineage(sources),
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                autospec=True,
                side_effect=show_versions_side_effect,
            ),
            mock.patch.object(
                self.m_ops._model_version_client,
                "show_functions",
                autospec=True,
                return_value=[Row(name="__CALL__", return_type="OBJECT")],
            ),
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                autospec=True,
                side_effect=lambda *args: args[-1],
            ),
        ):
            with self.assertRaisesRegex(
                exceptions.SnowflakeMLException,
                r"adapter model: catalog methods exist but method signatures could not be resolved from the pin",
            ):
                self._call_get_functions()

    def test_get_functions_peft_adapter_unresolved_pin_raises(self) -> None:
        adapter_spec = {
            "signatures": {},
            "model_type": "peft_adapter",
            "models": {},
        }
        with (
            self._patch_adapter_lineage([]),
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                autospec=True,
                return_value=[Row(model_spec=yaml.safe_dump(adapter_spec))],
            ),
            mock.patch.object(
                self.m_ops._model_version_client,
                "show_functions",
                autospec=True,
                return_value=[Row(name="__CALL__", return_type="OBJECT")],
            ),
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                autospec=True,
                side_effect=lambda *args: args[-1],
            ),
        ):
            with self.assertRaisesRegex(
                exceptions.SnowflakeMLException,
                r"adapter model: catalog methods exist but method signatures could not be resolved from the pin",
            ):
                self._call_get_functions()

    def test_get_functions_peft_adapter_pin_lookup_failure_raises(self) -> None:
        adapter_spec = self._peft_adapter_spec()

        def show_versions_side_effect(*args: object, **kwargs: object) -> list[Row]:
            model_name = kwargs["model_name"]
            assert isinstance(model_name, sql_identifier.SqlIdentifier)
            if model_name.identifier() == "PIN":
                return []
            return [Row(model_spec=yaml.safe_dump(adapter_spec))]

        with (
            self._patch_adapter_lineage([]),
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                autospec=True,
                side_effect=show_versions_side_effect,
            ),
            mock.patch.object(
                self.m_ops._model_version_client,
                "show_functions",
                autospec=True,
                return_value=[Row(name="__CALL__", return_type="OBJECT")],
            ),
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                autospec=True,
                side_effect=lambda *args: args[-1],
            ),
        ):
            with self.assertRaisesRegex(
                exceptions.SnowflakeMLException,
                r"adapter model: catalog methods exist but method signatures could not be resolved from the pin",
            ):
                self._call_get_functions()

    def test_get_functions_peft_adapter_unexpected_lineage_error_propagates(self) -> None:
        adapter_spec = self._peft_adapter_spec()
        mock_lineage = mock.Mock()
        mock_lineage.trace.side_effect = RuntimeError("lineage service failed")
        with (
            mock.patch.object(self.m_ops._session, "lineage", mock_lineage, create=True),
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                autospec=True,
                return_value=[Row(model_spec=yaml.safe_dump(adapter_spec))],
            ),
            mock.patch.object(
                self.m_ops._model_version_client,
                "show_functions",
                autospec=True,
                return_value=[Row(name="__CALL__", return_type="OBJECT")],
            ),
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                autospec=True,
                side_effect=lambda *args: args[-1],
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, r"lineage service failed"):
                self._call_get_functions()

    def test_get_functions_peft_adapter_unexpected_pin_error_propagates(self) -> None:
        adapter_spec = self._peft_adapter_spec()

        def show_versions_side_effect(*args: object, **kwargs: object) -> list[Row]:
            model_name = kwargs["model_name"]
            assert isinstance(model_name, sql_identifier.SqlIdentifier)
            if model_name.identifier() == "PIN":
                raise RuntimeError("unexpected pin failure")
            return [Row(model_spec=yaml.safe_dump(adapter_spec))]

        with (
            self._patch_adapter_lineage([]),
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                autospec=True,
                side_effect=show_versions_side_effect,
            ),
            mock.patch.object(
                self.m_ops._model_version_client,
                "show_functions",
                autospec=True,
                return_value=[Row(name="__CALL__", return_type="OBJECT")],
            ),
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                autospec=True,
                side_effect=lambda *args: args[-1],
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, r"unexpected pin failure"):
                self._call_get_functions()

    def test_get_functions_peft_adapter_catalog_signature_mismatch_raises(self) -> None:
        adapter_spec = self._peft_adapter_spec()
        pin_spec = self._peft_pin_spec()

        def show_versions_side_effect(*args: object, **kwargs: object) -> list[Row]:
            model_name = kwargs["model_name"]
            assert isinstance(model_name, sql_identifier.SqlIdentifier)
            if model_name.identifier() == "PIN":
                return [Row(model_spec=yaml.safe_dump(pin_spec))]
            return [Row(model_spec=yaml.safe_dump(adapter_spec))]

        with (
            self._patch_adapter_lineage([]),
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                autospec=True,
                side_effect=show_versions_side_effect,
            ),
            mock.patch.object(
                self.m_ops._model_version_client,
                "show_functions",
                autospec=True,
                return_value=[
                    Row(name="__CALL__", return_type="OBJECT"),
                    Row(name="PREDICT", return_type="NUMBER"),
                ],
            ),
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                autospec=True,
                side_effect=lambda *args: args[-1],
            ),
        ):
            with self.assertRaisesRegex(
                exceptions.SnowflakeMLException,
                r"adapter model: catalog methods exist but method signatures could not be resolved from the pin",
            ):
                self._call_get_functions()

    @mock.patch.object(model_meta.ModelMetadata, "_validate_model_metadata", autospec=True)
    def test_get_functions_from_model_spec_v2_without_reading_stage(self, validate_model_metadata: mock.Mock) -> None:
        raw_model_spec = {
            "version": "2.0",
            "model": {
                "name": "primary",
                "type": "USER_MODEL",
                "framework": "CUSTOM_RUNTIME",
                "details": {"models": {"primary": {"model_type": "CUSTOM_RUNTIME"}}},
                "target_platforms": ["SNOWPARK_CONTAINER_SERVICES"],
            },
            "serving": {
                "functions": {
                    "predict": {
                        "env": ["python_env"],
                        "type": "FUNCTION",
                        "handler": "functions.predict.infer",
                        "signature": _DUMMY_SIG["predict"].to_dict(),
                    },
                    "predict_table": {
                        "env": ["python_env"],
                        "type": "TABLE_FUNCTION",
                        "handler": "functions.predict_table.infer",
                        "signature": _DUMMY_SIG["predict_table"].to_dict(),
                        "properties": {"is_partition": False},
                    },
                }
            },
        }
        show_versions_result = [Row(model_spec=yaml.safe_dump(raw_model_spec), runnable_in='["WAREHOUSE"]')]
        show_functions_result = [
            Row(name="predict", return_type="NUMBER"),
            Row(name="predict_table", return_type="TABLE (RESULTS VARCHAR)"),
        ]
        with (
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                autospec=True,
                return_value=show_versions_result,
            ),
            mock.patch.object(
                self.m_ops._model_version_client,
                "show_functions",
                autospec=True,
                return_value=show_functions_result,
            ),
            mock.patch.object(
                self.m_ops,
                "get_model_version_manifest",
                autospec=True,
            ) as get_model_version_manifest,
            mock.patch.object(
                self.m_ops._model_version_client,
                "get_file",
                autospec=True,
            ) as get_file,
        ):
            result = self.m_ops.get_functions(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )

        validate_model_metadata.assert_not_called()
        get_model_version_manifest.assert_not_called()
        get_file.assert_not_called()
        function_info_by_method = {function["target_method"]: function for function in result}
        self.assertEqual(function_info_by_method["predict"]["signature"], _DUMMY_SIG["predict"])
        self.assertFalse(function_info_by_method["predict_table"]["is_partitioned"])

    def test_get_functions_v2_without_warehouse_functions_uses_extension_spec(self) -> None:
        raw_model_spec = {
            "version": "2.0",
            "model": {
                "name": "primary",
                "type": "USER_MODEL",
                "framework": "CUSTOM_RUNTIME",
                "details": {"models": {"primary": {"model_type": "CUSTOM_RUNTIME"}}},
            },
            "serving": {
                "functions": {
                    "predict": {
                        "env": ["python_env"],
                        "type": "TABLE_FUNCTION",
                        "handler": "functions.predict.infer",
                        "signature": _DUMMY_SIG["predict"].to_dict(),
                    },
                }
            },
        }
        with (
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                return_value=[Row(model_spec=yaml.safe_dump(raw_model_spec))],
            ),
            mock.patch.object(self.m_ops._model_version_client, "show_functions", return_value=[]),
            mock.patch.object(self.m_ops, "get_model_version_manifest", autospec=True) as get_model_version_manifest,
        ):
            result = self.m_ops.get_functions(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )

        get_model_version_manifest.assert_not_called()
        self.assertEqual(result[0]["target_method"], "predict")
        self.assertEqual(
            result[0]["target_method_function_type"],
            model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value,
        )
        self.assertFalse(result[0]["is_object_output"])

    def test_get_functions_v2_without_warehouse_functions_reads_outputs_and_partition(self) -> None:
        predict_signature = _DUMMY_SIG["predict"].to_dict()
        predict_signature["outputs"] = [{"name": "output", "type": "OBJECT"}]
        table_signature = _DUMMY_SIG["predict_table"].to_dict()
        table_signature["outputs"] = [
            {"name": "output", "type": "FLOAT"},
            {"name": "score", "type": "FLOAT"},
        ]
        raw_model_spec = {
            "version": "2.0",
            "model": {
                "name": "primary",
                "type": "USER_MODEL",
                "framework": "CUSTOM_RUNTIME",
                "details": {"models": {"primary": {"model_type": "CUSTOM_RUNTIME"}}},
            },
            "serving": {
                "functions": {
                    "predict": {
                        "env": ["python_env"],
                        "type": "FUNCTION",
                        "handler": "functions.predict.infer",
                        "signature": predict_signature,
                    },
                    "predict_table": {
                        "env": ["python_env"],
                        "type": "TABLE_FUNCTION",
                        "handler": "functions.predict_table.infer",
                        "signature": table_signature,
                        "properties": {"is_partition": True},
                    },
                }
            },
        }
        with (
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                return_value=[Row(model_spec=yaml.safe_dump(raw_model_spec))],
            ),
            mock.patch.object(self.m_ops._model_version_client, "show_functions", return_value=[]),
            mock.patch.object(self.m_ops, "get_model_version_manifest", autospec=True) as get_model_version_manifest,
        ):
            result = self.m_ops.get_functions(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )

        get_model_version_manifest.assert_not_called()
        function_info_by_method = {function["target_method"]: function for function in result}
        self.assertEqual(function_info_by_method["predict"]["target_method_function_type"], "FUNCTION")
        self.assertTrue(function_info_by_method["predict"]["is_object_output"])
        self.assertFalse(function_info_by_method["predict"]["is_partitioned"])
        self.assertEqual(function_info_by_method["predict_table"]["target_method_function_type"], "TABLE_FUNCTION")
        self.assertTrue(function_info_by_method["predict_table"]["is_object_output"])
        self.assertTrue(function_info_by_method["predict_table"]["is_partitioned"])

    def test_get_functions_v1_without_warehouse_functions_uses_manifest(self) -> None:
        model_spec = {
            "signatures": {
                "predict": _DUMMY_SIG["predict"].to_dict(),
                "predict_table": _DUMMY_SIG["predict_table"].to_dict(),
            }
        }
        manifest = {
            "methods": [
                {"name": "predict", "type": "FUNCTION", "outputs": [{"name": "output", "type": "FLOAT"}]},
                {
                    "name": "predict_table",
                    "type": "TABLE_FUNCTION",
                    "outputs": [
                        {"name": "output", "type": "FLOAT"},
                        {"name": "score", "type": "FLOAT"},
                    ],
                },
            ]
        }
        with (
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                return_value=[Row(model_spec=yaml.safe_dump(model_spec))],
            ),
            mock.patch.object(self.m_ops._model_version_client, "show_functions", return_value=[]),
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                return_value=cast(model_meta_schema.ModelMetadataDict, model_spec),
            ),
            mock.patch.object(
                self.m_ops, "get_model_version_manifest", autospec=True, return_value=manifest
            ) as get_model_version_manifest,
        ):
            result = self.m_ops.get_functions(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )

        get_model_version_manifest.assert_called_once()
        function_info_by_method = {function["target_method"]: function for function in result}
        self.assertEqual(function_info_by_method["predict"]["target_method_function_type"], "FUNCTION")
        self.assertFalse(function_info_by_method["predict"]["is_object_output"])
        self.assertEqual(function_info_by_method["predict_table"]["target_method_function_type"], "TABLE_FUNCTION")
        self.assertTrue(function_info_by_method["predict_table"]["is_object_output"])
        self.assertTrue(function_info_by_method["predict_table"]["is_partitioned"])

    @parameterized.parameters(  # type: ignore[misc]
        ("NUMBER(38,0)", False),
        ("FLOAT", False),
        ("VARCHAR(16777216)", False),
        ("OBJECT", True),
        ("OBJECT NOT NULL", True),
    )
    def test_get_functions_is_object_output(self, return_type: str, expected_is_object_output: bool) -> None:
        # is_object_output is derived from the registered SQL return type: OBJECT (packed) vs a native scalar.
        m_spec = {"signatures": {"predict": _DUMMY_SIG["predict"].to_dict()}}
        m_show_versions_result = [Row(model_spec=yaml.safe_dump(m_spec))]
        m_show_functions_result = [Row(name="predict", return_type=return_type)]
        with (
            mock.patch.object(self.m_ops._model_client, "show_versions", return_value=m_show_versions_result),
            mock.patch.object(self.m_ops._model_version_client, "show_functions", return_value=m_show_functions_result),
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                return_value=cast(model_meta_schema.ModelMetadataDict, m_spec),
            ),
        ):
            result = self.m_ops.get_functions(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["is_object_output"], expected_is_object_output)
            self.assertEqual(
                result[0]["target_method_function_type"],
                model_manifest_schema.ModelMethodFunctionTypes.FUNCTION.value,
            )

    @parameterized.parameters(  # type: ignore[misc]
        {
            "runnable_in": '["WAREHOUSE", "SNOWPARK_CONTAINER_SERVICES"]',
            "expected": ["WAREHOUSE", "SNOWPARK_CONTAINER_SERVICES"],
        },
        {"runnable_in": None, "expected": None},
        {"runnable_in": '["SNOWPARK_CONTAINER_SERVICES"]', "expected": ["SNOWPARK_CONTAINER_SERVICES"]},
    )
    def test_fetch_model_spec_and_target_platforms(self, runnable_in: str | None, expected: list[str] | None) -> None:
        m_spec = {
            "signatures": {
                "predict": _DUMMY_SIG["predict"].to_dict(),
            }
        }
        row_kwargs: dict[str, str] = {"model_spec": yaml.safe_dump(m_spec)}
        if runnable_in is not None:
            row_kwargs["runnable_in"] = runnable_in
        m_show_versions_result = [Row(**row_kwargs)]
        with (
            mock.patch.object(
                self.m_ops._model_client,
                "show_versions",
                return_value=m_show_versions_result,
            ) as mock_show_versions,
            mock.patch.object(
                model_meta.ModelMetadata,
                "_validate_model_metadata",
                return_value=cast(model_meta_schema.ModelMetadataDict, m_spec),
            ),
        ):
            model_spec, target_platforms = self.m_ops._fetch_model_spec_and_target_platforms(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                check_model_details=True,
                statement_params={**self.m_statement_params, "SHOW_MODEL_DETAILS_IN_SHOW_VERSIONS_IN_MODEL": True},
            )
            self.assertEqual(model_spec.raw_spec, m_spec)
            self.assertEqual(target_platforms, expected)

    @mock.patch.object(model_meta.ModelMetadata, "_validate_model_metadata", autospec=True)
    def test_runnable_in_column_overrides_model_spec_v2_target_platforms(
        self, validate_model_metadata: mock.Mock
    ) -> None:
        raw_model_spec = {
            "version": "2.0",
            "model": {
                "name": "primary",
                "type": "USER_MODEL",
                "framework": "CUSTOM_RUNTIME",
                "details": {"models": {"primary": {"model_type": "CUSTOM_RUNTIME"}}},
                "target_platforms": ["SNOWPARK_CONTAINER_SERVICES"],
            },
            "serving": {
                "functions": {
                    "predict": {
                        "env": ["python_env"],
                        "type": "FUNCTION",
                        "handler": "functions.predict.infer",
                        "signature": _DUMMY_SIG["predict"].to_dict(),
                    }
                }
            },
        }
        with mock.patch.object(
            self.m_ops._model_client,
            "show_versions",
            autospec=True,
            return_value=[Row(model_spec=yaml.safe_dump(raw_model_spec), runnable_in='["WAREHOUSE"]')],
        ):
            parsed_model_spec, target_platforms = self.m_ops._fetch_model_spec_and_target_platforms(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )

        self.assertIsInstance(parsed_model_spec, model_extension_spec.ModelExtensionSpecV2)
        self.assertEqual(parsed_model_spec.raw_spec, raw_model_spec)
        self.assertEqual(target_platforms, ["WAREHOUSE"])
        validate_model_metadata.assert_not_called()

    def test_fetch_model_spec(self) -> None:
        m_spec = {
            "signatures": {
                "predict": _DUMMY_SIG["predict"].to_dict(),
            }
        }
        with mock.patch.object(
            self.m_ops,
            "_fetch_model_spec_and_target_platforms",
            return_value=(cast(model_meta_schema.ModelMetadataDict, m_spec), ["WAREHOUSE"]),
        ) as mock_combined:
            result = self.m_ops._fetch_model_spec(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )
            mock_combined.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )
            self.assertEqual(result, m_spec)

    def test_get_model_task(self) -> None:
        m_show_versions_result = [Row(name='"v1"', model_attributes='{"task": "TABULAR_BINARY_CLASSIFICATION"}')]
        with mock.patch.object(
            self.m_ops._model_client,
            "show_versions",
            return_value=m_show_versions_result,
        ) as mock_show_versions:
            res = self.m_ops.get_model_task(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                validate_result=True,
                statement_params=self.m_statement_params,
            )
            self.assertEqual(res, type_hints.Task.TABULAR_BINARY_CLASSIFICATION)

    def test_get_model_task_empty(self) -> None:
        m_show_versions_result = [Row(name='"v1"', model_attributes="{}")]
        with mock.patch.object(
            self.m_ops._model_client,
            "show_versions",
            return_value=m_show_versions_result,
        ) as mock_show_versions:
            res = self.m_ops.get_model_task(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                statement_params=self.m_statement_params,
            )
            mock_show_versions.assert_called_once_with(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                validate_result=True,
                statement_params=self.m_statement_params,
            )
            self.assertEqual(res, type_hints.Task.UNKNOWN)

    def test_download_files_minimal(self) -> None:
        m_list_files_res = [
            [Row(name="versions/v1/model/model.yaml", size=419, md5="1234", last_modified="")],
            [
                Row(name="versions/v1/model/env/conda.yml", size=419, md5="1234", last_modified=""),
                Row(name="versions/v1/model/env/requirements.txt", size=419, md5="1234", last_modified=""),
            ],
            [
                Row(name="versions/v1/model/runtimes/cpu/env/conda.yml", size=419, md5="1234", last_modified=""),
                Row(name="versions/v1/model/runtimes/cpu/env/requirements.txt", size=419, md5="1234", last_modified=""),
            ],
        ]
        m_local_path = pathlib.Path("/tmp")
        with (
            mock.patch.object(
                self.m_ops._model_version_client,
                "list_file",
                side_effect=m_list_files_res,
            ) as mock_list_file,
            mock.patch.object(self.m_ops._model_version_client, "get_file") as mock_get_file,
            mock.patch.object(pathlib.Path, "mkdir"),
        ):
            self.m_ops.download_files(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                target_path=m_local_path,
                mode="minimal",
                statement_params=self.m_statement_params,
            )
            mock_list_file.assert_has_calls(
                [
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/model.yaml"),
                        is_dir=False,
                        statement_params=self.m_statement_params,
                    ),
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/env"),
                        is_dir=True,
                        statement_params=self.m_statement_params,
                    ),
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/runtimes"),
                        is_dir=True,
                        statement_params=self.m_statement_params,
                    ),
                ]
            )
            mock_get_file.assert_has_calls(
                [
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/model.yaml"),
                        target_path=m_local_path / "model",
                        statement_params=self.m_statement_params,
                    ),
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/env/conda.yml"),
                        target_path=m_local_path / "model" / "env",
                        statement_params=self.m_statement_params,
                    ),
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/env/requirements.txt"),
                        target_path=m_local_path / "model" / "env",
                        statement_params=self.m_statement_params,
                    ),
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/runtimes/cpu/env/conda.yml"),
                        target_path=m_local_path / "model" / "runtimes" / "cpu" / "env",
                        statement_params=self.m_statement_params,
                    ),
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/runtimes/cpu/env/requirements.txt"),
                        target_path=m_local_path / "model" / "runtimes" / "cpu" / "env",
                        statement_params=self.m_statement_params,
                    ),
                ]
            )

    def test_download_files_model(self) -> None:
        m_list_files_res = [
            [
                Row(name="versions/v1/model/model.yaml", size=419, md5="1234", last_modified=""),
                Row(name="versions/v1/model/env/conda.yml", size=419, md5="1234", last_modified=""),
                Row(name="versions/v1/model/env/requirements.txt", size=419, md5="1234", last_modified=""),
            ],
        ]
        m_local_path = pathlib.Path("/tmp")
        with (
            mock.patch.object(
                self.m_ops._model_version_client,
                "list_file",
                side_effect=m_list_files_res,
            ) as mock_list_file,
            mock.patch.object(self.m_ops._model_version_client, "get_file") as mock_get_file,
            mock.patch.object(pathlib.Path, "mkdir"),
        ):
            self.m_ops.download_files(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                target_path=m_local_path,
                mode="model",
                statement_params=self.m_statement_params,
            )
            mock_list_file.assert_has_calls(
                [
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model"),
                        is_dir=True,
                        statement_params=self.m_statement_params,
                    ),
                ]
            )
            mock_get_file.assert_has_calls(
                [
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/model.yaml"),
                        target_path=m_local_path / "model",
                        statement_params=self.m_statement_params,
                    ),
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/env/conda.yml"),
                        target_path=m_local_path / "model" / "env",
                        statement_params=self.m_statement_params,
                    ),
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/env/requirements.txt"),
                        target_path=m_local_path / "model" / "env",
                        statement_params=self.m_statement_params,
                    ),
                ]
            )

    def test_download_files_full(self) -> None:
        m_list_files_res = [
            [
                Row(name="versions/v1/MANIFEST.yml", size=419, md5="1234", last_modified=""),
                Row(name="versions/v1/model/model.yaml", size=419, md5="1234", last_modified=""),
                Row(name="versions/v1/model/env/conda.yml", size=419, md5="1234", last_modified=""),
                Row(name="versions/v1/model/env/requirements.txt", size=419, md5="1234", last_modified=""),
            ],
        ]
        m_local_path = pathlib.Path("/tmp")
        with (
            mock.patch.object(
                self.m_ops._model_version_client,
                "list_file",
                side_effect=m_list_files_res,
            ) as mock_list_file,
            mock.patch.object(self.m_ops._model_version_client, "get_file") as mock_get_file,
            mock.patch.object(pathlib.Path, "mkdir"),
        ):
            self.m_ops.download_files(
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier('"v1"'),
                target_path=m_local_path,
                mode="full",
                statement_params=self.m_statement_params,
            )
            mock_list_file.assert_has_calls(
                [
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("."),
                        is_dir=True,
                        statement_params=self.m_statement_params,
                    ),
                ]
            )
            mock_get_file.assert_has_calls(
                [
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("MANIFEST.yml"),
                        target_path=m_local_path,
                        statement_params=self.m_statement_params,
                    ),
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/model.yaml"),
                        target_path=m_local_path / "model",
                        statement_params=self.m_statement_params,
                    ),
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/env/conda.yml"),
                        target_path=m_local_path / "model" / "env",
                        statement_params=self.m_statement_params,
                    ),
                    mock.call(
                        database_name=sql_identifier.SqlIdentifier("TEMP"),
                        schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier('"v1"'),
                        file_path=pathlib.PurePosixPath("model/env/requirements.txt"),
                        target_path=m_local_path / "model" / "env",
                        statement_params=self.m_statement_params,
                    ),
                ]
            )

    def test_set_alias(self) -> None:
        with mock.patch.object(self.m_ops._model_version_client, "set_alias") as mock_set_alias:
            self.m_ops.set_alias(
                alias_name=sql_identifier.SqlIdentifier("ally"),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )
            mock_set_alias.assert_called_once_with(
                alias_name="ALLY",
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("V1"),
                statement_params=self.m_statement_params,
            )

    def test_unset_alias(self) -> None:
        with mock.patch.object(self.m_ops._model_version_client, "unset_alias") as mock_unset_alias:
            self.m_ops.unset_alias(
                version_or_alias_name=sql_identifier.SqlIdentifier("ally"),
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )
            mock_unset_alias.assert_called_once_with(
                version_or_alias_name="ALLY",
                database_name=sql_identifier.SqlIdentifier("TEMP"),
                schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=self.m_statement_params,
            )


if __name__ == "__main__":
    absltest.main()
