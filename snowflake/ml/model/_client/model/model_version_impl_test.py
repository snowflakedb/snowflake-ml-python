import functools
import os
import pathlib
import tempfile
import warnings
from contextlib import contextmanager
from typing import Any, Iterator, cast
from unittest import mock

import pandas as pd
from absl.testing import absltest, parameterized

from snowflake.ml._internal import platform_capabilities as pc
from snowflake.ml._internal.exceptions import error_codes
from snowflake.ml._internal.utils import sql_identifier
from snowflake.ml.jobs import job
from snowflake.ml.lineage import lineage_node
from snowflake.ml.model import (
    inference_engine,
    model_signature,
    openai_signatures,
    task,
    type_hints,
)
from snowflake.ml.model._client.model import (
    batch_inference_job_specs,
    inference_engine_utils,
    model_version_impl,
)
from snowflake.ml.model._client.model_spec import (
    legacy_model_spec,
    model_extension_spec,
)
from snowflake.ml.model._client.ops import metadata_ops, model_ops, service_ops
from snowflake.ml.model._client.service import model_deployment_spec_schema
from snowflake.ml.model._model_composer import model_composer
from snowflake.ml.model._model_composer.model_manifest import model_manifest_schema
from snowflake.ml.model._packager.model_handlers import huggingface
from snowflake.ml.model._packager.model_meta import model_meta_schema
from snowflake.ml.test_utils import mock_data_frame, mock_session
from snowflake.ml.test_utils.mock_progress import create_mock_progress_status
from snowflake.snowpark import Session, dataframe

_DUMMY_SIG = {
    "predict": model_signature.ModelSignature(
        inputs=[
            model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input"),
        ],
        outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
    ),
    "predict_with_params": model_signature.ModelSignature(
        inputs=[
            model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input"),
        ],
        outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
        params=[
            model_signature.ParamSpec(name="temperature", dtype=model_signature.DataType.FLOAT, default_value=0.5),
            model_signature.ParamSpec(name="top_k", dtype=model_signature.DataType.INT64, default_value=10),
            model_signature.ParamSpec(name="max_tokens", dtype=model_signature.DataType.INT64, default_value=100),
            model_signature.ParamSpec(name="stop", dtype=model_signature.DataType.STRING, default_value="\n"),
            model_signature.ParamSpec(name="message", dtype=model_signature.DataType.STRING, default_value="hello"),
        ],
    ),
    "predict_table": model_signature.ModelSignature(
        inputs=[
            model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input"),
        ],
        outputs=[model_signature.FeatureSpec(name="output", dtype=model_signature.DataType.FLOAT)],
    ),
    "explain_table": model_signature.ModelSignature(
        inputs=[
            model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input1"),
            model_signature.FeatureSpec(dtype=model_signature.DataType.FLOAT, name="input2"),
        ],
        outputs=[
            model_signature.FeatureSpec(name="output1", dtype=model_signature.DataType.FLOAT),
            model_signature.FeatureSpec(name="output2", dtype=model_signature.DataType.FLOAT),
        ],
    ),
}


def _model_spec_v2(
    *,
    framework: str = "CUSTOM_RUNTIME",
    task_name: str = "forecasting",
    signature: dict[str, Any] | None = None,
    method_options: dict[str, dict[str, Any]] | None = None,
    case_sensitive: bool = False,
) -> model_extension_spec.ModelExtensionSpecV2:
    function_signature = signature or _DUMMY_SIG["predict"].to_dict()
    functions: dict[str, dict[str, Any]] = {
        "__call__": {
            "env": ["python_env"],
            "type": "FUNCTION",
            "handler": "functions.__call__.infer",
            "signature": function_signature,
            "properties": {"case_sensitive": case_sensitive} if case_sensitive else {},
        }
    }
    if method_options:
        for function_name, function_properties in method_options.items():
            properties = dict(function_properties)
            if case_sensitive and "case_sensitive" not in properties:
                properties["case_sensitive"] = case_sensitive
            if function_name in functions:
                functions[function_name]["properties"] = {
                    **(functions[function_name].get("properties") or {}),
                    **properties,
                }
            else:
                functions[function_name] = {
                    "env": ["python_env"],
                    "type": "FUNCTION",
                    "handler": f"functions.{function_name}.infer",
                    "signature": function_signature,
                    "properties": properties,
                }
    return model_extension_spec.ModelExtensionSpecV2(
        {
            "version": "2.0",
            "model": {
                "name": "primary",
                "type": "USER_MODEL",
                "framework": framework,
                "details": {
                    "models": {
                        "primary": {
                            "model_type": framework,
                            "options": {"task": task_name},
                        }
                    }
                },
                "target_platforms": ["SNOWPARK_CONTAINER_SERVICES"],
            },
            "serving": {
                "functions": functions,
            },
        }
    )


def _legacy_model_spec(**overrides: Any) -> legacy_model_spec.LegacyModelSpec:
    metadata = {
        "version": "1",
        "model_type": "custom",
        "models": {},
        "signatures": {},
        "env": {},
    }
    metadata.update(overrides)
    return legacy_model_spec.LegacyModelSpec(cast(model_meta_schema.ModelMetadataDict, metadata))


@contextmanager
def _nested_mock_features(features: dict[str, Any]) -> Iterator[None]:
    prev = pc.PlatformCapabilities._mock_features
    merged = dict(prev or {})
    merged.update(features)
    pc.PlatformCapabilities.set_mock_features(merged)
    try:
        yield
    finally:
        pc.PlatformCapabilities.set_mock_features(prev)


def _enable_lora_adapters(fn: Any) -> Any:
    @functools.wraps(fn)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        with pc.PlatformCapabilities.mock_features({pc.ENABLE_LORA_ADAPTERS: True}):
            return fn(self, *args, **kwargs)

    return wrapped


class ModelVersionImplTest(parameterized.TestCase):
    def setUp(self) -> None:
        self.m_session = mock_session.MockSession(conn=None, test_case=self)
        self.c_session = cast(Session, self.m_session)
        with (
            mock.patch.object(model_version_impl.ModelVersion, "_get_functions", return_value=[]),
            pc.PlatformCapabilities.mock_features({"ENABLE_INLINE_DEPLOYMENT_SPEC_FROM_CLIENT_VERSION": "1.8.6"}),
        ):
            self.m_mv = model_version_impl.ModelVersion._ref(
                model_ops.ModelOperator(
                    self.c_session,
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                ),
                service_ops=service_ops.ServiceOperator(
                    self.c_session,
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                ),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
            )
        peft_check = mock.patch.object(self.m_mv, "_is_peft_adapter_version", return_value=False, autospec=True)
        peft_check.start()
        self.addCleanup(peft_check.stop)

    def _make_mv(self, model_name: str, version_name: str) -> model_version_impl.ModelVersion:
        with (
            mock.patch.object(model_version_impl.ModelVersion, "_get_functions", return_value=[]),
            _nested_mock_features({pc.INLINE_DEPLOYMENT_SPEC_PARAMETER: "1.8.6"}),
        ):
            return model_version_impl.ModelVersion._ref(
                model_ops.ModelOperator(
                    self.c_session,
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                ),
                service_ops=service_ops.ServiceOperator(
                    self.c_session,
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                ),
                model_name=sql_identifier.SqlIdentifier(model_name),
                version_name=sql_identifier.SqlIdentifier(version_name),
            )

    def _adapter_mv(self) -> model_version_impl.ModelVersion:
        return self._make_mv("SUPPORT_TONE", "V1")

    @staticmethod
    def _default_adapter_alias(mv: model_version_impl.ModelVersion) -> str:
        return f"{mv.fully_qualified_model_name}/VERSIONS/{mv.version_name}"

    def _base_mv(self) -> model_version_impl.ModelVersion:
        return self._make_mv("LLAMA3_8B", "BASE")

    def _predict_functions(self) -> list[model_manifest_schema.ModelFunctionInfo]:
        return [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict"',
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
        ]

    def test_ref(self) -> None:
        with (
            mock.patch.object(model_version_impl.ModelVersion, "_get_functions", return_value=[]) as mock_list_methods,
            pc.PlatformCapabilities.mock_features({"ENABLE_INLINE_DEPLOYMENT_SPEC_FROM_CLIENT_VERSION": "1.8.6"}),
        ):
            model_version_impl.ModelVersion._ref(
                model_ops.ModelOperator(
                    self.c_session,
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                ),
                service_ops=service_ops.ServiceOperator(
                    self.c_session,
                    database_name=sql_identifier.SqlIdentifier("TEMP"),
                    schema_name=sql_identifier.SqlIdentifier("test", case_sensitive=True),
                ),
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
            )
            mock_list_methods.assert_called_once_with()

    def test_property(self) -> None:
        self.assertEqual(self.m_mv.model_name, "MODEL")
        self.assertEqual(self.m_mv.fully_qualified_model_name, 'TEMP."test".MODEL')
        self.assertEqual(self.m_mv.version_name, '"v1"')

    def test_show_metrics(self) -> None:
        m_metadata = metadata_ops.ModelVersionMetadataSchema(metrics={})
        with mock.patch.object(self.m_mv._model_ops._metadata_ops, "load", return_value=m_metadata) as mock_load:
            self.assertDictEqual({}, self.m_mv.show_metrics())
            mock_load.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_get_metric_1(self) -> None:
        m_metadata = metadata_ops.ModelVersionMetadataSchema(metrics={"a": 1})
        with mock.patch.object(self.m_mv._model_ops._metadata_ops, "load", return_value=m_metadata) as mock_load:
            self.assertEqual(1, self.m_mv.get_metric("a"))
            mock_load.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_get_metric_2(self) -> None:
        m_metadata = metadata_ops.ModelVersionMetadataSchema(metrics={"a": 1})
        with mock.patch.object(self.m_mv._model_ops._metadata_ops, "load", return_value=m_metadata) as mock_load:
            with self.assertRaisesRegex(KeyError, "Cannot find metric with name b"):
                self.assertEqual(1, self.m_mv.get_metric("b"))
                mock_load.assert_called_once_with(
                    database_name=None,
                    schema_name=None,
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                    statement_params=mock.ANY,
                )

    def test_set_metric_1(self) -> None:
        m_metadata = metadata_ops.ModelVersionMetadataSchema(metrics={"a": 1})
        with (
            mock.patch.object(self.m_mv._model_ops._metadata_ops, "load", return_value=m_metadata) as mock_load,
            mock.patch.object(self.m_mv._model_ops._metadata_ops, "save") as mock_save,
        ):
            self.m_mv.set_metric("a", 2)
            mock_load.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )
            mock_save.assert_called_once_with(
                metadata_ops.ModelVersionMetadataSchema(metrics={"a": 2}),
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_set_metric_2(self) -> None:
        m_metadata = metadata_ops.ModelVersionMetadataSchema(metrics={"a": 1})
        with (
            mock.patch.object(self.m_mv._model_ops._metadata_ops, "load", return_value=m_metadata) as mock_load,
            mock.patch.object(self.m_mv._model_ops._metadata_ops, "save") as mock_save,
        ):
            self.m_mv.set_metric("b", 2)
            mock_load.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )
            mock_save.assert_called_once_with(
                metadata_ops.ModelVersionMetadataSchema(metrics={"a": 1, "b": 2}),
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_delete_metric_1(self) -> None:
        m_metadata = metadata_ops.ModelVersionMetadataSchema(metrics={"a": 1})
        with (
            mock.patch.object(self.m_mv._model_ops._metadata_ops, "load", return_value=m_metadata) as mock_load,
            mock.patch.object(self.m_mv._model_ops._metadata_ops, "save") as mock_save,
        ):
            self.m_mv.delete_metric("a")
            mock_load.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )
            mock_save.assert_called_once_with(
                metadata_ops.ModelVersionMetadataSchema(metrics={}),
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_delete_metric_2(self) -> None:
        m_metadata = metadata_ops.ModelVersionMetadataSchema(metrics={"a": 1})
        with (
            mock.patch.object(self.m_mv._model_ops._metadata_ops, "load", return_value=m_metadata) as mock_load,
            mock.patch.object(self.m_mv._model_ops._metadata_ops, "save") as mock_save,
        ):
            with self.assertRaisesRegex(KeyError, "Cannot find metric with name b"):
                self.m_mv.delete_metric("b")
                mock_load.assert_called_once_with(
                    database_name=None,
                    schema_name=None,
                    model_name=sql_identifier.SqlIdentifier("MODEL"),
                    version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                    statement_params=mock.ANY,
                )
                mock_save.assert_not_called()

    def test_show_functions(self) -> None:
        with mock.patch.object(
            self.m_mv._model_ops, attribute="get_functions", return_value=[123]
        ) as mock_get_functions:
            self.assertListEqual([], self.m_mv.show_functions())
            mock_get_functions.assert_not_called()

    def test_get_functions(self) -> None:
        with mock.patch.object(
            self.m_mv._model_ops, attribute="get_functions", return_value=[123]
        ) as mock_get_functions:
            self.assertListEqual([123], self.m_mv._get_functions())
            mock_get_functions.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_get_model_task(self) -> None:
        with mock.patch.object(
            self.m_mv._model_ops,
            attribute="get_model_task",
            return_value=task.Task.TABULAR_REGRESSION,
        ) as mock_get_model_task:
            self.assertEqual(task.Task.TABULAR_REGRESSION, self.m_mv.get_model_task())
            mock_get_model_task.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_run(self) -> None:
        m_df = mock_data_frame.MockDataFrame()
        m_methods = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict"',
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": "__CALL__",
                    "target_method": "__call__",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
        ]
        self.m_mv._functions = m_methods
        with self.assertRaisesRegex(ValueError, "There is no method with name PREDICT available in the model"):
            self.m_mv.run(m_df, function_name="PREDICT")

        with self.assertRaisesRegex(ValueError, "There are more than 1 target methods available in the model"):
            self.m_mv.run(m_df)

        with (
            mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method,
            mock.patch.object(
                self.m_mv._model_ops,
                "_fetch_model_spec_and_target_platforms",
                return_value=(_legacy_model_spec(), None),
            ),
        ):
            self.m_mv.run(m_df, function_name='"predict"')
            mock_invoke_method.assert_called_once_with(
                method_name='"predict"',
                method_function_type="FUNCTION",
                signature=_DUMMY_SIG["predict"],
                X=m_df,
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                strict_input_validation=False,
                partition_column=None,
                statement_params=mock.ANY,
                is_partitioned=False,
                is_object_output=True,
                explain_case_sensitive=False,
                params=None,
            )

        with mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method:
            self.m_mv.run(m_df, function_name="__call__")
            mock_invoke_method.assert_called_once_with(
                method_name="__CALL__",
                method_function_type="FUNCTION",
                signature=_DUMMY_SIG["predict"],
                X=m_df,
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                strict_input_validation=False,
                partition_column=None,
                statement_params=mock.ANY,
                is_partitioned=False,
                is_object_output=True,
                explain_case_sensitive=False,
                params=None,
            )

    def test_run_native_single_output(self) -> None:
        # A single, native (non-OBJECT) output function has is_object_output=False, which run() must thread
        # through to invoke_method so the result column is cast directly instead of unpacked from an OBJECT.
        m_df = mock_data_frame.MockDataFrame()
        m_methods = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict"',
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                    "is_object_output": False,
                }
            ),
        ]
        self.m_mv._functions = m_methods
        with (
            mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method,
            mock.patch.object(
                self.m_mv._model_ops,
                "_fetch_model_spec_and_target_platforms",
                return_value=(_legacy_model_spec(), None),
            ),
        ):
            self.m_mv.run(m_df, function_name='"predict"')
            mock_invoke_method.assert_called_once_with(
                method_name='"predict"',
                method_function_type="FUNCTION",
                signature=_DUMMY_SIG["predict"],
                X=m_df,
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                strict_input_validation=False,
                partition_column=None,
                statement_params=mock.ANY,
                is_partitioned=False,
                is_object_output=False,
                explain_case_sensitive=False,
                params=None,
            )

    def test_run_without_method_name(self) -> None:
        m_df = mock_data_frame.MockDataFrame()
        m_methods = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict"',
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
        ]

        self.m_mv._functions = m_methods

        with (
            mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method,
            mock.patch.object(
                self.m_mv._model_ops,
                "_fetch_model_spec_and_target_platforms",
                return_value=(_legacy_model_spec(), None),
            ),
        ):
            self.m_mv.run(m_df)
            mock_invoke_method.assert_called_once_with(
                method_name='"predict"',
                method_function_type="FUNCTION",
                signature=_DUMMY_SIG["predict"],
                X=m_df,
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                strict_input_validation=False,
                partition_column=None,
                statement_params=mock.ANY,
                is_partitioned=False,
                is_object_output=True,
                explain_case_sensitive=False,
                params=None,
            )

    def test_run_strict(self) -> None:
        m_df = mock_data_frame.MockDataFrame()
        m_methods = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict"',
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
        ]

        self.m_mv._functions = m_methods

        with (
            mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method,
            mock.patch.object(
                self.m_mv._model_ops,
                "_fetch_model_spec_and_target_platforms",
                return_value=(_legacy_model_spec(), None),
            ),
        ):
            self.m_mv.run(m_df, strict_input_validation=True)
            mock_invoke_method.assert_called_once_with(
                method_name='"predict"',
                method_function_type="FUNCTION",
                signature=_DUMMY_SIG["predict"],
                X=m_df,
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                strict_input_validation=True,
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                partition_column=None,
                statement_params=mock.ANY,
                is_partitioned=False,
                is_object_output=True,
                explain_case_sensitive=False,
                params=None,
            )

    def test_run_table_function_method(self) -> None:
        m_df = mock_data_frame.MockDataFrame()
        m_methods = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict_table"',
                    "target_method": "predict_table",
                    "target_method_function_type": "TABLE_FUNCTION",
                    "signature": _DUMMY_SIG["predict_table"],
                    "is_partitioned": True,
                    "is_object_output": True,
                }
            ),
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": "__CALL__",
                    "target_method": "__call__",
                    "target_method_function_type": "TABLE_FUNCTION",
                    "signature": _DUMMY_SIG["predict_table"],
                    "is_partitioned": True,
                    "is_object_output": True,
                }
            ),
        ]
        self.m_mv._functions = m_methods

        with (
            mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method,
            mock.patch.object(
                self.m_mv._model_ops,
                "_fetch_model_spec_and_target_platforms",
                return_value=(_legacy_model_spec(), None),
            ),
        ):
            self.m_mv.run(m_df, function_name='"predict_table"')
            mock_invoke_method.assert_called_once_with(
                method_name='"predict_table"',
                method_function_type="TABLE_FUNCTION",
                signature=_DUMMY_SIG["predict_table"],
                X=m_df,
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                strict_input_validation=False,
                partition_column=None,
                statement_params=mock.ANY,
                is_partitioned=True,
                is_object_output=True,
                explain_case_sensitive=False,
                params=None,
            )

        with mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method:
            self.m_mv.run(m_df, function_name='"predict_table"', partition_column="PARTITION_COLUMN")
            mock_invoke_method.assert_called_once_with(
                method_name='"predict_table"',
                method_function_type="TABLE_FUNCTION",
                signature=_DUMMY_SIG["predict_table"],
                X=m_df,
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                strict_input_validation=False,
                partition_column="PARTITION_COLUMN",
                statement_params=mock.ANY,
                is_partitioned=True,
                is_object_output=True,
                explain_case_sensitive=False,
                params=None,
            )

    def test_run_table_function_method_no_partition(self) -> None:
        m_df = mock_data_frame.MockDataFrame()
        m_methods = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict_table"',
                    "target_method": "predict_table",
                    "target_method_function_type": "TABLE_FUNCTION",
                    "signature": _DUMMY_SIG["predict_table"],
                    "is_partitioned": True,
                    "is_object_output": True,
                }
            ),
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"explain_table"',
                    "target_method": "explain_table",
                    "target_method_function_type": "TABLE_FUNCTION",
                    "signature": _DUMMY_SIG["explain_table"],
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
        ]
        self.m_mv._functions = m_methods

        with (
            mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method,
            mock.patch.object(
                self.m_mv._model_ops,
                "_fetch_model_spec_and_target_platforms",
                return_value=(
                    _legacy_model_spec(
                        model_type="huggingface_pipeline",
                        models={
                            "model1": {
                                "model_type": "huggingface_pipeline",
                                "options": {"task": "text-generation"},
                            }
                        },
                    ),
                    None,
                ),
            ),
        ):
            self.m_mv.run(m_df, function_name='"explain_table"')
            mock_invoke_method.assert_called_once_with(
                method_name='"explain_table"',
                method_function_type="TABLE_FUNCTION",
                signature=_DUMMY_SIG["explain_table"],
                X=m_df,
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                strict_input_validation=False,
                partition_column=None,
                statement_params=mock.ANY,
                is_partitioned=False,
                is_object_output=True,
                explain_case_sensitive=False,
                params=None,
            )

    def test_run_service(self) -> None:
        m_df = mock_data_frame.MockDataFrame()
        m_methods = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict"',
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
        ]

        self.m_mv._functions = m_methods

        with mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method:
            self.m_mv.run(m_df, service_name="SERVICE", function_name='"predict"')
            mock_invoke_method.assert_called_once_with(
                method_name='"predict"',
                method_function_type="FUNCTION",
                signature=_DUMMY_SIG["predict"],
                X=m_df,
                database_name=None,
                schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                strict_input_validation=False,
                partition_column=None,
                statement_params=mock.ANY,
                is_partitioned=None,
                explain_case_sensitive=False,
                params=None,
                is_object_output=True,
            )

        with mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method:
            self.m_mv.run(m_df, service_name="DB.SCHEMA.SERVICE", function_name='"predict"')
            mock_invoke_method.assert_called_once_with(
                method_name='"predict"',
                method_function_type="FUNCTION",
                signature=_DUMMY_SIG["predict"],
                X=m_df,
                database_name=sql_identifier.SqlIdentifier("DB"),
                schema_name=sql_identifier.SqlIdentifier("SCHEMA"),
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                strict_input_validation=False,
                partition_column=None,
                statement_params=mock.ANY,
                is_partitioned=None,
                explain_case_sensitive=False,
                params=None,
                is_object_output=True,
            )

    def test_run_with_params(self) -> None:
        """Test run with params for warehouse invocation."""
        m_df = mock_data_frame.MockDataFrame()
        m_methods = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict_with_params"',
                    "target_method": "predict_with_params",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict_with_params"],
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
        ]

        self.m_mv._functions = m_methods

        test_params = {"temperature": 0.7, "top_k": 50, "message": "it's a test"}

        with (
            mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method,
            mock.patch.object(
                self.m_mv._model_ops,
                "_fetch_model_spec_and_target_platforms",
                return_value=(_legacy_model_spec(), None),
            ),
        ):
            self.m_mv.run(m_df, function_name='"predict_with_params"', params=test_params)
            mock_invoke_method.assert_called_once_with(
                method_name='"predict_with_params"',
                method_function_type="FUNCTION",
                signature=_DUMMY_SIG["predict_with_params"],
                X=m_df,
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                strict_input_validation=False,
                partition_column=None,
                statement_params=mock.ANY,
                is_partitioned=False,
                is_object_output=True,
                explain_case_sensitive=False,
                params=test_params,
            )

    def test_run_service_with_params(self) -> None:
        """Test run with params for service invocation."""
        m_df = mock_data_frame.MockDataFrame()
        m_methods = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict_with_params"',
                    "target_method": "predict_with_params",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict_with_params"],
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
        ]

        self.m_mv._functions = m_methods

        test_params = {"temperature": 0.7, "top_k": 50, "message": "it's a test"}

        with mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method:
            self.m_mv.run(m_df, service_name="SERVICE", function_name='"predict_with_params"', params=test_params)
            mock_invoke_method.assert_called_once_with(
                method_name='"predict_with_params"',
                method_function_type="FUNCTION",
                signature=_DUMMY_SIG["predict_with_params"],
                X=m_df,
                database_name=None,
                schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                strict_input_validation=False,
                partition_column=None,
                statement_params=mock.ANY,
                is_partitioned=None,
                explain_case_sensitive=False,
                params=test_params,
                is_object_output=True,
            )

    def test_run_no_service_name_spcs_only(self) -> None:
        m_df = mock_data_frame.MockDataFrame()
        m_methods = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict"',
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
        ]
        self.m_mv._functions = m_methods

        # Mock target_platforms indicating SPCS only support (WAREHOUSE missing from target_platforms)
        with mock.patch.object(
            self.m_mv._model_ops,
            "_fetch_model_spec_and_target_platforms",
            return_value=(_legacy_model_spec(), ["SNOWPARK_CONTAINER_SERVICES"]),
        ) as mock_fetch:
            expected_msg = (
                f"The model {self.m_mv.fully_qualified_model_name} version {self.m_mv.version_name} "
                "is not logged for inference in Warehouse. "
                "To run the model in Warehouse, please log the model again using `log_model` API with "
                '`target_platforms=\\["WAREHOUSE"\\]` or '
                '`target_platforms=\\["WAREHOUSE", "SNOWPARK_CONTAINER_SERVICES"\\]` and rerun the command. '
                "To run the model in Snowpark Container Services, the `service_name` argument must be provided. "
                "You can create a service using the `create_service` API. "
                "For inference in Warehouse, see https://docs.snowflake.com/en/developer-guide/"
                "snowflake-ml/model-registry/warehouse#inference-from-python. "
                "For inference in Snowpark Container Services, see https://docs.snowflake.com/en/developer-guide/"
                "snowflake-ml/model-registry/container#python."
            )
            with self.assertRaisesRegex(ValueError, expected_msg):
                self.m_mv.run(m_df, function_name='"predict"')

            mock_fetch.assert_called_once()

    def test_description_getter(self) -> None:
        with mock.patch.object(
            self.m_mv._model_ops, "get_comment", return_value="this is a comment"
        ) as mock_get_comment:
            self.assertEqual("this is a comment", self.m_mv.description)
            mock_get_comment.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_description_setter(self) -> None:
        with mock.patch.object(self.m_mv._model_ops, "set_comment") as mock_set_comment:
            self.m_mv.description = "this is a comment"
            mock_set_comment.assert_called_once_with(
                comment="this is a comment",
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_comment_getter(self) -> None:
        with mock.patch.object(
            self.m_mv._model_ops, "get_comment", return_value="this is a comment"
        ) as mock_get_comment:
            self.assertEqual("this is a comment", self.m_mv.comment)
            mock_get_comment.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_comment_setter(self) -> None:
        with mock.patch.object(self.m_mv._model_ops, "set_comment") as mock_set_comment:
            self.m_mv.comment = "this is a comment"
            mock_set_comment.assert_called_once_with(
                comment="this is a comment",
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_export_invalid_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "dummy"), mode="w") as f:
                f.write("hello")
            with self.assertRaisesRegex(ValueError, "is a file or an non-empty folder"):
                self.m_mv.export(tmpdir)

    def test_export_model(self) -> None:
        with (
            mock.patch.object(self.m_mv._model_ops, "download_files") as mock_download_files,
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            self.m_mv.export(tmpdir)
            mock_download_files.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                target_path=pathlib.Path(tmpdir),
                mode="model",
                statement_params=mock.ANY,
            )

    def test_export_full(self) -> None:
        with (
            mock.patch.object(self.m_mv._model_ops, "download_files") as mock_download_files,
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            self.m_mv.export(tmpdir, export_mode=model_version_impl.ExportMode.FULL)
            mock_download_files.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                target_path=pathlib.Path(tmpdir),
                mode="full",
                statement_params=mock.ANY,
            )

    def test_export_mode_accepts_strings_and_none(self) -> None:
        cases = [("full", "full"), ("FULL", "full"), ("Model", "model"), (None, "model")]
        for export_mode, expected in cases:
            with self.subTest(export_mode=export_mode):
                with (
                    mock.patch.object(self.m_mv._model_ops, "download_files") as mock_download_files,
                    tempfile.TemporaryDirectory() as tmpdir,
                ):
                    self.m_mv.export(tmpdir, export_mode=export_mode)
                    self.assertEqual(mock_download_files.call_args.kwargs["mode"], expected)

    def test_export_mode_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "is not a valid ExportMode"):
                self.m_mv.export(tmpdir, export_mode="bogus")

    def test_load(self) -> None:
        m_pk_for_validation = mock.MagicMock()
        m_pk_for_validation.meta = mock.MagicMock()
        m_pk_for_validation.meta.model_type = "foo"
        m_pk_for_validation.meta.env = mock.MagicMock()

        m_model = mock.MagicMock()
        m_pk = mock.MagicMock()
        m_pk.meta = mock.MagicMock()
        m_pk.model = m_model

        m_options = type_hints.SKLModelLoadOptions()
        with (
            mock.patch.object(self.m_mv, "_enforce_owner_only"),
            mock.patch.object(self.m_mv._model_ops, "download_files") as mock_download_files,
            mock.patch.object(
                model_composer.ModelComposer, "load", side_effect=[m_pk_for_validation, m_pk]
            ) as mock_load,
            mock.patch.object(
                m_pk_for_validation.meta.env, "validate_with_local_env", return_value=[]
            ) as mock_validate_with_local_env,
        ):
            self.assertEqual(self.m_mv.load(options=m_options), m_model)
            mock_download_files.assert_has_calls(
                [
                    mock.call(
                        database_name=None,
                        schema_name=None,
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                        target_path=mock.ANY,
                        mode="minimal",
                        statement_params=mock.ANY,
                    ),
                    mock.call(
                        database_name=None,
                        schema_name=None,
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                        target_path=mock.ANY,
                        mode="model",
                        statement_params=mock.ANY,
                    ),
                ]
            )
            mock_load.assert_has_calls(
                [
                    mock.call(mock.ANY, meta_only=True, options=m_options),
                    mock.call(mock.ANY, meta_only=False, options=m_options),
                ]
            )
            mock_validate_with_local_env.assert_called_once_with(check_snowpark_ml_version=False)

    def test_load_error(self) -> None:
        m_pk_for_validation = mock.MagicMock()
        m_pk_for_validation.meta = mock.MagicMock()
        m_pk_for_validation.meta.model_type = "snowml"
        m_pk_for_validation.meta.env = mock.MagicMock()

        m_model = mock.MagicMock()
        m_pk = mock.MagicMock()
        m_pk.meta = mock.MagicMock()
        m_pk.model = m_model

        m_options = type_hints.SKLModelLoadOptions()
        with (
            mock.patch.object(self.m_mv, "_enforce_owner_only"),
            mock.patch.object(self.m_mv._model_ops, "download_files") as mock_download_files,
            mock.patch.object(
                model_composer.ModelComposer, "load", side_effect=[m_pk_for_validation, m_pk]
            ) as mock_load,
            mock.patch.object(
                m_pk_for_validation.meta.env, "validate_with_local_env", return_value=["error"]
            ) as mock_validate_with_local_env,
        ):
            with self.assertRaisesRegex(ValueError, "Unable to load this model due to following validation errors"):
                self.assertEqual(self.m_mv.load(options=m_options), m_model)
            mock_download_files.assert_has_calls(
                [
                    mock.call(
                        database_name=None,
                        schema_name=None,
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                        target_path=mock.ANY,
                        mode="minimal",
                        statement_params=mock.ANY,
                    ),
                ]
            )
            mock_load.assert_has_calls(
                [
                    mock.call(mock.ANY, meta_only=True, options=m_options),
                ]
            )
            mock_validate_with_local_env.assert_called_once_with(check_snowpark_ml_version=True)

    def test_load_force(self) -> None:
        m_model = mock.MagicMock()
        m_pk = mock.MagicMock()
        m_pk.meta = mock.MagicMock()
        m_pk.model = m_model

        m_options = type_hints.SKLModelLoadOptions()
        with (
            mock.patch.object(self.m_mv, "_enforce_owner_only"),
            mock.patch.object(self.m_mv._model_ops, "download_files") as mock_download_files,
            mock.patch.object(model_composer.ModelComposer, "load", side_effect=[m_pk]) as mock_load,
        ):
            self.assertEqual(self.m_mv.load(force=True, options=m_options), m_model)
            mock_download_files.assert_has_calls(
                [
                    mock.call(
                        database_name=None,
                        schema_name=None,
                        model_name=sql_identifier.SqlIdentifier("MODEL"),
                        version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                        target_path=mock.ANY,
                        mode="model",
                        statement_params=mock.ANY,
                    ),
                ]
            )
            mock_load.assert_has_calls(
                [
                    mock.call(mock.ANY, meta_only=False, options=m_options),
                ]
            )

    def _patch_current_role_sql(self, executing_role: str | None, *, owner_in_session: bool = False) -> Any:
        def _sql(query: str) -> mock.MagicMock:
            mock_df = mock.MagicMock()
            if query.startswith("SELECT IS_ROLE_IN_SESSION"):
                mock_df.collect.return_value = [(owner_in_session,)]
            else:
                mock_df.collect.return_value = [] if executing_role is None else [(executing_role,)]
            return mock_df

        return mock.patch.object(self.m_mv._model_ops._session, "sql", side_effect=_sql)

    def test_load_blocked_for_non_owner(self) -> None:
        with (
            mock.patch.object(
                self.m_mv._model_ops,
                "get_model_owner",
                return_value=sql_identifier.SqlIdentifier("PROD_OWNER", case_sensitive=False),
            ),
            mock.patch.object(self.m_mv._model_ops._session, "get_current_role", return_value='"CONSUMER"'),
            self._patch_current_role_sql("CONSUMER"),
            mock.patch.object(self.m_mv._model_ops, "download_files") as mock_download_files,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                rf"\({error_codes.INSUFFICIENT_PRIVILEGES}\).*"
                "only the model's owner role, or a role that inherits it, is permitted",
            ):
                self.m_mv.load()
            mock_download_files.assert_not_called()

    def test_load_allowed_when_owner_role_inherited(self) -> None:
        m_model = mock.MagicMock()
        m_pk = mock.MagicMock()
        m_pk.meta = mock.MagicMock()
        m_pk.model = m_model

        with (
            mock.patch.object(
                self.m_mv._model_ops,
                "get_model_owner",
                return_value=sql_identifier.SqlIdentifier("PROD_OWNER", case_sensitive=False),
            ),
            mock.patch.object(self.m_mv._model_ops._session, "get_current_role", return_value='"CHILD_ROLE"'),
            self._patch_current_role_sql("CHILD_ROLE", owner_in_session=True) as mock_sql,
            mock.patch.object(self.m_mv._model_ops, "download_files"),
            mock.patch.object(model_composer.ModelComposer, "load", side_effect=[m_pk]),
        ):
            self.assertEqual(self.m_mv.load(force=True), m_model)
            mock_sql.assert_any_call("SELECT IS_ROLE_IN_SESSION('PROD_OWNER')")

    def test_load_owner_match_case_insensitive(self) -> None:
        m_model = mock.MagicMock()
        m_pk = mock.MagicMock()
        m_pk.meta = mock.MagicMock()
        m_pk.model = m_model

        with (
            mock.patch.object(
                self.m_mv._model_ops,
                "get_model_owner",
                return_value=sql_identifier.SqlIdentifier("prod_owner", case_sensitive=False),
            ),
            mock.patch.object(self.m_mv._model_ops._session, "get_current_role", return_value='"PROD_OWNER"'),
            self._patch_current_role_sql("PROD_OWNER"),
            mock.patch.object(self.m_mv._model_ops, "download_files"),
            mock.patch.object(model_composer.ModelComposer, "load", side_effect=[m_pk]),
        ):
            self.assertEqual(self.m_mv.load(force=True), m_model)

    @parameterized.parameters(  # type: ignore[misc]
        ("APP-INF-SNF_FRDM_DATA_SCIENCE",),
        ("APP INF ROLE",),
        ("123ROLE",),
    )
    def test_load_owner_match_quoted_role(self, stored_role: str) -> None:
        m_model = mock.MagicMock()
        m_pk = mock.MagicMock()
        m_pk.meta = mock.MagicMock()
        m_pk.model = m_model
        quoted_role = f'"{stored_role}"'

        with (
            mock.patch.object(
                self.m_mv._model_ops,
                "get_model_owner",
                return_value=sql_identifier.SqlIdentifier(stored_role, case_sensitive=True),
            ),
            mock.patch.object(self.m_mv._model_ops._session, "get_current_role", return_value=quoted_role),
            self._patch_current_role_sql(stored_role),
            mock.patch.object(self.m_mv._model_ops, "download_files"),
            mock.patch.object(model_composer.ModelComposer, "load", side_effect=[m_pk]),
        ):
            self.assertEqual(self.m_mv.load(force=True), m_model)

    def test_load_blocked_when_no_active_role(self) -> None:
        with (
            mock.patch.object(
                self.m_mv._model_ops,
                "get_model_owner",
                return_value=sql_identifier.SqlIdentifier("PROD_OWNER", case_sensitive=False),
            ),
            mock.patch.object(self.m_mv._model_ops._session, "get_current_role", return_value=None),
            self._patch_current_role_sql(None),
            mock.patch.object(self.m_mv._model_ops, "download_files") as mock_download_files,
        ):
            with self.assertRaisesRegex(
                RuntimeError, rf"\({error_codes.INSUFFICIENT_PRIVILEGES}\).*no active role on the session"
            ):
                self.m_mv.load()
            mock_download_files.assert_not_called()

    def test_load_uses_executing_role_not_session_primary_role(self) -> None:
        m_model = mock.MagicMock()
        m_pk = mock.MagicMock()
        m_pk.meta = mock.MagicMock()
        m_pk.model = m_model

        with (
            mock.patch.object(
                self.m_mv._model_ops,
                "get_model_owner",
                return_value=sql_identifier.SqlIdentifier("OWNER_RL", case_sensitive=False),
            ),
            mock.patch.object(self.m_mv._model_ops._session, "get_current_role", return_value='"CALLER_RL"'),
            self._patch_current_role_sql("OWNER_RL"),
            mock.patch.object(self.m_mv._model_ops, "download_files"),
            mock.patch.object(model_composer.ModelComposer, "load", side_effect=[m_pk]),
        ):
            self.assertEqual(self.m_mv.load(force=True), m_model)

    def test_set_alias(self) -> None:
        with mock.patch.object(self.m_mv._model_ops, "set_alias") as mock_set_alias:
            self.m_mv.set_alias("ally")
            mock_set_alias.assert_called_once_with(
                alias_name=sql_identifier.SqlIdentifier("ally"),
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_unset_alias(self) -> None:
        with mock.patch.object(self.m_mv._model_ops, "unset_alias") as mock_unset_alias:
            self.m_mv.unset_alias("ally")
            mock_unset_alias.assert_called_once_with(
                version_or_alias_name=sql_identifier.SqlIdentifier("ally"),
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                statement_params=mock.ANY,
            )

    def test_create_service(self) -> None:
        mock_progress_status = create_mock_progress_status()
        with (
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True),
        ):
            mock_event_handler = mock_event_handler_cls.return_value
            mock_event_handler.status.return_value.__enter__.return_value = mock_progress_status

            self.m_mv.create_service(
                service_name="SERVICE",
                image_build_compute_pool="IMAGE_BUILD_COMPUTE_POOL",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                image_repo="IMAGE_REPO",
                min_instances=1,
                max_instances=3,
                cpu_requests="CPU",
                memory_requests="MEMORY",
                gpu_requests="GPU",
                num_workers=1,
                max_batch_rows=1024,
                force_rebuild=True,
                build_external_access_integrations=["EAI"],
                block=True,
            )
            mock_create_service.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier(self.m_mv.model_name),
                version_name=sql_identifier.SqlIdentifier(self.m_mv.version_name),
                service_database_name=None,
                service_schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                image_build_compute_pool_name=sql_identifier.SqlIdentifier("IMAGE_BUILD_COMPUTE_POOL"),
                service_compute_pool_name=sql_identifier.SqlIdentifier("SERVICE_COMPUTE_POOL"),
                image_repo_name="IMAGE_REPO",
                ingress_enabled=False,
                min_instances=1,
                max_instances=3,
                cpu_requests="CPU",
                memory_requests="MEMORY",
                gpu_requests="GPU",
                num_workers=1,
                max_batch_rows=1024,
                force_rebuild=True,
                build_external_access_integrations=[sql_identifier.SqlIdentifier("EAI")],
                block=True,
                statement_params=mock.ANY,
                progress_status=mock_progress_status,
                inference_engine_args=None,
                autocapture=None,
                feature_sources_per_function=None,
                adapters=None,
            )

    def test_create_service_same_pool(self) -> None:
        mock_progress_status = create_mock_progress_status()
        with (
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True),
        ):
            mock_event_handler = mock_event_handler_cls.return_value
            mock_event_handler.status.return_value.__enter__.return_value = mock_progress_status

            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                image_repo="IMAGE_REPO",
                min_instances=0,
                max_instances=3,
                cpu_requests="CPU",
                memory_requests="MEMORY",
                gpu_requests="GPU",
                num_workers=1,
                max_batch_rows=1024,
                force_rebuild=True,
                build_external_access_integrations=["EAI"],
                block=True,
            )
            mock_create_service.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier(self.m_mv.model_name),
                version_name=sql_identifier.SqlIdentifier(self.m_mv.version_name),
                service_database_name=None,
                service_schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                image_build_compute_pool_name=sql_identifier.SqlIdentifier("SERVICE_COMPUTE_POOL"),
                service_compute_pool_name=sql_identifier.SqlIdentifier("SERVICE_COMPUTE_POOL"),
                image_repo_name="IMAGE_REPO",
                ingress_enabled=False,
                min_instances=0,
                max_instances=3,
                cpu_requests="CPU",
                memory_requests="MEMORY",
                gpu_requests="GPU",
                num_workers=1,
                max_batch_rows=1024,
                force_rebuild=True,
                build_external_access_integrations=[sql_identifier.SqlIdentifier("EAI")],
                block=True,
                statement_params=mock.ANY,
                progress_status=mock_progress_status,
                inference_engine_args=None,
                autocapture=None,
                feature_sources_per_function=None,
                adapters=None,
            )

    def test_create_service_no_eai(self) -> None:
        mock_progress_status = create_mock_progress_status()
        with (
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True),
        ):
            mock_event_handler = mock_event_handler_cls.return_value
            mock_event_handler.status.return_value.__enter__.return_value = mock_progress_status

            self.m_mv.create_service(
                service_name="SERVICE",
                image_build_compute_pool="IMAGE_BUILD_COMPUTE_POOL",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                image_repo="IMAGE_REPO",
                min_instances=2,
                max_instances=3,
                cpu_requests="CPU",
                memory_requests="MEMORY",
                gpu_requests="GPU",
                num_workers=1,
                max_batch_rows=1024,
                force_rebuild=True,
                block=True,
            )
            mock_create_service.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier(self.m_mv.model_name),
                version_name=sql_identifier.SqlIdentifier(self.m_mv.version_name),
                service_database_name=None,
                service_schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                image_build_compute_pool_name=sql_identifier.SqlIdentifier("IMAGE_BUILD_COMPUTE_POOL"),
                service_compute_pool_name=sql_identifier.SqlIdentifier("SERVICE_COMPUTE_POOL"),
                image_repo_name="IMAGE_REPO",
                ingress_enabled=False,
                min_instances=2,
                max_instances=3,
                cpu_requests="CPU",
                memory_requests="MEMORY",
                gpu_requests="GPU",
                num_workers=1,
                max_batch_rows=1024,
                force_rebuild=True,
                build_external_access_integrations=None,
                block=True,
                statement_params=mock.ANY,
                progress_status=mock_progress_status,
                inference_engine_args=None,
                autocapture=None,
                feature_sources_per_function=None,
                adapters=None,
            )

    def test_create_service_async_job(self) -> None:
        mock_progress_status = create_mock_progress_status()
        with (
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True),
        ):
            mock_event_handler = mock_event_handler_cls.return_value
            mock_event_handler.status.return_value.__enter__.return_value = mock_progress_status

            self.m_mv.create_service(
                service_name="SERVICE",
                image_build_compute_pool="IMAGE_BUILD_COMPUTE_POOL",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                image_repo="IMAGE_REPO",
                min_instances=3,
                max_instances=3,
                cpu_requests="CPU",
                memory_requests="MEMORY",
                gpu_requests="GPU",
                num_workers=1,
                max_batch_rows=1024,
                force_rebuild=True,
                build_external_access_integrations=["EAI"],
                block=False,
            )
            mock_create_service.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier(self.m_mv.model_name),
                version_name=sql_identifier.SqlIdentifier(self.m_mv.version_name),
                service_database_name=None,
                service_schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                image_build_compute_pool_name=sql_identifier.SqlIdentifier("IMAGE_BUILD_COMPUTE_POOL"),
                service_compute_pool_name=sql_identifier.SqlIdentifier("SERVICE_COMPUTE_POOL"),
                image_repo_name="IMAGE_REPO",
                ingress_enabled=False,
                min_instances=3,
                max_instances=3,
                cpu_requests="CPU",
                memory_requests="MEMORY",
                gpu_requests="GPU",
                num_workers=1,
                max_batch_rows=1024,
                force_rebuild=True,
                build_external_access_integrations=[sql_identifier.SqlIdentifier("EAI")],
                block=False,
                statement_params=mock.ANY,
                progress_status=mock_progress_status,
                inference_engine_args=None,
                autocapture=None,
                feature_sources_per_function=None,
                adapters=None,
            )

    def test_list_services(self) -> None:
        data = [
            {
                "name": "a.b.c",
                "inference_endpoint": "fooendpoint",
                "internal_endpoint": "http://abc.internal:8000",
                "autocapture_enabled": True,
            },
            {
                "name": "d.e.f",
                "inference_endpoint": "bazendpoint",
                "internal_endpoint": "http://def.internal:9090",
                "autocapture_enabled": False,
            },
            {
                "name": "g.h.i",
                "inference_endpoint": "bazendpoint",
                "internal_endpoint": "http://def.internal:9090",
                "autocapture_enabled": False,
            },
        ]
        m_df = pd.DataFrame(data)
        with mock.patch.object(
            self.m_mv._model_ops,
            attribute="show_services",
            return_value=data,
        ) as mock_get_functions:
            pd.testing.assert_frame_equal(m_df, self.m_mv.list_services())
            mock_get_functions.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                statement_params=mock.ANY,
            )

    def test_delete_service_empty(self) -> None:
        with self.assertRaisesRegex(ValueError, "service_name cannot be empty."):
            self.m_mv.delete_service("")

    def test_delete_service(self) -> None:
        with mock.patch.object(self.m_mv._model_ops, attribute="delete_service") as mock_delete_service:
            self.m_mv.delete_service("c")

            mock_delete_service.assert_called_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                service_database_name=None,
                service_schema_name=None,
                service_name=sql_identifier.SqlIdentifier("c"),
                statement_params=mock.ANY,
            )

        with mock.patch.object(self.m_mv._model_ops, attribute="delete_service") as mock_delete_service:
            self.m_mv.delete_service("a.b.c")

            mock_delete_service.assert_called_with(
                database_name=None,
                schema_name=None,
                model_name=sql_identifier.SqlIdentifier("MODEL"),
                version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
                service_database_name=sql_identifier.SqlIdentifier("a"),
                service_schema_name=sql_identifier.SqlIdentifier("b"),
                service_name=sql_identifier.SqlIdentifier("c"),
                statement_params=mock.ANY,
            )

    def test_create_service_with_inference_engine_options(self) -> None:
        """Test create_service with inference engine options."""
        with (
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch.object(
                self.m_mv, "_check_huggingface_vllm_supported_model"
            ) as mock_check_huggingface_vllm_supported_model,
            mock.patch.object(
                self.m_mv._model_ops,
                "_fetch_model_spec",
                return_value=_legacy_model_spec(
                    model_type="huggingface_pipeline",
                    models={
                        "model1": {
                            "model_type": "huggingface_pipeline",
                            "options": {"task": "text-generation"},
                        }
                    },
                    runtimes={
                        "gpu": {
                            "cuda_version": "11.8",
                        }
                    },
                ),
            ),
        ):
            # Test with inference engine and GPU
            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                image_repo="IMAGE_REPO",
                gpu_requests="4",
                inference_engine_options={
                    "engine": inference_engine.InferenceEngine.VLLM,
                    "engine_args_override": ["--max_tokens=1000", "--temperature=0.8"],
                },
            )

            # This check should happen when inference_engine_options is provided
            mock_check_huggingface_vllm_supported_model.assert_called_once()

            # Verify that inference engine args were passed through unchanged
            mock_create_service.assert_called_once()
            call_args = mock_create_service.call_args

            # Check that inference_engine is passed correctly
            self.assertEqual(
                call_args.kwargs["inference_engine_args"].inference_engine, inference_engine.InferenceEngine.VLLM
            )

            self.assertEqual(
                call_args.kwargs["inference_engine_args"].inference_engine_args_override,
                ["--max_tokens=1000", "--temperature=0.8"],
            )

    def test_create_service_without_inference_engine_options(self) -> None:
        """Test create_service without inference engine options to ensure existing behavior is preserved."""
        with (
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True),
        ):
            # Test without inference_engine_options
            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                image_repo="IMAGE_REPO",
                gpu_requests="2",
            )

            # Verify that None is passed for inference engine parameters
            mock_create_service.assert_called_once()
            call_args = mock_create_service.call_args

            self.assertIsNone(call_args.kwargs["inference_engine_args"])

    def test_create_service_with_python_generic_inference_engine(self) -> None:
        """Test create_service with PYTHON_GENERIC inference engine options.

        When PYTHON_GENERIC is specified, it should:
        - NOT call _check_huggingface_vllm_supported_model (VLLM-only validation)
        - Pass the inference engine args directly to create_service
        """
        with (
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch.object(
                self.m_mv, "_check_huggingface_vllm_supported_model"
            ) as mock_check_huggingface_vllm_supported_model,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True),
        ):
            # Test with PYTHON_GENERIC inference engine
            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                image_repo="IMAGE_REPO",
                gpu_requests="2",
                inference_engine_options={
                    "engine": inference_engine.InferenceEngine.PYTHON_GENERIC,
                },
            )

            # HuggingFace/VLLM validation should NOT be called for PYTHON_GENERIC
            mock_check_huggingface_vllm_supported_model.assert_not_called()

            # Verify create_service was called with the correct inference_engine_args
            mock_create_service.assert_called_once()
            call_args = mock_create_service.call_args

            # Check that inference_engine is passed correctly
            self.assertEqual(
                call_args.kwargs["inference_engine_args"].inference_engine,
                inference_engine.InferenceEngine.PYTHON_GENERIC,
            )

            self.assertIsNone(call_args.kwargs["inference_engine_args"].inference_engine_args_override)

    def test_create_service_with_python_generic_inference_engine_with_args_override(self) -> None:
        """Test create_service with PYTHON_GENERIC inference engine with custom args override."""
        with (
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch.object(
                self.m_mv, "_check_huggingface_vllm_supported_model"
            ) as mock_check_huggingface_vllm_supported_model,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True),
        ):
            # Test with PYTHON_GENERIC inference engine and custom args
            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                image_repo="IMAGE_REPO",
                gpu_requests="2",
                inference_engine_options={
                    "engine": inference_engine.InferenceEngine.PYTHON_GENERIC,
                    "engine_args_override": ["--custom-arg=value", "--another-arg"],
                },
            )

            # HuggingFace/VLLM validation should NOT be called for PYTHON_GENERIC
            mock_check_huggingface_vllm_supported_model.assert_not_called()

            # Verify create_service was called with the correct inference_engine_args
            mock_create_service.assert_called_once()
            call_args = mock_create_service.call_args

            # Check that inference_engine is passed correctly
            self.assertEqual(
                call_args.kwargs["inference_engine_args"].inference_engine,
                inference_engine.InferenceEngine.PYTHON_GENERIC,
            )

            self.assertEqual(
                call_args.kwargs["inference_engine_args"].inference_engine_args_override,
                ["--custom-arg=value", "--another-arg"],
            )

    def test_create_service_rejects_all_table_functions(self) -> None:
        self.m_mv._functions = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": "predict_table",
                    "target_method": "predict_table",
                    "target_method_function_type": "TABLE_FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": True,
                    "is_object_output": True,
                }
            ),
        ]
        with self.assertRaisesRegex(ValueError, "predict_table.*Consider using batch inference jobs instead"):
            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                image_repo="IMAGE_REPO",
            )

    def test_create_service_warns_for_mixed_functions_with_table_function(self) -> None:
        mock_progress_status = create_mock_progress_status()
        self.m_mv._functions = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": "predict",
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": "predict_table",
                    "target_method": "predict_table",
                    "target_method_function_type": "TABLE_FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": True,
                    "is_object_output": True,
                }
            ),
        ]
        with (
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True),
        ):
            mock_event_handler = mock_event_handler_cls.return_value
            mock_event_handler.status.return_value.__enter__.return_value = mock_progress_status

            with self.assertWarnsRegex(UserWarning, "predict_table.*will not be available in the service"):
                self.m_mv.create_service(
                    service_name="SERVICE",
                    service_compute_pool="SERVICE_COMPUTE_POOL",
                    image_repo="IMAGE_REPO",
                )
            mock_create_service.assert_called_once()

    def test_create_service_allows_table_functions_when_service_table_functions_enabled(self) -> None:
        mock_progress_status = create_mock_progress_status()
        self.m_mv._functions = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": "predict_table",
                    "target_method": "predict_table",
                    "target_method_function_type": "TABLE_FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": True,
                    "is_object_output": True,
                }
            ),
        ]
        with (
            mock.patch.object(
                pc.PlatformCapabilities,
                "is_model_service_table_functions_enabled",
                autospec=True,
                return_value=True,
            ),
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True),
            warnings.catch_warnings(record=True) as caught_warnings,
        ):
            warnings.simplefilter("always")
            mock_event_handler = mock_event_handler_cls.return_value
            mock_event_handler.status.return_value.__enter__.return_value = mock_progress_status

            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                image_repo="IMAGE_REPO",
            )
            mock_create_service.assert_called_once()
            self.assertFalse([w for w in caught_warnings if "TABLE_FUNCTION" in str(w.message)])

    def test_run_service_table_function_method(self) -> None:
        m_df = mock_data_frame.MockDataFrame()
        self.m_mv._functions = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict_table"',
                    "target_method": "predict_table",
                    "target_method_function_type": "TABLE_FUNCTION",
                    "signature": _DUMMY_SIG["predict_table"],
                    "is_partitioned": True,
                    "is_object_output": True,
                }
            ),
        ]

        with (
            mock.patch.object(self.m_mv._model_ops, "invoke_method", return_value=m_df) as mock_invoke_method,
            mock.patch.object(
                self.m_mv._model_ops,
                "_fetch_model_spec_and_target_platforms",
                return_value=(_legacy_model_spec(), None),
            ),
        ):
            self.m_mv.run(
                m_df,
                service_name="SERVICE",
                function_name='"predict_table"',
                partition_column="PARTITION_COLUMN",
            )
            mock_invoke_method.assert_called_once_with(
                method_name='"predict_table"',
                method_function_type="TABLE_FUNCTION",
                signature=_DUMMY_SIG["predict_table"],
                X=m_df,
                database_name=None,
                schema_name=None,
                service_name=sql_identifier.SqlIdentifier("SERVICE"),
                strict_input_validation=False,
                partition_column="PARTITION_COLUMN",
                statement_params=mock.ANY,
                is_partitioned=True,
                explain_case_sensitive=False,
                params=None,
                is_object_output=True,
            )

    def test_repr_html_happy_path_with_functions_and_metrics(self) -> None:
        """Test _repr_html_ method with functions and metrics present."""
        # Mock model signature with _repr_html_ method
        mock_signature = mock.MagicMock()
        mock_signature._repr_html_.return_value = "<div>Mock Signature HTML</div>"

        m_functions = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict"',
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": mock_signature,
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict_table"',
                    "target_method": "predict_table",
                    "target_method_function_type": "TABLE_FUNCTION",
                    "signature": mock_signature,
                    "is_partitioned": True,
                    "is_object_output": True,
                }
            ),
        ]

        self.m_mv._functions = m_functions

        # Mock the various methods used in _repr_html_
        with (
            mock.patch.object(self.m_mv, "get_model_task", return_value=task.Task.TABULAR_REGRESSION) as mock_get_task,
            mock.patch.object(self.m_mv, "show_functions", return_value=m_functions) as mock_show_functions,
            mock.patch.object(
                self.m_mv, "show_metrics", return_value={"accuracy": 0.95, "precision": 0.87, "recall": None}
            ) as mock_show_metrics,
            mock.patch.object(
                type(self.m_mv), "description", new_callable=mock.PropertyMock, return_value="Test model version"
            ),
        ):
            html = self.m_mv._repr_html_()

            # Verify basic structure and content
            self.assertIn("Model Version Details", html)
            self.assertIn("MODEL", html)  # model name
            self.assertIn('"v1"', html)  # version name
            self.assertIn('TEMP."test".MODEL', html)  # fully qualified name
            self.assertIn("Test model version", html)  # description
            self.assertIn("TABULAR_REGRESSION", html)  # task

            # Verify functions section
            self.assertIn("Functions", html)
            self.assertIn('"predict"', html)
            self.assertIn('"predict_table"', html)
            self.assertIn("FUNCTION", html)
            self.assertIn("TABLE_FUNCTION", html)
            self.assertIn("False", html)  # is_partitioned for predict
            self.assertIn("True", html)  # is_partitioned for predict_table
            self.assertIn("Mock Signature HTML", html)  # signature HTML

            # Verify metrics section
            self.assertIn("Metrics", html)
            self.assertIn("accuracy", html)
            self.assertIn("0.95", html)
            self.assertIn("precision", html)
            self.assertIn("0.87", html)
            self.assertIn("recall", html)
            self.assertIn("N/A", html)  # None value displayed as N/A

            # Verify method calls
            mock_get_task.assert_called_once()
            mock_show_functions.assert_called_once()
            mock_show_metrics.assert_called_once()

    def test_repr_html_happy_path_no_functions_no_metrics(self) -> None:
        """Test _repr_html_ method with no functions and no metrics."""
        with (
            mock.patch.object(self.m_mv, "get_model_task", return_value=task.Task.TABULAR_BINARY_CLASSIFICATION),
            mock.patch.object(self.m_mv, "show_functions", return_value=[]),
            mock.patch.object(self.m_mv, "show_metrics", return_value={}),
            mock.patch.object(type(self.m_mv), "description", new_callable=mock.PropertyMock, return_value=""),
        ):
            html = self.m_mv._repr_html_()

            # Verify basic structure
            self.assertIn("Model Version Details", html)
            self.assertIn("MODEL", html)
            self.assertIn('"v1"', html)
            self.assertIn("TABULAR_BINARY_CLASSIFICATION", html)

            # Verify empty states
            self.assertIn("No functions available", html)
            self.assertIn("No metrics available", html)

    def test_repr_html_happy_path_signature_fallback(self) -> None:
        """Test _repr_html_ method when signature._repr_html_() fails and falls back to string representation."""
        # Mock signature that raises exception in _repr_html_
        mock_signature = mock.MagicMock()
        mock_signature._repr_html_.side_effect = Exception("Signature HTML error")
        # Mock the string representation by setting configure_mock
        mock_signature.configure_mock(**{"__str__.return_value": "ModelSignature(inputs=[...], outputs=[...])"})

        m_functions = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"predict"',
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": mock_signature,
                    "is_partitioned": False,
                    "is_object_output": True,
                }
            ),
        ]

        with (
            mock.patch.object(self.m_mv, "get_model_task", return_value=task.Task.TABULAR_REGRESSION),
            mock.patch.object(self.m_mv, "show_functions", return_value=m_functions),
            mock.patch.object(self.m_mv, "show_metrics", return_value={"f1_score": 0.89}),
            mock.patch.object(
                type(self.m_mv), "description", new_callable=mock.PropertyMock, return_value="Fallback test"
            ),
        ):
            html = self.m_mv._repr_html_()

            # Verify fallback to string representation in <pre> tag
            self.assertIn("<pre style='margin: 5px 0;'>", html)
            self.assertIn("ModelSignature(inputs=[...], outputs=[...])", html)
            self.assertIn("f1_score", html)
            self.assertIn("0.89", html)

    def test_repr_html_happy_path_mixed_metric_values(self) -> None:
        """Test _repr_html_ method with various metric value types."""
        with (
            mock.patch.object(self.m_mv, "get_model_task", return_value=task.Task.TABULAR_MULTI_CLASSIFICATION),
            mock.patch.object(self.m_mv, "show_functions", return_value=[]),
            mock.patch.object(
                self.m_mv,
                "show_metrics",
                return_value={
                    "string_metric": "excellent",
                    "int_metric": 42,
                    "float_metric": 3.14159,
                    "none_metric": None,
                    "bool_metric": True,
                    "list_metric": [1, 2, 3],
                },
            ),
            mock.patch.object(
                type(self.m_mv), "description", new_callable=mock.PropertyMock, return_value="Mixed metrics test"
            ),
        ):
            html = self.m_mv._repr_html_()

            # Verify all metric types are displayed correctly
            self.assertIn("string_metric", html)
            self.assertIn("excellent", html)
            self.assertIn("int_metric", html)
            self.assertIn("42", html)
            self.assertIn("float_metric", html)
            self.assertIn("3.14159", html)
            self.assertIn("none_metric", html)
            self.assertIn("N/A", html)  # None displays as N/A
            self.assertIn("bool_metric", html)
            self.assertIn("True", html)
            self.assertIn("list_metric", html)
            self.assertIn("[1, 2, 3]", html)

    def test_repr_html_happy_path_function_details(self) -> None:
        """Test _repr_html_ method with detailed function information."""
        mock_signature = mock.MagicMock()
        mock_signature._repr_html_.return_value = "<div class='signature'>Detailed Signature</div>"

        m_functions = [
            model_manifest_schema.ModelFunctionInfo(
                {
                    "name": '"custom_predict"',
                    "target_method": "custom_predict_method",
                    "target_method_function_type": "TABLE_FUNCTION",
                    "signature": mock_signature,
                    "is_partitioned": True,
                    "is_object_output": True,
                }
            ),
        ]

        with (
            mock.patch.object(self.m_mv, "get_model_task", return_value=task.Task.TABULAR_RANKING),
            mock.patch.object(self.m_mv, "show_functions", return_value=m_functions),
            mock.patch.object(self.m_mv, "show_metrics", return_value={"auc": 0.92}),
            mock.patch.object(
                type(self.m_mv), "description", new_callable=mock.PropertyMock, return_value="Custom function test"
            ),
        ):
            html = self.m_mv._repr_html_()

            # Verify function details are displayed correctly
            self.assertIn('"custom_predict"', html)
            self.assertIn("custom_predict_method", html)
            self.assertIn("TABLE_FUNCTION", html)
            self.assertIn("True", html)  # is_partitioned
            self.assertIn("Detailed Signature", html)

            # Verify details structure
            self.assertIn("Target Method:", html)
            self.assertIn("Function Type:", html)
            self.assertIn("Partitioned:", html)
            self.assertIn("Signature:", html)

            # Verify collapsible structure
            self.assertIn("<details", html)
            self.assertIn("<summary", html)

    def test_get_inference_engine_args(self) -> None:
        # Test with None
        inference_engine_args = inference_engine_utils._get_inference_engine_args(None)
        self.assertIsNone(inference_engine_args)

        # Test with empty inference_engine_options
        inference_engine_args = inference_engine_utils._get_inference_engine_args({})
        self.assertIsNone(inference_engine_args)

        # Test with inference_engine_options missing inference_engine key
        with self.assertRaises(ValueError) as cm:
            inference_engine_utils._get_inference_engine_args({"other_key": "value"})
        self.assertEqual(str(cm.exception), "'engine' field is required in inference_engine_options")

        # Test with only engine (no args_override)
        inference_engine_options: dict[str, Any] = {"engine": inference_engine.InferenceEngine.VLLM}
        inference_engine_args = inference_engine_utils._get_inference_engine_args(inference_engine_options)
        assert inference_engine_args is not None
        self.assertEqual(inference_engine_args.inference_engine, inference_engine.InferenceEngine.VLLM)
        self.assertIsNone(inference_engine_args.inference_engine_args_override)

        # Test with inference_engine and args_override
        inference_engine_options = {
            "engine": inference_engine.InferenceEngine.VLLM,
            "engine_args_override": ["--max_tokens=100", "--temperature=0.7"],
        }
        inference_engine_args = inference_engine_utils._get_inference_engine_args(inference_engine_options)
        assert inference_engine_args is not None
        self.assertEqual(inference_engine_args.inference_engine, inference_engine.InferenceEngine.VLLM)
        self.assertEqual(
            inference_engine_args.inference_engine_args_override, ["--max_tokens=100", "--temperature=0.7"]
        )

        # Test with inference_engine and empty args_override
        inference_engine_options = {
            "engine": inference_engine.InferenceEngine.VLLM,
            "engine_args_override": [],
        }
        inference_engine_args = inference_engine_utils._get_inference_engine_args(inference_engine_options)
        assert inference_engine_args is not None
        self.assertEqual(inference_engine_args.inference_engine, inference_engine.InferenceEngine.VLLM)
        self.assertEqual(inference_engine_args.inference_engine_args_override, [])

    def test_can_run_on_gpu(self) -> None:
        """Test _can_run_on_gpu method."""
        # Test successful case - model spec with gpu runtime
        with mock.patch.object(
            self.m_mv._model_ops,
            "_fetch_model_spec",
            return_value=_legacy_model_spec(
                model_type="huggingface_pipeline",
                runtimes={
                    "gpu": {
                        "version": "1.0",
                    }
                },
            ),
        ) as mock_fetch:
            result = self.m_mv._can_run_on_gpu()
            self.assertTrue(result)
            mock_fetch.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=self.m_mv._model_name,
                version_name=self.m_mv._version_name,
                statement_params=None,
            )

        # Reset the cached model spec
        self.m_mv._model_spec = None

        # Test case - model spec without runtimes section
        with mock.patch.object(
            self.m_mv._model_ops,
            "_fetch_model_spec",
            return_value=_legacy_model_spec(model_type="sklearn"),
        ):
            result = self.m_mv._can_run_on_gpu()
            self.assertFalse(result)

        # Reset the cached model spec
        self.m_mv._model_spec = None

        # Test case - model spec with runtimes but no gpu
        with mock.patch.object(
            self.m_mv._model_ops,
            "_fetch_model_spec",
            return_value=_legacy_model_spec(
                model_type="tensorflow",
                runtimes={
                    "cpu": {
                        "version": "1.0",
                    }
                },
            ),
        ):
            result = self.m_mv._can_run_on_gpu()
            self.assertFalse(result)

        # Reset the cached model spec
        self.m_mv._model_spec = None

        # Test case - model spec with empty runtimes
        with mock.patch.object(
            self.m_mv._model_ops,
            "_fetch_model_spec",
            return_value=_legacy_model_spec(model_type="pytorch", runtimes={}),
        ):
            result = self.m_mv._can_run_on_gpu()
            self.assertFalse(result)

        # Reset the cached model spec
        self.m_mv._model_spec = None

        # Test with statement_params
        test_statement_params = {"test_key": "test_value"}
        with mock.patch.object(
            self.m_mv._model_ops,
            "_fetch_model_spec",
            return_value=_legacy_model_spec(
                model_type="huggingface_pipeline",
                runtimes={
                    "gpu": {
                        "version": "1.0",
                    }
                },
            ),
        ) as mock_fetch:
            result = self.m_mv._can_run_on_gpu(statement_params=test_statement_params)
            self.assertTrue(result)
            mock_fetch.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=self.m_mv._model_name,
                version_name=self.m_mv._version_name,
                statement_params=test_statement_params,
            )

    def test_model_spec_v2_spcs_target_reports_gpu_support_without_runtimes_section(self) -> None:
        self.m_mv._model_spec = _model_spec_v2()

        self.assertTrue(self.m_mv._can_run_on_gpu())

    def test_model_spec_v2_non_huggingface_model_is_rejected_for_vllm(self) -> None:
        self.m_mv._model_spec = _model_spec_v2()

        with self.assertRaisesRegex(
            ValueError,
            "Inference engine is only supported for HuggingFace vLLM supported models. "
            "Found model_type: custom_runtime",
        ):
            self.m_mv._check_huggingface_vllm_supported_model()

    def test_model_spec_v2_huggingface_model_passes_vllm_validation(self) -> None:
        serialized_signatures = {
            function_name: signature.to_dict()
            for function_name, signature in openai_signatures.OPENAI_CHAT_SIGNATURE.items()
        }
        self.m_mv._model_spec = _model_spec_v2(
            framework="HUGGINGFACE_PIPELINE",
            task_name="text-generation",
            signature=serialized_signatures["__call__"],
        )

        self.m_mv._check_huggingface_vllm_supported_model()

    @parameterized.named_parameters(  # type: ignore[misc]
        (
            "legacy",
            legacy_model_spec.LegacyModelSpec(
                cast(
                    model_meta_schema.ModelMetadataDict,
                    {
                        "version": "1",
                        "model_type": "custom",
                        "models": {},
                        "signatures": {},
                        "env": {},
                        "method_options": {"predict": {"case_sensitive": False}},
                        "case_sensitive": True,
                    },
                )
            ),
        ),
        (
            "model_spec_v2",
            _model_spec_v2(
                method_options={"predict": {"case_sensitive": False}},
                case_sensitive=True,
            ),
        ),
    )
    def test_explain_case_sensitivity_uses_model_spec_interface(
        self, parsed_model_spec: legacy_model_spec.LegacyModelSpec | model_extension_spec.ModelExtensionSpecV2
    ) -> None:
        self.m_mv._model_spec = parsed_model_spec
        function_info = model_manifest_schema.ModelFunctionInfo(
            name="explain_predict",
            target_method="explain_predict",
            target_method_function_type=model_manifest_schema.ModelMethodFunctionTypes.TABLE_FUNCTION.value,
            signature=_DUMMY_SIG["explain_table"],
            is_partitioned=False,
            is_object_output=True,
        )

        self.assertFalse(self.m_mv._determine_explain_case_sensitivity(function_info))

    def test_check_huggingface_vllm_supported_model(self) -> None:
        """Test _check_huggingface_vllm_supported_model method."""
        # Test successful case - HuggingFace text-generation model
        # Serialize the OPENAI_CHAT_SIGNATURE to match what the model spec returns
        serialized_signatures = {
            func_name: sig_obj.to_dict() for func_name, sig_obj in openai_signatures.OPENAI_CHAT_SIGNATURE.items()
        }

        with mock.patch.object(
            self.m_mv._model_ops,
            "_fetch_model_spec",
            return_value=_legacy_model_spec(
                model_type="huggingface_pipeline",
                signatures=serialized_signatures,
                models={
                    "model1": {
                        "model_type": "huggingface_pipeline",
                        "options": {"task": "text-generation"},
                    }
                },
            ),
        ) as mock_fetch:
            # Should not raise any exception
            self.m_mv._check_huggingface_vllm_supported_model()
            mock_fetch.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=self.m_mv._model_name,
                version_name=self.m_mv._version_name,
                statement_params=None,
            )

        # Reset the cached model spec
        self.m_mv._model_spec = None

        # Test successful case - HuggingFace image-text-to-text model
        with mock.patch.object(
            self.m_mv._model_ops,
            "_fetch_model_spec",
            return_value=_legacy_model_spec(
                model_type="huggingface_pipeline",
                signatures=serialized_signatures,
                models={
                    "model1": {
                        "model_type": "huggingface_pipeline",
                        "options": {"task": "image-text-to-text"},
                    }
                },
            ),
        ) as mock_fetch:
            # Should not raise any exception
            self.m_mv._check_huggingface_vllm_supported_model()
            mock_fetch.assert_called_once_with(
                database_name=None,
                schema_name=None,
                model_name=self.m_mv._model_name,
                version_name=self.m_mv._version_name,
                statement_params=None,
            )

        # Reset the cached model spec
        self.m_mv._model_spec = None

        # Test failure case - not a HuggingFace model
        with mock.patch.object(
            self.m_mv._model_ops,
            "_fetch_model_spec",
            return_value=_legacy_model_spec(
                model_type="sklearn",
                models={"model1": {"model_type": "sklearn"}},
            ),
        ):
            with self.assertRaises(ValueError) as cm:
                self.m_mv._check_huggingface_vllm_supported_model()
            self.assertIn("Inference engine is only supported for HuggingFace vLLM supported models", str(cm.exception))
            self.assertIn("Found model_type: sklearn", str(cm.exception))

        # Reset the cached model spec
        self.m_mv._model_spec = None

        # Test failure case - HuggingFace model but wrong task
        with mock.patch.object(
            self.m_mv._model_ops,
            "_fetch_model_spec",
            return_value=_legacy_model_spec(
                model_type="huggingface_pipeline",
                models={
                    "model1": {
                        "model_type": "huggingface_pipeline",
                        "options": {"task": "image-classification"},
                    }
                },
            ),
        ):
            with self.assertRaises(ValueError) as cm:
                self.m_mv._check_huggingface_vllm_supported_model()
            self.assertIn("Inference engine is only supported for vLLM supported tasks", str(cm.exception))
            self.assertIn("Found task(s): image-classification", str(cm.exception))

        # Reset the cached model spec
        self.m_mv._model_spec = None

        # Test failure case - HuggingFace model with no task
        with mock.patch.object(
            self.m_mv._model_ops,
            "_fetch_model_spec",
            return_value=_legacy_model_spec(
                model_type="huggingface_pipeline",
                models={
                    "model1": {
                        "model_type": "huggingface_pipeline",
                        "options": {},
                    }
                },
            ),
        ):
            with self.assertRaises(ValueError) as cm:
                self.m_mv._check_huggingface_vllm_supported_model()
            self.assertIn("Inference engine is only supported for vLLM supported tasks", str(cm.exception))
            self.assertIn("No task found in model spec.", str(cm.exception))

        # Reset the cached model spec
        self.m_mv._model_spec = None

        # Test failure case - HuggingFace text-generation model but wrong signature
        wrong_signature = {
            "__call__": {
                "inputs": [{"name": "input", "type": "STRING", "nullable": True}],
                "outputs": [{"name": "output", "type": "STRING", "nullable": True}],
            }
        }
        with mock.patch.object(
            self.m_mv._model_ops,
            "_fetch_model_spec",
            return_value=_legacy_model_spec(
                model_type="huggingface_pipeline",
                signatures=wrong_signature,
                models={
                    "model1": {
                        "model_type": "huggingface_pipeline",
                        "options": {"task": "text-generation"},
                    }
                },
            ),
        ):
            with self.assertRaises(ValueError) as cm:
                self.m_mv._check_huggingface_vllm_supported_model()
            self.assertIn(
                "Inference engine requires the model to be logged with one of the following signatures",
                str(cm.exception),
            )

        # Reset the cached model spec
        self.m_mv._model_spec = None

        # Test successful case - signature with ParamSpec (tests future ParamSpec support)
        test_signature_with_params = model_signature.ModelSignature(
            inputs=[
                model_signature.FeatureGroupSpec(
                    name="messages",
                    specs=[
                        model_signature.FeatureSpec(name="content", dtype=model_signature.DataType.STRING),
                        model_signature.FeatureSpec(name="role", dtype=model_signature.DataType.STRING),
                    ],
                    shape=(-1,),
                ),
            ],
            outputs=[
                model_signature.FeatureSpec(name="response", dtype=model_signature.DataType.STRING),
            ],
            params=[
                model_signature.ParamSpec(name="temperature", dtype=model_signature.DataType.DOUBLE, default_value=1.0),
                model_signature.ParamSpec(name="max_tokens", dtype=model_signature.DataType.INT64, default_value=100),
            ],
        )
        test_signature_dict = {"__call__": test_signature_with_params}
        serialized_paramspec_signature = {
            func_name: sig_obj.to_dict() for func_name, sig_obj in test_signature_dict.items()
        }

        with mock.patch(
            "snowflake.ml.model._client.model.model_version_impl.VALID_OPENAI_SIGNATURES",
            [test_signature_dict],
        ):
            with mock.patch.object(
                self.m_mv._model_ops,
                "_fetch_model_spec",
                return_value=_legacy_model_spec(
                    model_type="huggingface_pipeline",
                    signatures=serialized_paramspec_signature,
                    models={
                        "model1": {
                            "model_type": "huggingface_pipeline",
                            "options": {"task": "text-generation"},
                        }
                    },
                ),
            ):
                # Should not raise - signature with ParamSpec is valid when in VALID_OPENAI_SIGNATURES
                self.m_mv._check_huggingface_vllm_supported_model()

    def test_create_service_forwards_feature_sources_per_function(self) -> None:
        # The mapping must reach ServiceOperator.create_service unmodified;
        # downstream layers handle validation and serialization.
        mock_progress_status = create_mock_progress_status()
        sentinel_feature_sources = {"predict": [mock.sentinel.feature_view]}
        with (
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True),
        ):
            mock_event_handler = mock_event_handler_cls.return_value
            mock_event_handler.status.return_value.__enter__.return_value = mock_progress_status

            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                feature_sources_per_function=sentinel_feature_sources,
            )
        _, kwargs = mock_create_service.call_args
        self.assertIs(kwargs["feature_sources_per_function"], sentinel_feature_sources)

    def test_run_batch_forwards_specs_and_resolved_function(self) -> None:
        input_df = mock.MagicMock(spec=dataframe.DataFrame)

        output_spec = batch_inference_job_specs.OutputSpec(stage_location="@output_stage")
        input_spec = batch_inference_job_specs.InputSpec(params={"k": "v"})
        resources_spec = batch_inference_job_specs.ResourcesSpec(cpu_requests="1")
        inference_spec = batch_inference_job_specs.InferenceSpec(num_workers=2)
        image_build_spec = batch_inference_job_specs.ImageBuildSpec(image_repo="DB.SCHEMA.REPO")
        mock_job = mock.MagicMock(spec=job.MLJob)

        with (
            mock.patch.object(
                self.m_mv,
                "_get_function_info",
                return_value={
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                },
            ),
            mock.patch.object(
                self.m_mv._service_ops, "execute_inference_job_service", return_value=mock_job
            ) as mock_execute,
        ):
            result = self.m_mv.run_batch(
                input_df,
                compute_pool="POOL",
                output_spec=output_spec,
                input_spec=input_spec,
                resources_spec=resources_spec,
                inference_spec=inference_spec,
                image_build_spec=image_build_spec,
                function_name="predict",
                job_name="JOB",
                replicas=2,
                async_=False,
            )

        mock_execute.assert_called_once_with(
            X=input_df,
            input_stage_location=None,
            model_name=sql_identifier.SqlIdentifier("MODEL"),
            version_name=sql_identifier.SqlIdentifier("v1", case_sensitive=True),
            compute_pool_name=sql_identifier.SqlIdentifier("POOL"),
            input_spec=input_spec,
            output_spec=output_spec,
            resources_spec=resources_spec,
            inference_spec=inference_spec,
            image_build_spec=image_build_spec,
            function_name="predict",
            job_name="JOB",
            replicas=2,
            async_=False,
            statement_params=mock.ANY,
        )
        self.assertEqual(result, mock_job)

    def test_run_batch_minimal(self) -> None:
        input_df = mock.MagicMock(spec=dataframe.DataFrame)

        output_spec = batch_inference_job_specs.OutputSpec(stage_location="@output_stage/")
        mock_job = mock.MagicMock(spec=job.MLJob)

        with (
            mock.patch.object(
                self.m_mv,
                "_get_function_info",
                return_value={
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                },
            ),
            mock.patch.object(
                self.m_mv._service_ops, "execute_inference_job_service", return_value=mock_job
            ) as mock_execute,
        ):
            self.m_mv.run_batch(input_df, compute_pool="POOL", output_spec=output_spec)

        kwargs = mock_execute.call_args.kwargs
        self.assertIs(kwargs["X"], input_df)
        self.assertIsNone(kwargs["input_stage_location"])
        self.assertIs(kwargs["output_spec"], output_spec)
        self.assertTrue(kwargs["async_"])
        self.assertIsNone(kwargs["input_spec"])
        self.assertIsNone(kwargs["resources_spec"])
        self.assertIsNone(kwargs["inference_spec"])
        self.assertIsNone(kwargs["image_build_spec"])
        self.assertIsNone(kwargs["job_name"])
        self.assertIsNone(kwargs["replicas"])
        self.assertEqual(kwargs["function_name"], "predict")

    def test_run_batch_input_stage_location(self) -> None:
        output_spec = batch_inference_job_specs.OutputSpec(stage_location="@output_stage/")
        mock_job = mock.MagicMock(spec=job.MLJob)

        with (
            mock.patch.object(
                self.m_mv,
                "_get_function_info",
                return_value={
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                },
            ),
            mock.patch.object(
                self.m_mv._service_ops, "execute_inference_job_service", return_value=mock_job
            ) as mock_execute,
        ):
            self.m_mv.run_batch(
                input_stage_location="@MY_DB.PUBLIC.MY_STAGE/input/", compute_pool="POOL", output_spec=output_spec
            )

        kwargs = mock_execute.call_args.kwargs
        self.assertIsNone(kwargs["X"])
        self.assertEqual(kwargs["input_stage_location"], "@MY_DB.PUBLIC.MY_STAGE/input/")

    def test_run_batch_requires_exactly_one_input_source(self) -> None:
        output_spec = batch_inference_job_specs.OutputSpec(stage_location="@output_stage/")
        input_df = mock.MagicMock(spec=dataframe.DataFrame)
        with self.assertRaisesRegex(ValueError, "Exactly one of X or input_stage_location"):
            self.m_mv.run_batch(compute_pool="POOL", output_spec=output_spec)
        with self.assertRaisesRegex(ValueError, "Exactly one of X or input_stage_location"):
            self.m_mv.run_batch(
                input_df, input_stage_location="@stage/in/", compute_pool="POOL", output_spec=output_spec
            )

    def _partitioned_function_info(
        self, *, function_type: str = "TABLE_FUNCTION", is_partitioned: bool = True
    ) -> dict[str, Any]:
        return {
            "target_method": "predict",
            "target_method_function_type": function_type,
            "signature": _DUMMY_SIG["predict"],
            "is_partitioned": is_partitioned,
        }

    def test_run_batch_rejects_partition_column_for_huggingface_pipeline(self) -> None:
        output_spec = batch_inference_job_specs.OutputSpec(stage_location="@output_stage/")
        input_spec = batch_inference_job_specs.InputSpec(partition_column="REGION")

        with mock.patch.object(
            self.m_mv,
            "_get_model_spec",
            return_value=_legacy_model_spec(model_type=huggingface.TransformersPipelineHandler.HANDLER_TYPE),
        ):
            with self.assertRaisesRegex(ValueError, "not supported for HuggingFace pipeline models"):
                self.m_mv.run_batch(
                    mock.MagicMock(spec=dataframe.DataFrame),
                    compute_pool="POOL",
                    output_spec=output_spec,
                    input_spec=input_spec,
                )

    def test_run_batch_rejects_partition_column_for_function_type(self) -> None:
        output_spec = batch_inference_job_specs.OutputSpec(stage_location="@output_stage/")
        input_spec = batch_inference_job_specs.InputSpec(partition_column="REGION")

        with (
            mock.patch.object(self.m_mv, "_get_model_spec", return_value=_legacy_model_spec(model_type="custom")),
            mock.patch.object(
                self.m_mv,
                "_get_function_info",
                return_value=self._partitioned_function_info(function_type="FUNCTION", is_partitioned=False),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "not supported for FUNCTION type methods"):
                self.m_mv.run_batch(
                    mock.MagicMock(spec=dataframe.DataFrame),
                    compute_pool="POOL",
                    output_spec=output_spec,
                    input_spec=input_spec,
                )

    def test_run_batch_rejects_partition_column_colliding_with_model_output(self) -> None:
        output_spec = batch_inference_job_specs.OutputSpec(stage_location="@output_stage/")
        # _DUMMY_SIG["predict"] has a single output named "output".
        input_spec = batch_inference_job_specs.InputSpec(partition_column="output")

        with (
            mock.patch.object(self.m_mv, "_get_model_spec", return_value=_legacy_model_spec(model_type="custom")),
            mock.patch.object(self.m_mv, "_get_function_info", return_value=self._partitioned_function_info()),
        ):
            with self.assertRaisesRegex(ValueError, r"Partitioned model output includes the partition column\(s\)"):
                self.m_mv.run_batch(
                    mock.MagicMock(spec=dataframe.DataFrame),
                    compute_pool="POOL",
                    output_spec=output_spec,
                    input_spec=input_spec,
                )

    def test_is_peft_adapter_version(self) -> None:
        mv = self._make_mv("MODEL", "v1")
        with mock.patch.object(
            mv, "_get_model_spec", return_value=_legacy_model_spec(model_type="peft_adapter"), autospec=True
        ):
            self.assertTrue(mv._is_peft_adapter_version())
        with mock.patch.object(
            mv, "_get_model_spec", return_value=_legacy_model_spec(model_type="huggingface_pipeline"), autospec=True
        ):
            self.assertFalse(mv._is_peft_adapter_version())
        with mock.patch.object(mv, "_get_model_spec", return_value=_legacy_model_spec(), autospec=True):
            self.assertFalse(mv._is_peft_adapter_version())
        with mock.patch.object(
            mv,
            "_get_model_spec",
            side_effect=ValueError("Unable to get the version of the metadata file."),
            autospec=True,
        ):
            with self.assertRaisesRegex(ValueError, "Unable to get the version of the metadata file."):
                mv._is_peft_adapter_version()

    @_enable_lora_adapters
    def test_adapter_create_service_forwards_one_item_list(self) -> None:
        adapter = self._adapter_mv()
        pin = self._base_mv()
        with (
            mock.patch.object(
                adapter, "_get_model_spec", return_value=_legacy_model_spec(model_type="peft_adapter"), autospec=True
            ),
            mock.patch.object(adapter, "lineage", return_value=[pin], autospec=True),
            mock.patch.object(pin, "create_service", autospec=True) as mock_pin_create,
        ):
            adapter.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
            )
        _, kwargs = mock_pin_create.call_args
        self.assertEqual(kwargs["adapters"], [adapter])
        self.assertEqual(kwargs["service_name"], "SERVICE")
        self.assertEqual(kwargs["service_compute_pool"], "SERVICE_COMPUTE_POOL")

    @_enable_lora_adapters
    def test_create_service_list_adapters_omits_alias(self) -> None:
        adapter_mv = self._adapter_mv()
        other_mv = self._make_mv("SQL_GEN", "V2")
        mock_progress_status = create_mock_progress_status()
        with (
            mock.patch.object(
                self.m_mv,
                "_get_model_spec",
                return_value=_legacy_model_spec(model_type="huggingface_pipeline"),
                autospec=True,
            ),
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True, autospec=True),
        ):
            mock_event_handler_cls.return_value.status.return_value.__enter__.return_value = mock_progress_status
            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                adapters=[adapter_mv, other_mv],
            )
        _, kwargs = mock_create_service.call_args
        expected = [
            model_deployment_spec_schema.AdapterSpec(
                name=adapter_mv.fully_qualified_model_name,
                version=adapter_mv.version_name,
            ),
            model_deployment_spec_schema.AdapterSpec(
                name=other_mv.fully_qualified_model_name,
                version=other_mv.version_name,
            ),
        ]
        self.assertEqual(kwargs["adapters"], expected)
        for spec in kwargs["adapters"]:
            self.assertIsNone(spec.alias)

    @_enable_lora_adapters
    def test_adapter_alias_charset_accepted(self) -> None:
        adapter_mv = self._adapter_mv()
        fqn_alias = self._default_adapter_alias(adapter_mv)
        mock_progress_status = create_mock_progress_status()
        with (
            mock.patch.object(
                self.m_mv,
                "_get_model_spec",
                return_value=_legacy_model_spec(model_type="huggingface_pipeline"),
                autospec=True,
            ),
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True, autospec=True),
        ):
            mock_event_handler_cls.return_value.status.return_value.__enter__.return_value = mock_progress_status
            for alias in ("support", "a/b", "db.schema.model", fqn_alias, "support-tone", "__snowflake_base__"):
                with self.subTest(alias=alias):
                    mock_create_service.reset_mock()
                    self.m_mv.create_service(
                        service_name="SERVICE",
                        service_compute_pool="SERVICE_COMPUTE_POOL",
                        adapters={alias: adapter_mv},
                    )
                    _, kwargs = mock_create_service.call_args
                    self.assertEqual(kwargs["adapters"][0].alias, alias)

    @_enable_lora_adapters
    def test_adapter_alias_equal_to_parent_model_name_accepted(self) -> None:
        other_mv = self._adapter_mv()
        mock_progress_status = create_mock_progress_status()
        with (
            mock.patch.object(
                self.m_mv,
                "_get_model_spec",
                return_value=_legacy_model_spec(model_type="huggingface_pipeline"),
                autospec=True,
            ),
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True, autospec=True),
        ):
            mock_event_handler_cls.return_value.status.return_value.__enter__.return_value = mock_progress_status
            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                adapters={self.m_mv._model_name.resolved(): other_mv},
            )
        _, kwargs = mock_create_service.call_args
        self.assertEqual(
            kwargs["adapters"],
            [
                model_deployment_spec_schema.AdapterSpec(
                    name=other_mv.fully_qualified_model_name,
                    version=other_mv.version_name,
                    alias="MODEL",
                )
            ],
        )

    @_enable_lora_adapters
    def test_two_aliases_same_model_version_accepted(self) -> None:
        adapter_mv = self._adapter_mv()
        mock_progress_status = create_mock_progress_status()
        with (
            mock.patch.object(
                self.m_mv,
                "_get_model_spec",
                return_value=_legacy_model_spec(model_type="huggingface_pipeline"),
                autospec=True,
            ),
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True, autospec=True),
        ):
            mock_event_handler_cls.return_value.status.return_value.__enter__.return_value = mock_progress_status
            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                adapters={"support": adapter_mv, "sql_gen": adapter_mv},
            )
        _, kwargs = mock_create_service.call_args
        expected = model_deployment_spec_schema.AdapterSpec(
            name=adapter_mv.fully_qualified_model_name,
            version=adapter_mv.version_name,
        )
        self.assertEqual(len(kwargs["adapters"]), 2)
        self.assertEqual(kwargs["adapters"][0].alias, "support")
        self.assertEqual(kwargs["adapters"][1].alias, "sql_gen")
        self.assertEqual(kwargs["adapters"][0].name, expected.name)
        self.assertEqual(kwargs["adapters"][1].name, expected.name)
        self.assertEqual(kwargs["adapters"][0].version, expected.version)
        self.assertEqual(kwargs["adapters"][1].version, expected.version)

    def test_flag_off_refuses_nonempty_adapters(self) -> None:
        with mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service:
            with self.assertRaisesRegex(ValueError, r"ENABLE_LORA_ADAPTERS"):
                self.m_mv.create_service(
                    service_name="SERVICE",
                    service_compute_pool="POOL",
                    adapters={"support": self._adapter_mv()},
                )
            mock_create_service.assert_not_called()

    def test_flag_off_omit_and_empty_adapters_unchanged(self) -> None:
        mock_progress_status = create_mock_progress_status()
        with (
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True, autospec=True),
        ):
            mock_event_handler_cls.return_value.status.return_value.__enter__.return_value = mock_progress_status
            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
            )
            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                adapters={},
            )
            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                adapters=[],
            )
        self.assertEqual(mock_create_service.call_count, 3)
        for call in mock_create_service.call_args_list:
            self.assertIsNone(call.kwargs["adapters"])

    def test_flag_off_refuses_adapter_create_service(self) -> None:
        adapter = self._adapter_mv()
        pin = self._base_mv()
        with (
            mock.patch.object(
                adapter, "_get_model_spec", return_value=_legacy_model_spec(model_type="peft_adapter"), autospec=True
            ),
            mock.patch.object(adapter, "lineage", return_value=[pin], autospec=True) as mock_lineage,
            mock.patch.object(pin, "create_service", autospec=True) as mock_pin_create,
            mock.patch.object(adapter._service_ops, "create_service") as mock_create_service,
        ):
            with self.assertRaisesRegex(ValueError, r"ENABLE_LORA_ADAPTERS"):
                adapter.create_service(
                    service_name="SERVICE",
                    service_compute_pool="POOL",
                )
            mock_create_service.assert_not_called()
            mock_pin_create.assert_not_called()
            mock_lineage.assert_not_called()

    def test_flag_off_refuses_adapter_run_batch(self) -> None:
        adapter = self._adapter_mv()
        pin = self._base_mv()
        with (
            mock.patch.object(
                adapter, "_get_model_spec", return_value=_legacy_model_spec(model_type="peft_adapter"), autospec=True
            ),
            mock.patch.object(adapter, "lineage", return_value=[pin], autospec=True) as mock_lineage,
            mock.patch.object(pin, "run_batch", autospec=True) as mock_pin_run,
            mock.patch.object(adapter._service_ops, "execute_inference_job_service") as mock_execute,
        ):
            with self.assertRaisesRegex(ValueError, r"ENABLE_LORA_ADAPTERS"):
                adapter.run_batch(
                    mock.MagicMock(spec=dataframe.DataFrame),
                    compute_pool="POOL",
                    output_spec=batch_inference_job_specs.OutputSpec(stage_location="@output_stage"),
                )
            mock_execute.assert_not_called()
            mock_pin_run.assert_not_called()
            mock_lineage.assert_not_called()

    @_enable_lora_adapters
    def test_adapter_forward_alias_may_equal_base_parent_name(self) -> None:
        adapter = self._make_mv("MODEL", "ADAPTER")
        pin = self._make_mv("MODEL", "BASE")
        with (
            mock.patch.object(
                adapter, "_get_model_spec", return_value=_legacy_model_spec(model_type="peft_adapter"), autospec=True
            ),
            mock.patch.object(adapter, "lineage", return_value=[pin], autospec=True),
            mock.patch.object(pin, "create_service", autospec=True) as mock_pin_create,
        ):
            adapter.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
            )
        _, kwargs = mock_pin_create.call_args
        self.assertEqual(kwargs["adapters"], [adapter])

    @_enable_lora_adapters
    def test_adapter_create_service_rejects_extra_adapters(self) -> None:
        adapter = self._adapter_mv()
        pin = self._base_mv()
        extra = self._make_mv("OTHER", "V1")
        with (
            mock.patch.object(
                adapter, "_get_model_spec", return_value=_legacy_model_spec(model_type="peft_adapter"), autospec=True
            ),
            mock.patch.object(adapter, "lineage", return_value=[pin], autospec=True) as mock_lineage,
            mock.patch.object(pin, "create_service", autospec=True) as mock_pin_create,
        ):
            with self.assertRaisesRegex(ValueError, r"does not accept the adapters argument"):
                adapter.create_service(
                    service_name="SERVICE",
                    service_compute_pool="POOL",
                    adapters={"other": extra},
                )
        mock_pin_create.assert_not_called()
        mock_lineage.assert_not_called()

    @_enable_lora_adapters
    def test_create_service_serializes_adapters_to_ops(self) -> None:
        adapter_mv = self._adapter_mv()
        mock_progress_status = create_mock_progress_status()
        with (
            mock.patch.object(
                self.m_mv,
                "_get_model_spec",
                return_value=_legacy_model_spec(model_type="huggingface_pipeline"),
                autospec=True,
            ),
            mock.patch.object(self.m_mv._service_ops, "create_service") as mock_create_service,
            mock.patch("snowflake.ml.model.event_handler.ModelEventHandler") as mock_event_handler_cls,
            mock.patch.object(self.m_mv, "_can_run_on_gpu", return_value=True, autospec=True),
        ):
            mock_event_handler_cls.return_value.status.return_value.__enter__.return_value = mock_progress_status
            self.m_mv.create_service(
                service_name="SERVICE",
                service_compute_pool="SERVICE_COMPUTE_POOL",
                adapters={"support": adapter_mv},
            )
        _, kwargs = mock_create_service.call_args
        self.assertEqual(
            kwargs["adapters"],
            [
                model_deployment_spec_schema.AdapterSpec(
                    name=adapter_mv.fully_qualified_model_name,
                    version=adapter_mv.version_name,
                    alias="support",
                )
            ],
        )

    @_enable_lora_adapters
    def test_adapter_run_batch_forwards_one_item_list(self) -> None:
        adapter = self._adapter_mv()
        pin = self._base_mv()
        input_df = mock.MagicMock(spec=dataframe.DataFrame)
        output_spec = batch_inference_job_specs.OutputSpec(stage_location="@output_stage")
        with (
            mock.patch.object(
                adapter, "_get_model_spec", return_value=_legacy_model_spec(model_type="peft_adapter"), autospec=True
            ),
            mock.patch.object(adapter, "lineage", return_value=[pin], autospec=True),
            mock.patch.object(pin, "run_batch", autospec=True) as mock_pin_run,
        ):
            adapter.run_batch(input_df, compute_pool="POOL", output_spec=output_spec)
        args, kwargs = mock_pin_run.call_args
        self.assertEqual(kwargs["inference_spec"].adapters, [adapter])
        self.assertIsNone(kwargs["input_spec"])
        self.assertIs(args[0], input_df)
        self.assertEqual(kwargs["compute_pool"], "POOL")
        self.assertIs(kwargs["output_spec"], output_spec)

    @_enable_lora_adapters
    def test_adapter_run_batch_forwards_input_spec_unchanged(self) -> None:
        adapter = self._adapter_mv()
        pin = self._base_mv()
        alias = self._default_adapter_alias(adapter)
        params = {"model": alias, "temperature": 0.2}
        input_spec = batch_inference_job_specs.InputSpec(params=params)
        with (
            mock.patch.object(
                adapter, "_get_model_spec", return_value=_legacy_model_spec(model_type="peft_adapter"), autospec=True
            ),
            mock.patch.object(adapter, "lineage", return_value=[pin], autospec=True),
            mock.patch.object(pin, "run_batch", autospec=True) as mock_pin_run,
        ):
            adapter.run_batch(
                mock.MagicMock(spec=dataframe.DataFrame),
                compute_pool="POOL",
                output_spec=batch_inference_job_specs.OutputSpec(stage_location="@output_stage"),
                input_spec=input_spec,
            )
        _, kwargs = mock_pin_run.call_args
        self.assertIs(kwargs["input_spec"], input_spec)
        self.assertEqual(kwargs["input_spec"].params, {"model": alias, "temperature": 0.2})
        self.assertEqual(params, {"model": alias, "temperature": 0.2})

    @_enable_lora_adapters
    def test_adapter_run_batch_rejects_extra_adapters(self) -> None:
        adapter = self._adapter_mv()
        pin = self._base_mv()
        extra = self._make_mv("OTHER", "V1")
        with (
            mock.patch.object(
                adapter, "_get_model_spec", return_value=_legacy_model_spec(model_type="peft_adapter"), autospec=True
            ),
            mock.patch.object(adapter, "lineage", return_value=[pin], autospec=True) as mock_lineage,
            mock.patch.object(pin, "run_batch", autospec=True) as mock_pin_run,
        ):
            with self.assertRaisesRegex(ValueError, r"does not accept adapters on the inference spec"):
                adapter.run_batch(
                    mock.MagicMock(spec=dataframe.DataFrame),
                    compute_pool="POOL",
                    output_spec=batch_inference_job_specs.OutputSpec(stage_location="@output_stage"),
                    inference_spec=batch_inference_job_specs.InferenceSpec(adapters={"other": extra}),
                )
        mock_pin_run.assert_not_called()
        mock_lineage.assert_not_called()

    @_enable_lora_adapters
    def test_run_batch_serializes_adapters_to_ops(self) -> None:
        adapter_mv = self._adapter_mv()
        input_df = mock.MagicMock(spec=dataframe.DataFrame)
        output_spec = batch_inference_job_specs.OutputSpec(stage_location="@output_stage")
        mock_job = mock.MagicMock(spec=job.MLJob)
        with (
            mock.patch.object(
                self.m_mv,
                "_get_model_spec",
                return_value=_legacy_model_spec(model_type="huggingface_pipeline"),
                autospec=True,
            ),
            mock.patch.object(
                self.m_mv,
                "_get_function_info",
                return_value={
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                },
            ),
            mock.patch.object(
                self.m_mv._service_ops, "execute_inference_job_service", return_value=mock_job
            ) as mock_execute,
        ):
            self.m_mv.run_batch(
                input_df,
                compute_pool="POOL",
                output_spec=output_spec,
                inference_spec=batch_inference_job_specs.InferenceSpec(adapters={"support": adapter_mv}),
            )
        _, kwargs = mock_execute.call_args
        self.assertEqual(
            kwargs["inference_spec"].adapters,
            [
                batch_inference_job_specs.AdapterSpec(
                    name=adapter_mv.fully_qualified_model_name,
                    version=adapter_mv.version_name,
                    alias="support",
                )
            ],
        )

    @_enable_lora_adapters
    def test_run_batch_list_adapters_omits_alias(self) -> None:
        adapter_mv = self._adapter_mv()
        other_mv = self._make_mv("SQL_GEN", "V2")
        input_df = mock.MagicMock(spec=dataframe.DataFrame)
        output_spec = batch_inference_job_specs.OutputSpec(stage_location="@output_stage")
        mock_job = mock.MagicMock(spec=job.MLJob)
        with (
            mock.patch.object(
                self.m_mv,
                "_get_model_spec",
                return_value=_legacy_model_spec(model_type="huggingface_pipeline"),
                autospec=True,
            ),
            mock.patch.object(
                self.m_mv,
                "_get_function_info",
                return_value={
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                },
            ),
            mock.patch.object(
                self.m_mv._service_ops, "execute_inference_job_service", return_value=mock_job
            ) as mock_execute,
        ):
            self.m_mv.run_batch(
                input_df,
                compute_pool="POOL",
                output_spec=output_spec,
                inference_spec=batch_inference_job_specs.InferenceSpec(adapters=[adapter_mv, other_mv]),
            )
        _, kwargs = mock_execute.call_args
        expected = [
            batch_inference_job_specs.AdapterSpec(
                name=adapter_mv.fully_qualified_model_name,
                version=adapter_mv.version_name,
            ),
            batch_inference_job_specs.AdapterSpec(
                name=other_mv.fully_qualified_model_name,
                version=other_mv.version_name,
            ),
        ]
        self.assertEqual(kwargs["inference_spec"].adapters, expected)
        for spec in kwargs["inference_spec"].adapters:
            self.assertIsNone(spec.alias)

    @_enable_lora_adapters
    def test_run_batch_adapter_alias_charset(self) -> None:
        adapter_mv = self._adapter_mv()
        fqn_alias = self._default_adapter_alias(adapter_mv)
        input_df = mock.MagicMock(spec=dataframe.DataFrame)
        output_spec = batch_inference_job_specs.OutputSpec(stage_location="@output_stage")
        mock_job = mock.MagicMock(spec=job.MLJob)
        with (
            mock.patch.object(
                self.m_mv,
                "_get_model_spec",
                return_value=_legacy_model_spec(model_type="huggingface_pipeline"),
                autospec=True,
            ),
            mock.patch.object(
                self.m_mv,
                "_get_function_info",
                return_value={
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                },
            ),
            mock.patch.object(
                self.m_mv._service_ops, "execute_inference_job_service", return_value=mock_job
            ) as mock_execute,
        ):
            for alias in ("support", "a/b", "db.schema.model", fqn_alias, "support-tone", "__snowflake_base__"):
                with self.subTest(alias=alias):
                    mock_execute.reset_mock()
                    self.m_mv.run_batch(
                        input_df,
                        compute_pool="POOL",
                        output_spec=output_spec,
                        inference_spec=batch_inference_job_specs.InferenceSpec(adapters={alias: adapter_mv}),
                    )
                    self.assertEqual(mock_execute.call_args.kwargs["inference_spec"].adapters[0].alias, alias)

    def test_flag_off_refuses_nonempty_run_batch_adapters(self) -> None:
        with mock.patch.object(self.m_mv._service_ops, "execute_inference_job_service") as mock_execute:
            with self.assertRaisesRegex(ValueError, r"ENABLE_LORA_ADAPTERS"):
                self.m_mv.run_batch(
                    mock.MagicMock(spec=dataframe.DataFrame),
                    compute_pool="POOL",
                    output_spec=batch_inference_job_specs.OutputSpec(stage_location="@output_stage"),
                    inference_spec=batch_inference_job_specs.InferenceSpec(adapters={"support": self._adapter_mv()}),
                )
            mock_execute.assert_not_called()

    def test_flag_off_omit_and_empty_run_batch_unchanged(self) -> None:
        input_df = mock.MagicMock(spec=dataframe.DataFrame)
        output_spec = batch_inference_job_specs.OutputSpec(stage_location="@output_stage/")
        mock_job = mock.MagicMock(spec=job.MLJob)
        with (
            mock.patch.object(
                self.m_mv,
                "_get_function_info",
                return_value={
                    "target_method": "predict",
                    "target_method_function_type": "FUNCTION",
                    "signature": _DUMMY_SIG["predict"],
                    "is_partitioned": False,
                },
            ),
            mock.patch.object(
                self.m_mv._service_ops, "execute_inference_job_service", return_value=mock_job
            ) as mock_execute,
        ):
            self.m_mv.run_batch(input_df, compute_pool="POOL", output_spec=output_spec)
            self.m_mv.run_batch(
                input_df,
                compute_pool="POOL",
                output_spec=output_spec,
                inference_spec=batch_inference_job_specs.InferenceSpec(adapters={}),
            )
            self.m_mv.run_batch(
                input_df,
                compute_pool="POOL",
                output_spec=output_spec,
                inference_spec=batch_inference_job_specs.InferenceSpec(adapters=[]),
            )
        self.assertEqual(mock_execute.call_count, 3)
        for call in mock_execute.call_args_list:
            spec = call.kwargs["inference_spec"]
            self.assertTrue(spec is None or spec.adapters is None)

    def test_adapter_warehouse_run_delegates_to_server(self) -> None:
        adapter = self._adapter_mv()
        adapter._functions = self._predict_functions()
        m_df = mock_data_frame.MockDataFrame()
        with (
            mock.patch.object(
                adapter._model_ops,
                "_fetch_model_spec_and_target_platforms",
                return_value=(_legacy_model_spec(model_type="peft_adapter"), ["WAREHOUSE"]),
                autospec=True,
            ),
            mock.patch.object(adapter._model_ops, "invoke_method", return_value=m_df, autospec=True) as mock_invoke,
        ):
            result = adapter.run(m_df, function_name='"predict"')
        self.assertIs(result, m_df)
        mock_invoke.assert_called_once()

    def test_adapter_load_rejected_before_download(self) -> None:
        adapter = self._adapter_mv()
        with (
            mock.patch.object(
                adapter,
                "_get_model_spec",
                return_value=_legacy_model_spec(model_type="peft_adapter"),
                autospec=True,
            ),
            mock.patch.object(adapter._model_ops, "download_files", autospec=True) as mock_download,
            mock.patch.object(adapter, "_enforce_owner_only", autospec=True) as mock_owner,
        ):
            with self.assertRaisesRegex(AttributeError, r"cannot be loaded"):
                adapter.load()
            with self.assertRaisesRegex(AttributeError, r"cannot be loaded"):
                adapter.load(force=True)
            mock_download.assert_not_called()
            mock_owner.assert_not_called()

    def test_adapter_run_service_preserves_explicit_model_param(self) -> None:
        adapter = self._adapter_mv()
        adapter._functions = self._predict_functions()
        m_df = mock_data_frame.MockDataFrame()
        params = {"model": "support", "temperature": 0.7}
        with (
            mock.patch.object(adapter._model_ops, "invoke_method", return_value=m_df, autospec=True) as mock_invoke,
            mock.patch.object(adapter, "_get_model_spec", autospec=True) as mock_get_model_spec,
        ):
            result = adapter.run(m_df, service_name="SERVICE", function_name='"predict"', params=params)
        self.assertIs(result, m_df)
        _, kwargs = mock_invoke.call_args
        self.assertIs(kwargs["params"], params)
        mock_get_model_spec.assert_not_called()

    def test_get_adapters_returns_visible_model_versions(self) -> None:
        base = self._base_mv()
        adapter_a = self._make_mv("ADAPTER_A", "V1")
        adapter_b = self._make_mv("ADAPTER_B", "V1")
        adapter_c = self._make_mv("ADAPTER_C", "V1")
        full_weight = self._make_mv("FULL_WEIGHT", "V1")
        masked_node = lineage_node.LineageNode(
            session=self.c_session,
            name="TEMP.TEST.HIDDEN",
            domain="model",
            version="V1",
            status="MASKED",
        )
        deleted_node = lineage_node.LineageNode(
            session=self.c_session,
            name="TEMP.TEST.GONE",
            domain="model",
            version="V1",
            status="DELETED",
        )
        peft_spec = _legacy_model_spec(model_type="peft_adapter")
        full_weight_spec = _legacy_model_spec(model_type="huggingface_pipeline")
        with (
            mock.patch.object(adapter_a, "_get_model_spec", return_value=peft_spec, autospec=True),
            mock.patch.object(adapter_b, "_get_model_spec", return_value=peft_spec, autospec=True),
            mock.patch.object(adapter_c, "_get_model_spec", return_value=peft_spec, autospec=True),
            mock.patch.object(full_weight, "_get_model_spec", return_value=full_weight_spec, autospec=True),
            mock.patch.object(
                base,
                "lineage",
                return_value=[adapter_a, masked_node, adapter_b, deleted_node, full_weight, adapter_c],
                autospec=True,
            ) as mock_lineage,
        ):
            result = base.get_adapters()
        self.assertEqual(result, [adapter_a, adapter_b, adapter_c])
        mock_lineage.assert_called_once_with(direction="downstream", domain_filter={"model"})

    def test_get_adapters_on_adapter_uses_same_lineage_wrapper(self) -> None:
        adapter = self._adapter_mv()
        with mock.patch.object(adapter, "lineage", return_value=[], autospec=True) as mock_lineage:
            self.assertEqual(adapter.get_adapters(), [])
        mock_lineage.assert_called_once_with(direction="downstream", domain_filter={"model"})

    def test_adapter_list_services_uses_generic_path(self) -> None:
        adapter = self._adapter_mv()
        services = [
            {
                "name": "TEMP.test.SVC",
                "status": "RUNNING",
                "inference_endpoint": None,
                "internal_endpoint": None,
            }
        ]
        with (
            mock.patch.object(adapter._model_ops, "show_services", return_value=services, autospec=True) as mock_show,
            mock.patch.object(adapter, "_get_model_spec", autospec=True) as mock_get_model_spec,
        ):
            result = adapter.list_services()
        pd.testing.assert_frame_equal(result, pd.DataFrame(services))
        mock_show.assert_called_once_with(
            database_name=None,
            schema_name=None,
            model_name=adapter._model_name,
            version_name=adapter._version_name,
            statement_params=mock.ANY,
        )
        mock_get_model_spec.assert_not_called()

    def test_adapter_delete_service_uses_generic_path(self) -> None:
        adapter = self._adapter_mv()
        with (
            mock.patch.object(adapter._model_ops, "delete_service", autospec=True) as mock_delete,
            mock.patch.object(adapter, "_get_model_spec", autospec=True) as mock_get_model_spec,
        ):
            adapter.delete_service("SVC")
        mock_delete.assert_called_once_with(
            database_name=None,
            schema_name=None,
            model_name=adapter._model_name,
            version_name=adapter._version_name,
            service_database_name=None,
            service_schema_name=None,
            service_name=sql_identifier.SqlIdentifier("SVC"),
            statement_params=mock.ANY,
        )
        mock_get_model_spec.assert_not_called()


if __name__ == "__main__":
    absltest.main()
