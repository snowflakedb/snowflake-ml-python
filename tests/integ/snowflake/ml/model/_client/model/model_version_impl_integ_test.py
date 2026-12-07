import glob
import os
import tempfile
import uuid

import numpy as np
from absl.testing import absltest, parameterized
from sklearn import svm

from snowflake.ml._internal import platform_capabilities
from snowflake.ml._internal.utils import connection_params
from snowflake.ml.model import ExportMode
from snowflake.ml.model.type_hints import Task
from snowflake.ml.registry import registry
from snowflake.snowpark import Session
from tests.integ.snowflake.ml.test_utils import db_manager, model_factory

MODEL_NAME = "TEST_MODEL"
VERSION_NAME = "V1"

_MODEL_EXPORT_FILES = [
    "model",
    "model/model.yaml",
    "model/runtimes",
    "model/models",
    "model/env",
    "model/runtimes/cpu",
    "model/runtimes/cpu/env",
    "model/runtimes/cpu/env/requirements.txt",
    "model/models/explain_artifacts",
    "model/models/TEST_MODEL",
    "model/models/explain_artifacts/TEST_MODEL_background_data.pqt",
    "model/models/TEST_MODEL/model.pkl",
    "model/env/requirements.txt",
    "model/sample_input_data.json",
]

_FULL_EXPORT_FILES = [
    "runtimes",
    "model",
    "MANIFEST.yml",
    "functions",
    "runtimes/python_runtime",
    "runtimes/python_runtime/env",
    "runtimes/python_runtime/env/requirements.txt",
    "model/model.yaml",
    "model/runtimes",
    "model/models",
    "model/env",
    "model/runtimes/cpu",
    "model/runtimes/cpu/env",
    "model/runtimes/cpu/env/requirements.txt",
    "model/models/explain_artifacts",
    "model/models/TEST_MODEL",
    "model/models/explain_artifacts/TEST_MODEL_background_data.pqt",
    "model/models/TEST_MODEL/model.pkl",
    "model/env/requirements.txt",
    "functions/decision_function.py",
    "functions/predict_log_proba.py",
    "functions/predict_proba.py",
    "functions/predict.py",
    "functions/explain.py",
    "model/sample_input_data.json",
]

# The version 2.0 specification keeps every runtime beside the model, so the workspace-level runtime directory of the
# version 1.0 layout is absent and the warehouse runtime is exported with the model.
_V2_WAREHOUSE_RUNTIME_FILES = [
    "model/runtimes/warehouse_runtime",
    "model/runtimes/warehouse_runtime/env",
    "model/runtimes/warehouse_runtime/env/requirements.txt",
]

_V1_ONLY_FULL_EXPORT_FILES = {
    "runtimes",
    "runtimes/python_runtime",
    "runtimes/python_runtime/env",
    "runtimes/python_runtime/env/requirements.txt",
}

_MODEL_EXPORT_FILES_V2 = _MODEL_EXPORT_FILES + _V2_WAREHOUSE_RUNTIME_FILES

_FULL_EXPORT_FILES_V2 = [
    path for path in _FULL_EXPORT_FILES if path not in _V1_ONLY_FULL_EXPORT_FILES
] + _V2_WAREHOUSE_RUNTIME_FILES


class TestModelVersionImplInteg(parameterized.TestCase):
    @classmethod
    def setUpClass(self) -> None:
        """Creates Snowpark and Snowflake environments for testing."""
        login_options = connection_params.SnowflakeLoginOptions()

        self._run_id = uuid.uuid4().hex
        self._test_db = db_manager.TestObjectNameGenerator.get_snowml_test_object_name(self._run_id, "db").upper()
        self._test_schema = db_manager.TestObjectNameGenerator.get_snowml_test_object_name(
            self._run_id, "schema"
        ).upper()

        self._session = Session.builder.configs(
            {
                **login_options,
                **{"database": self._test_db, "schema": self._test_schema},
            }
        ).create()

        self._db_manager = db_manager.DBManager(self._session)
        self._db_manager.create_database(self._test_db)
        self._db_manager.create_schema(self._test_schema)
        self._db_manager.cleanup_databases(expire_hours=6)
        self.registry = registry.Registry(self._session)

        self.model, self.test_features, _ = model_factory.ModelFactory.prepare_sklearn_model()
        self._mv = self.registry.log_model(
            model=self.model,
            model_name=MODEL_NAME,
            version_name=VERSION_NAME,
            sample_input_data=self.test_features,
            options={"embed_local_ml_library": True, "enable_explainability": True},
        )

    @classmethod
    def tearDownClass(self) -> None:
        self._db_manager.drop_database(self._test_db)
        self._session.close()

    def test_description(self) -> None:
        description = "test description"
        self._mv.description = description
        self.assertEqual(self._mv.description, description)

    def test_metrics(self) -> None:
        self._mv.set_metric("a", 1)
        expected_metrics = {"a": 2, "b": 1.0, "c": True}
        for k, v in expected_metrics.items():
            self._mv.set_metric(k, v)

        self.assertEqual(self._mv.get_metric("a"), expected_metrics["a"])
        self.assertDictEqual(self._mv.show_metrics(), expected_metrics)

        expected_metrics.pop("b")
        self._mv.delete_metric("b")
        self.assertDictEqual(self._mv.show_metrics(), expected_metrics)
        with self.assertRaises(KeyError):
            self._mv.get_metric("b")

    def _assert_export_file_list(
        self,
        tmpdir: str,
        export_mode: ExportMode,
        actual_file_list: list[str],
    ) -> None:
        if platform_capabilities.PlatformCapabilities.get_instance(
            self._session
        ).is_client_model_spec_v2_write_enabled():
            base_files = _FULL_EXPORT_FILES_V2 if export_mode == ExportMode.FULL else _MODEL_EXPORT_FILES_V2
        else:
            base_files = _FULL_EXPORT_FILES if export_mode == ExportMode.FULL else _MODEL_EXPORT_FILES
        expected_file_list = [os.path.join(tmpdir, rel_path) for rel_path in base_files]
        expected_file_list.extend(path for path in actual_file_list if path.endswith("conda.yml"))
        self.assertSameElements(expected_file_list, actual_file_list)

    def test_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            self._mv.export(tmpdir)
            actual_file_list = list(glob.iglob(os.path.join(tmpdir, "**", "*"), recursive=True))
            actual_file_list = [file for file in actual_file_list if not file.endswith("snowflake-ml-python.zip")]
            self._assert_export_file_list(tmpdir, ExportMode.MODEL, actual_file_list)

        with tempfile.TemporaryDirectory() as tmpdir:
            self._mv.export(tmpdir, export_mode=ExportMode.FULL)
            actual_file_list = list(glob.iglob(os.path.join(tmpdir, "**", "*"), recursive=True))
            actual_file_list = [file for file in actual_file_list if not file.endswith("snowflake-ml-python.zip")]
            self._assert_export_file_list(tmpdir, ExportMode.FULL, actual_file_list)

    def test_load(self) -> None:
        loaded_model = self._mv.load(force=True)
        assert isinstance(loaded_model, svm.SVC)
        np.testing.assert_allclose(loaded_model.predict(self.test_features), self.model.predict(self.test_features))

    def test_get_model_task(self) -> None:
        self.assertEqual(self._mv.get_model_task(), Task.TABULAR_BINARY_CLASSIFICATION)


if __name__ == "__main__":
    absltest.main()
