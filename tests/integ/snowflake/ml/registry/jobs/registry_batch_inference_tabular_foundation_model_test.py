"""Integ: log tabular foundation models (TabICL, Kumo Tabular) through the generic handler and score
them with SPCS batch inference (``run_batch``) on a GPU compute pool.

An unfitted model is served *unbound* (in-context-learning): only the foundation weights and
constructor params are logged, and the labeled context is supplied at inference time inside the input
relation. ``predict`` is therefore a partitioned ``TABLE_FUNCTION`` -- each partition carries both
context (non-null ``TARGET``) and query (null ``TARGET``) rows -- so it runs via ``run_batch`` (a
partitioned table function has no scalar service endpoint) rather than ``create_service``. The handler
auto-generates the generic, width-agnostic signature (a single ``FEATURES`` OBJECT column plus a scalar
``TARGET``); the test supplies no explicit signature.

A model fit before logging is served *bound*: its training frame is stored as the context and
``predict`` is a scalar function over the named feature columns. Bound serving in a Warehouse is
covered by ``registry_tabular_foundation_model_test``; Kumo Tabular's bound path is also covered here
on a GPU compute pool.
"""

import json
import logging
import os
import tempfile

import numpy as np
import pandas as pd
from absl.testing import absltest
from sklearn import datasets

from snowflake import snowpark
from snowflake.ml.model._client.model import batch_inference_job_specs
from snowflake.ml.model._packager.model_env import model_env
from snowflake.snowpark import types as snowpark_types
from tests.integ.snowflake.ml.registry.jobs import registry_batch_inference_test_base

# tabicl is imported lazily below and loads numba code compiled with @njit(cache=True). numba's default
# on-disk cache sits next to the installed package, which is read-only under the Bazel test sandbox, so
# the import otherwise fails with "no locator available". Point numba at a writable dir.
os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    os.path.join(os.environ.get("TEST_TMPDIR", tempfile.gettempdir()), "numba_cache"),
)

# Logging the model downloads the TabICL foundation checkpoint via hf_hub_download, which stages files
# under $HOME/.cache/huggingface by default -- read-only in the Bazel test sandbox, so makedirs fails
# before the mirror is even contacted. Point the HF cache at a writable dir (the HF endpoint is set
# separately by .bazelrc to the Artifactory mirror).
os.environ.setdefault(
    "HF_HOME",
    os.path.join(os.environ.get("TEST_TMPDIR", tempfile.gettempdir()), "hf_home"),
)

logger = logging.getLogger(__name__)

# The generic, width-agnostic schema shared by every tabular foundation model: one FEATURES OBJECT
# column ({feature_name: value} per row) plus a scalar TARGET. Non-null TARGET = in-context example;
# null TARGET = a row to score. See the handler for the full contract.
_FEATURES_COLUMN = "FEATURES"
_TARGET_COLUMN = "TARGET"
_PARTITION_COLUMN = "PARTITION_KEY"

# Output columns produced by the partitioned predict table function.
_OUTPUT_FEATURES_COLUMN = "OUTPUT_FEATURES"
_PREDICTION_COLUMN = "PREDICTION"
# Output column of the partitioned predict_quantiles table function: one array of values per scored row.
_QUANTILES_COLUMN = "QUANTILES"

_IRIS_CLASS_NAMES = {"setosa", "versicolor", "virginica"}
_NUM_CONTEXT_ROWS = 80
_NUM_QUERY_ROWS = 20
_RANDOM_STATE = 0


def _as_float_list(value: object) -> list[float]:
    """Decode one array cell of a batch output, which may arrive as a list, ndarray, or JSON string."""
    if isinstance(value, str):
        value = json.loads(value)
    return [float(element) for element in np.asarray(value).reshape(-1)]


def _make_tabicl_classifier() -> object:
    """A TabICL classifier (single ``.ckpt`` foundation bundled by the handler at log time)."""
    import tabicl

    return tabicl.TabICLClassifier()


def _make_kumo_classifier() -> object:
    """An unfitted Kumo Tabular classifier; its pretrained weights are bundled by the handler at log time."""
    import sdm

    return sdm.models.KumoTabular(task="classification", size="small", device="cpu")


class TestBatchInferenceTabularFoundationModelInteg(registry_batch_inference_test_base.RegistryBatchInferenceTestBase):
    """Batch-inference integ test exercising tabular foundation model serving on SPCS."""

    def _build_iris_classification_input(self, *, partition_value: str) -> snowpark.DataFrame:
        """Build an OBJECT-packed iris classification relation: labeled context + null-label query rows.

        Args:
            partition_value: The value written into the partition column for every row (one ICL block).

        Returns:
            A Snowpark DataFrame with FEATURES (MapType OBJECT), TARGET (nullable STRING), and the
            partition column. Non-null TARGET marks a context row; null TARGET marks a query row.
        """
        iris = datasets.load_iris(as_frame=True)
        features = iris.data  # 4 numeric feature columns
        labels = np.asarray(iris.target_names)[iris.target]  # string class names

        order = np.random.default_rng(_RANDOM_STATE).permutation(len(features))
        context_indices = order[:_NUM_CONTEXT_ROWS]
        query_indices = order[_NUM_CONTEXT_ROWS : _NUM_CONTEXT_ROWS + _NUM_QUERY_ROWS]

        rows: list[list[object]] = []
        for row_index in context_indices:
            feature_map = {str(key): float(value) for key, value in features.iloc[row_index].items()}
            rows.append([feature_map, str(labels[row_index]), partition_value])  # non-null label => context
        for row_index in query_indices:
            feature_map = {str(key): float(value) for key, value in features.iloc[row_index].items()}
            rows.append([feature_map, None, partition_value])  # null label => query row to score

        schema = snowpark_types.StructType(
            [
                snowpark_types.StructField(
                    _FEATURES_COLUMN,
                    snowpark_types.MapType(snowpark_types.StringType(), snowpark_types.VariantType()),
                ),
                snowpark_types.StructField(_TARGET_COLUMN, snowpark_types.StringType()),
                snowpark_types.StructField(_PARTITION_COLUMN, snowpark_types.StringType()),
            ]
        )
        return self.session.create_dataframe(rows, schema=schema)

    def _run_classifier_batch_inference(self, model_id: str, estimator: object) -> None:
        """Log ``estimator`` through the generic handler and score the iris relation via ``run_batch``.

        Args:
            model_id: Short id used to name the model version (one per foundation model).
            estimator: The tabular foundation classifier to log and serve unbound.
        """
        input_df = self._build_iris_classification_input(partition_value="iris")
        job_name, output_stage_location, _ = self._prepare_job_name_and_stage_for_batch_inference()

        def check_output(actual: pd.DataFrame) -> None:
            self.assertIsInstance(actual, pd.DataFrame)
            columns = {column.upper() for column in actual.columns}
            self.assertIn(_OUTPUT_FEATURES_COLUMN, columns)
            self.assertIn(_PREDICTION_COLUMN, columns)
            self.assertIn(_PARTITION_COLUMN, columns)
            # Only the query rows are scored (M:N partitioned table function).
            self.assertEqual(len(actual), _NUM_QUERY_ROWS)
            prediction_column = next(column for column in actual.columns if column.upper() == _PREDICTION_COLUMN)
            predictions = {str(value) for value in actual[prediction_column]}
            self.assertTrue(
                predictions.issubset(_IRIS_CLASS_NAMES),
                f"predictions {predictions} are not iris class labels {_IRIS_CLASS_NAMES}",
            )

        self._test_registry_batch_inference(
            model=estimator,
            X=input_df,
            input_spec=batch_inference_job_specs.InputSpec(
                partition_column=_PARTITION_COLUMN,
                params={"target_column": _TARGET_COLUMN},  # non-null TARGET = context, null = scored
            ),
            output_spec=batch_inference_job_specs.OutputSpec(stage_location=output_stage_location),
            resources_spec=batch_inference_job_specs.ResourcesSpec(gpu_requests="1"),
            function_name="predict",
            job_name=job_name,
            # No sample_input_data / signatures: the handler auto-generates the generic signature.
            options={"cuda_version": model_env.DEFAULT_CUDA_VERSION},
            prediction_assert_fn=check_output,
            skip_row_count_check=True,  # output is only the scored query rows
            model_name=f"model_tfm_{model_id}",
            version_name=f"ver_{self._run_id}",
        )

    def test_batch_inference_tabicl_classifier(self) -> None:
        self._run_classifier_batch_inference("tabicl", _make_tabicl_classifier())

    def test_batch_inference_kumo_classifier_unbound(self) -> None:
        self._run_classifier_batch_inference("kumo", _make_kumo_classifier())

    def test_batch_inference_kumo_classifier_bound(self) -> None:
        """A Kumo classifier fit before logging serves a scalar predict over the named iris columns."""
        import sdm

        iris = datasets.load_iris(as_frame=True)
        features = iris.data.set_axis(["SEPAL_LENGTH", "SEPAL_WIDTH", "PETAL_LENGTH", "PETAL_WIDTH"], axis=1)
        labels = pd.Series(np.asarray(iris.target_names)[iris.target])
        order = np.random.default_rng(_RANDOM_STATE).permutation(len(features))
        context_indices = order[:_NUM_CONTEXT_ROWS]
        query_indices = order[_NUM_CONTEXT_ROWS : _NUM_CONTEXT_ROWS + _NUM_QUERY_ROWS]
        x_context = features.iloc[context_indices].reset_index(drop=True)
        y_context = labels.iloc[context_indices].reset_index(drop=True)
        x_query = features.iloc[query_indices].reset_index(drop=True)
        expected = x_query.assign(EXPECTED=labels.iloc[query_indices].to_numpy()).drop_duplicates(
            subset=list(features.columns)
        )

        model = sdm.models.KumoTabular(task="classification", size="small", device="cpu")
        model.fit(
            x=sdm.TableTensor.from_pandas(df=x_context, stypes=sdm.infer_stypes(x_context), device="cpu"),
            y=sdm.TableTensor.from_pandas(
                df=y_context.to_frame(_TARGET_COLUMN), stypes={_TARGET_COLUMN: "categorical"}, device="cpu"
            ),
            num_estimators=2,
        )
        training_frame = x_context.copy()
        training_frame[_TARGET_COLUMN] = y_context.to_numpy()

        job_name, output_stage_location, _ = self._prepare_job_name_and_stage_for_batch_inference()

        def check_output(actual: pd.DataFrame) -> None:
            self.assertIsInstance(actual, pd.DataFrame)
            self.assertEqual(len(actual), _NUM_QUERY_ROWS)
            prediction_column = next(column for column in actual.columns if column.upper() == _PREDICTION_COLUMN)
            predictions = {str(value) for value in actual[prediction_column]}
            self.assertTrue(
                predictions.issubset(_IRIS_CLASS_NAMES),
                f"predictions {predictions} are not iris class labels {_IRIS_CLASS_NAMES}",
            )
            # Output rows carry their input feature columns; join on them to recover each row's true label.
            scored = actual.rename(columns=str.upper).merge(expected, on=list(features.columns), how="inner")
            self.assertEqual(len(scored), _NUM_QUERY_ROWS)
            accuracy = float((scored[_PREDICTION_COLUMN].astype(str) == scored["EXPECTED"]).mean())
            self.assertGreaterEqual(accuracy, 0.8)

        self._test_registry_batch_inference(
            model=model,
            X=self.session.create_dataframe(x_query),
            sample_input_data=training_frame,
            output_spec=batch_inference_job_specs.OutputSpec(stage_location=output_stage_location),
            resources_spec=batch_inference_job_specs.ResourcesSpec(gpu_requests="1"),
            function_name="predict",
            job_name=job_name,
            options={"cuda_version": model_env.DEFAULT_CUDA_VERSION, "enable_explainability": False},
            prediction_assert_fn=check_output,
            model_name="model_tfm_kumo_bound",
            version_name=f"ver_{self._run_id}",
        )

    def _build_regression_input(self, *, partition_value: str) -> snowpark.DataFrame:
        """Build an OBJECT-packed regression relation: labeled context + null-label query rows.

        Args:
            partition_value: The value written into the partition column for every row (one ICL block).

        Returns:
            A Snowpark DataFrame with FEATURES (MapType OBJECT), TARGET (nullable DOUBLE), and the
            partition column. Non-null TARGET marks a context row; null TARGET marks a query row.
        """
        feature_values, target_values = datasets.make_regression(
            n_samples=_NUM_CONTEXT_ROWS + _NUM_QUERY_ROWS, n_features=4, noise=0.1, random_state=_RANDOM_STATE
        )
        rows: list[list[object]] = []
        for row_index, (feature_row, target_value) in enumerate(zip(feature_values, target_values)):
            feature_map = {f"FEATURE_{column_index}": float(value) for column_index, value in enumerate(feature_row)}
            is_context_row = row_index < _NUM_CONTEXT_ROWS
            rows.append([feature_map, float(target_value) if is_context_row else None, partition_value])

        schema = snowpark_types.StructType(
            [
                snowpark_types.StructField(
                    _FEATURES_COLUMN,
                    snowpark_types.MapType(snowpark_types.StringType(), snowpark_types.VariantType()),
                ),
                snowpark_types.StructField(_TARGET_COLUMN, snowpark_types.DoubleType()),
                snowpark_types.StructField(_PARTITION_COLUMN, snowpark_types.StringType()),
            ]
        )
        return self.session.create_dataframe(rows, schema=schema)

    def test_batch_inference_tabicl_regressor_predict_quantiles(self) -> None:
        import tabicl

        alphas = [0.1, 0.5, 0.9]
        input_df = self._build_regression_input(partition_value="regression")
        job_name, output_stage_location, _ = self._prepare_job_name_and_stage_for_batch_inference()

        def check_output(actual: pd.DataFrame) -> None:
            self.assertIsInstance(actual, pd.DataFrame)
            columns = {column.upper() for column in actual.columns}
            self.assertIn(_OUTPUT_FEATURES_COLUMN, columns)
            self.assertIn(_QUANTILES_COLUMN, columns)
            # The scalar column belongs to `predict`, not `predict_quantiles`.
            self.assertNotIn(_PREDICTION_COLUMN, columns)
            # Only the query rows are scored (M:N partitioned table function).
            self.assertEqual(len(actual), _NUM_QUERY_ROWS)
            quantiles_column = next(column for column in actual.columns if column.upper() == _QUANTILES_COLUMN)
            quantiles = np.array([_as_float_list(value) for value in actual[quantiles_column]])
            # One value per requested level, in the order requested.
            self.assertEqual(quantiles.shape, (_NUM_QUERY_ROWS, len(alphas)))
            self.assertTrue(np.all(np.isfinite(quantiles)))
            # The predicted distribution's quantile function is non-decreasing in the level.
            self.assertTrue(np.all(quantiles[:, 0] <= quantiles[:, 1]))
            self.assertTrue(np.all(quantiles[:, 1] <= quantiles[:, 2]))

        self._test_registry_batch_inference(
            model=tabicl.TabICLRegressor(),
            X=input_df,
            input_spec=batch_inference_job_specs.InputSpec(
                partition_column=_PARTITION_COLUMN,
                params={"target_column": _TARGET_COLUMN, "alphas": alphas},
            ),
            output_spec=batch_inference_job_specs.OutputSpec(stage_location=output_stage_location),
            resources_spec=batch_inference_job_specs.ResourcesSpec(gpu_requests="1"),
            function_name="predict_quantiles",
            job_name=job_name,
            # No sample_input_data / signatures: the handler auto-generates both method signatures.
            options={"cuda_version": model_env.DEFAULT_CUDA_VERSION},
            prediction_assert_fn=check_output,
            skip_row_count_check=True,  # output is only the scored query rows
            model_name="model_tfm_tabicl_regressor",
            version_name=f"ver_{self._run_id}",
        )


if __name__ == "__main__":
    absltest.main()
