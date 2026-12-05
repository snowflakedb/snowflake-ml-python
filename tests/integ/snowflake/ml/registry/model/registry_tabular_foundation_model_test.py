import json
import os
import tempfile

import numpy as np
import pandas as pd
from absl.testing import absltest
from sklearn import datasets, model_selection

from snowflake.ml.model._model_composer.model_manifest import model_manifest_schema
from tests.integ.snowflake.ml.registry.model import registry_model_test_base

# tabicl is imported lazily in the test body and loads numba code compiled with @njit(cache=True).
# numba's default on-disk cache sits next to the installed package, which is read-only under the Bazel
# test sandbox, so the import otherwise fails with "no locator available". Point numba at a writable dir.
os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    os.path.join(os.environ.get("TEST_TMPDIR", tempfile.gettempdir()), "numba_cache"),
)

# tabicl downloads its foundation checkpoint via hf_hub_download, which stages files under
# $HOME/.cache/huggingface by default -- read-only in the Bazel test sandbox, so makedirs fails before
# the mirror is even contacted. Point the HF cache at a writable dir (the HF endpoint is set separately
# by .bazelrc to the Artifactory mirror).
os.environ.setdefault(
    "HF_HOME",
    os.path.join(os.environ.get("TEST_TMPDIR", tempfile.gettempdir()), "hf_home"),
)

# tabicl and structured-data-models are PyPI-only; serve them in the warehouse through the shared PyPI
# artifact repository.
_PIP_ARTIFACT_REPOSITORY_MAP = {"pip": "snowflake.snowpark.pypi_shared_repository"}
_TARGET_COLUMN = "TARGET"
_PREDICTION_COLUMN = "PREDICTION"
_QUANTILES_COLUMN = "QUANTILES"


def _as_float_list(value: object) -> list[float]:
    """Decode one array cell of a result, which may arrive as a list, ndarray, or JSON string."""
    if isinstance(value, str):
        value = json.loads(value)
    return [float(element) for element in np.asarray(value).reshape(-1)]


# A fitted estimator is served bound: a non-partitioned scalar predict, not a table function.
_BOUND_PREDICT_ASSERTS = {
    "is_partitioned": {"predict": False},
    "function_type": {"predict": model_manifest_schema.ModelMethodFunctionTypes.FUNCTION},
}


class TestRegistryTabularFoundationModelInteg(registry_model_test_base.RegistryModelTestBase):
    """End-to-end bound serving of fitted tabular foundation models (TabICL, Kumo Tabular) in the warehouse.

    A fitted model is served *bound*: its training frame is packaged as the context, the model is re-fit
    on load, and ``predict`` is a plain scalar function over named feature columns.
    """

    def test_tabicl_bound_classifier(self) -> None:
        import tabicl

        feature_columns = ["SEPAL_LENGTH", "SEPAL_WIDTH", "PETAL_LENGTH", "PETAL_WIDTH"]
        data = datasets.load_iris()
        features = pd.DataFrame(data.data, columns=feature_columns)
        labels = pd.Series(data.target, name=_TARGET_COLUMN)
        x_train, x_test, y_train, _ = model_selection.train_test_split(
            features, labels, train_size=80, test_size=15, random_state=42, stratify=labels
        )
        x_train = x_train.reset_index(drop=True)
        x_test = x_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)

        model = tabicl.TabICLClassifier(n_estimators=2, device="cpu", random_state=42)
        model.fit(x_train, y_train.to_numpy())

        training_frame = x_train.copy()
        training_frame[_TARGET_COLUMN] = y_train.to_numpy()
        expected_labels = np.asarray(model.predict(x_test)).astype(int)

        def _check_predict(res: pd.DataFrame) -> None:
            self.assertIn(_PREDICTION_COLUMN, res.columns)
            self.assertEqual(len(res), len(expected_labels))
            served_labels = res[_PREDICTION_COLUMN].astype(float).round().astype(int).to_numpy()
            agreement = float((served_labels == expected_labels).mean())
            self.assertGreaterEqual(agreement, 0.75)

        self._test_registry_model(
            model=model,
            sample_input_data=training_frame,
            prediction_assert_fns={"predict": (x_test, _check_predict)},
            is_partitioned_assert=_BOUND_PREDICT_ASSERTS["is_partitioned"],
            function_type_assert=_BOUND_PREDICT_ASSERTS["function_type"],
            artifact_repository_map=_PIP_ARTIFACT_REPOSITORY_MAP,
            options={"enable_explainability": False},
        )

    def test_kumo_bound_classifier(self) -> None:
        import sdm

        feature_columns = ["SEPAL_LENGTH", "SEPAL_WIDTH", "PETAL_LENGTH", "PETAL_WIDTH"]
        data = datasets.load_iris()
        features = pd.DataFrame(data.data, columns=feature_columns)
        labels = pd.Series(data.target, name=_TARGET_COLUMN)
        x_train, x_test, y_train, y_test = model_selection.train_test_split(
            features, labels, train_size=80, test_size=15, random_state=42, stratify=labels
        )
        x_train = x_train.reset_index(drop=True)
        x_test = x_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        expected_labels = y_test.to_numpy()

        model = sdm.models.KumoTabular(task="classification", size="small", device="cpu")
        model.fit(
            x=sdm.TableTensor.from_pandas(df=x_train, stypes=sdm.infer_stypes(x_train), device="cpu"),
            y=sdm.TableTensor.from_pandas(df=y_train.to_frame(), stypes={_TARGET_COLUMN: "categorical"}, device="cpu"),
            num_estimators=2,
        )

        training_frame = x_train.copy()
        training_frame[_TARGET_COLUMN] = y_train.to_numpy()

        def _check_predict(res: pd.DataFrame) -> None:
            self.assertIn(_PREDICTION_COLUMN, res.columns)
            self.assertEqual(len(res), len(expected_labels))
            served_labels = res[_PREDICTION_COLUMN].astype(float).round().astype(int).to_numpy()
            accuracy = float((served_labels == expected_labels).mean())
            self.assertGreaterEqual(accuracy, 0.8)

        self._test_registry_model(
            model=model,
            sample_input_data=training_frame,
            prediction_assert_fns={"predict": (x_test, _check_predict)},
            is_partitioned_assert=_BOUND_PREDICT_ASSERTS["is_partitioned"],
            function_type_assert=_BOUND_PREDICT_ASSERTS["function_type"],
            artifact_repository_map=_PIP_ARTIFACT_REPOSITORY_MAP,
            options={"enable_explainability": False},
        )

    @absltest.skip(  # type: ignore[misc]
        "TabICL regressor checkpoint (tabicl-regressor-v2) is not available in the offline CI "
        "Hugging Face mirror yet; test_tabicl_bound_classifier covers the bound-serving path."
    )
    def test_tabicl_bound_regressor(self) -> None:
        import tabicl

        feature_columns = ["FEATURE_0", "FEATURE_1", "FEATURE_2", "FEATURE_3"]
        feature_values, target_values = datasets.make_regression(
            n_samples=95, n_features=len(feature_columns), noise=0.1, random_state=42
        )
        features = pd.DataFrame(feature_values, columns=feature_columns)
        labels = pd.Series(target_values, name=_TARGET_COLUMN)
        x_train, x_test, y_train, _ = model_selection.train_test_split(
            features, labels, train_size=80, test_size=15, random_state=42
        )
        x_train = x_train.reset_index(drop=True)
        x_test = x_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)

        model = tabicl.TabICLRegressor(n_estimators=2, device="cpu", random_state=42)
        model.fit(x_train, y_train.to_numpy())

        training_frame = x_train.copy()
        training_frame[_TARGET_COLUMN] = y_train.to_numpy()
        expected_predictions = np.asarray(model.predict(x_test), dtype=float)

        def _check_predict(res: pd.DataFrame) -> None:
            self.assertIn(_PREDICTION_COLUMN, res.columns)
            self.assertEqual(len(res), len(expected_predictions))
            served_predictions = res[_PREDICTION_COLUMN].astype(float).to_numpy()
            self.assertTrue(np.all(np.isfinite(served_predictions)))
            # Local and served predictions share the checkpoint and re-fit context, so they should
            # track closely; correlation is robust to small cross-platform torch numeric drift.
            correlation = float(np.corrcoef(served_predictions, expected_predictions)[0, 1])
            self.assertGreaterEqual(correlation, 0.9)

        self._test_registry_model(
            model=model,
            sample_input_data=training_frame,
            prediction_assert_fns={"predict": (x_test, _check_predict)},
            is_partitioned_assert=_BOUND_PREDICT_ASSERTS["is_partitioned"],
            function_type_assert=_BOUND_PREDICT_ASSERTS["function_type"],
            artifact_repository_map=_PIP_ARTIFACT_REPOSITORY_MAP,
            options={"enable_explainability": False},
        )

    def test_tabicl_bound_regressor_predict_quantiles(self) -> None:
        import tabicl

        feature_columns = ["FEATURE_0", "FEATURE_1", "FEATURE_2", "FEATURE_3"]
        feature_values, target_values = datasets.make_regression(
            n_samples=95, n_features=len(feature_columns), noise=0.1, random_state=42
        )
        features = pd.DataFrame(feature_values, columns=feature_columns)
        labels = pd.Series(target_values, name=_TARGET_COLUMN)
        x_train, x_test, y_train, _ = model_selection.train_test_split(
            features, labels, train_size=80, test_size=15, random_state=42
        )
        x_train = x_train.reset_index(drop=True)
        x_test = x_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)

        model = tabicl.TabICLRegressor(n_estimators=2, device="cpu", random_state=42)
        model.fit(x_train, y_train.to_numpy())

        training_frame = x_train.copy()
        training_frame[_TARGET_COLUMN] = y_train.to_numpy()

        default_alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        custom_alphas = [0.05, 0.5, 0.95]
        expected_by_alphas = {
            tuple(alphas): np.asarray(model.predict(x_test, output_type="quantiles", alphas=alphas), dtype=float)
            for alphas in (default_alphas, custom_alphas)
        }

        def _served_quantiles(res: pd.DataFrame) -> np.ndarray:
            self.assertEqual(list(res.columns), [_QUANTILES_COLUMN])
            return np.array([_as_float_list(value) for value in res[_QUANTILES_COLUMN]])

        def _check_quantiles(res: pd.DataFrame, alphas: list[float]) -> None:
            served = _served_quantiles(res)
            expected = expected_by_alphas[tuple(alphas)]
            # One row per input row, one value per requested level, in the order requested.
            self.assertEqual(served.shape, expected.shape)
            self.assertTrue(np.all(np.isfinite(served)))
            # The quantile function is non-decreasing in the level.
            self.assertTrue(np.all(np.diff(served, axis=1) >= 0))
            # Local and served quantiles share the checkpoint and re-fit context, so they should track
            # closely; correlation is robust to small cross-platform torch numeric drift.
            for level_index in range(len(alphas)):
                correlation = float(np.corrcoef(served[:, level_index], expected[:, level_index])[0, 1])
                self.assertGreaterEqual(correlation, 0.9)

        self._test_registry_model(
            model=model,
            sample_input_data=training_frame,
            prediction_assert_fns={"predict_quantiles": (x_test, lambda res: _check_quantiles(res, default_alphas))},
            params_assert_fns={
                "predict_quantiles": (
                    x_test,
                    {"alphas": custom_alphas},
                    lambda res: _check_quantiles(res, custom_alphas),
                )
            },
            # Bound serving: both methods are plain scalar functions, not partitioned table functions.
            is_partitioned_assert={"predict": False, "predict_quantiles": False},
            function_type_assert={
                "predict": model_manifest_schema.ModelMethodFunctionTypes.FUNCTION,
                "predict_quantiles": model_manifest_schema.ModelMethodFunctionTypes.FUNCTION,
            },
            artifact_repository_map=_PIP_ARTIFACT_REPOSITORY_MAP,
            options={"enable_explainability": False},
        )


if __name__ == "__main__":
    absltest.main()
