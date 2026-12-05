"""Unit tests for logging NVIDIA Kumo Tabular through the tabular foundation model handler.

These run the real ``sdm`` library on CPU with randomly initialized weights (``pretrained=False``), so no
checkpoint is downloaded; the assertions cover packaging, signatures, and serving mechanics, not accuracy.
"""

import json
import os
import shutil
import tempfile
from typing import Any, cast

import numpy as np
import pandas as pd
from absl.testing import absltest

from snowflake.ml.model import model_signature
from snowflake.ml.model._packager import model_handler
from snowflake.ml.model._packager.model_env import model_env
from snowflake.ml.model._packager.model_handlers import (
    tabular_foundation_model as tfm_handler,
)
from snowflake.ml.model._packager.model_handlers.tabular_foundation_model_adapters import (
    kumo,
)
from snowflake.ml.model._packager.model_meta import model_meta, model_meta_schema

_TARGET = tfm_handler.DEFAULT_TARGET_COLUMN
_NUM_CONTEXT_ROWS = 30
_NUM_QUERY_ROWS = 10
_CLASS_LABELS = ("high", "low", "mid")


def _features() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    num_rows = _NUM_CONTEXT_ROWS + _NUM_QUERY_ROWS
    return pd.DataFrame(
        {
            "AGE": rng.normal(40.0, 10.0, num_rows),
            "CITY": rng.choice(["sf", "nyc", "la"], num_rows),
            "ACTIVE": rng.choice([True, False], num_rows),
        }
    )


def _class_labels() -> np.ndarray:
    return np.resize(np.asarray(_CLASS_LABELS), _NUM_CONTEXT_ROWS)


def _regression_labels() -> np.ndarray:
    return np.linspace(10.0, 40.0, _NUM_CONTEXT_ROWS)


def _training_frame(labels: np.ndarray) -> pd.DataFrame:
    frame = _features().iloc[:_NUM_CONTEXT_ROWS].reset_index(drop=True)
    frame[_TARGET] = labels
    return frame


def _query_frame() -> pd.DataFrame:
    return _features().iloc[_NUM_CONTEXT_ROWS:].reset_index(drop=True)


def _packed_partition(labels: np.ndarray) -> pd.DataFrame:
    """One unbound partition: labeled context rows followed by null-target query rows."""
    records = [
        {key: (bool(value) if isinstance(value, np.bool_) else value) for key, value in row.items()}
        for row in _features().to_dict("records")
    ]
    return pd.DataFrame(
        {
            tfm_handler.FEATURES_COLUMN: records,
            _TARGET: list(labels) + [None] * _NUM_QUERY_ROWS,
        }
    )


def _feature_dtype(spec: Any) -> model_signature.DataType:
    assert isinstance(spec, model_signature.FeatureSpec)
    return spec._dtype


def _blob_options(meta: model_meta.ModelMetadata) -> model_meta_schema.TabularFoundationModelBlobOptions:
    return cast(model_meta_schema.TabularFoundationModelBlobOptions, meta.models[meta.name].options)


class KumoTabularAdapterTest(absltest.TestCase):
    _HANDLER = tfm_handler.TabularFoundationModelHandler

    def _new_model(self, task: str | None, *, size: str = "small", device: str = "cpu") -> Any:
        import sdm

        return sdm.models.KumoTabular(task=task, size=size, pretrained=False, device=device)

    def _fit_natively(self, model: Any, labels: np.ndarray, *, num_estimators: int) -> None:
        """Fit the way a Kumo user does, on ``sdm.TableTensor`` inputs."""
        import sdm

        features = _features().iloc[:_NUM_CONTEXT_ROWS]
        target_stype = "categorical" if labels.dtype.kind in ("U", "O") else "numerical"
        model.fit(
            x=sdm.TableTensor.from_pandas(df=features, stypes=sdm.infer_stypes(features), device="cpu"),
            y=sdm.TableTensor.from_pandas(df=pd.DataFrame({"y": labels}), stypes={"y": target_stype}, device="cpu"),
            num_estimators=num_estimators,
        )

    def _new_meta(self) -> model_meta.ModelMetadata:
        return model_meta.ModelMetadata(name="kumo", env=model_env.ModelEnv(), model_type="tabular_foundation_model")

    def _save(self, model: Any, meta: model_meta.ModelMetadata, sample_input_data: Any = None) -> str:
        temp_dir = tempfile.mkdtemp()
        self.addCleanup(lambda: shutil.rmtree(temp_dir, ignore_errors=True))
        self._HANDLER.save_model(
            name=meta.name,
            model=model,
            model_meta=meta,
            model_blobs_dir_path=temp_dir,
            sample_input_data=sample_input_data,
        )
        return temp_dir

    def _load(self, meta: model_meta.ModelMetadata, temp_dir: str) -> Any:
        return self._HANDLER.load_model(name=meta.name, model_meta=meta, model_blobs_dir_path=temp_dir)

    def _init_params(self, meta: model_meta.ModelMetadata, temp_dir: str) -> dict[str, Any]:
        with open(os.path.join(temp_dir, meta.name, "model", "init_params.json"), encoding="utf-8") as init_file:
            return cast(dict[str, Any], json.load(init_file))

    def test_find_handler_routes_kumo_to_tabular_handler(self) -> None:
        # KumoTabular is a torch.nn.Module, so the PyTorch handler must not claim it first.
        for task in ("classification", "regression"):
            handler = model_handler.find_handler(self._new_model(task))
            assert handler is not None
            self.assertEqual(handler.HANDLER_TYPE, "tabular_foundation_model")

    def test_supported_target_platforms_are_unrestricted(self) -> None:
        for size in ("small", "large"):
            model = self._new_model("classification", size=size, device="meta")
            self.assertIsNone(self._HANDLER.get_supported_target_platforms(model))

    def test_rejects_model_built_for_both_tasks(self) -> None:
        with self.assertRaisesRegex(ValueError, "build the model for one task"):
            self._save(self._new_model(None), self._new_meta())

    def test_size_is_read_from_parameter_shapes(self) -> None:
        self.assertEqual(kumo._size_of(self._new_model("regression")), "small")
        for size in ("medium", "large"):
            self.assertEqual(kumo._size_of(self._new_model("classification", size=size, device="meta")), size)

    def test_rejects_architecture_of_no_published_size(self) -> None:
        import torch

        model = self._new_model("classification", device="meta")
        next(iter(model.models.values())).row_project = torch.nn.Linear(512, 512, device="meta")
        with self.assertRaisesRegex(
            ValueError,
            "^Kumo Tabular: the model's architecture matches none of the published sizes: small, medium, large\\.$",
        ):
            kumo._size_of(model)

    def test_load_rejects_size_the_installed_sdm_cannot_build(self) -> None:
        meta = self._new_meta()
        temp_dir = self._save(self._new_model("regression"), meta)
        init_params = self._init_params(meta, temp_dir)
        init_params["size"] = "huge"
        with open(os.path.join(temp_dir, meta.name, "model", "init_params.json"), "w", encoding="utf-8") as init_file:
            json.dump(init_params, init_file)

        with self.assertRaisesRegex(
            ValueError,
            "^Kumo Tabular: the logged model's size 'huge' is not one the installed structured-data-models release "
            "can build: small, medium, large\\.$",
        ):
            self._load(meta, temp_dir)

    def test_unbound_save_uses_generic_signature(self) -> None:
        meta = self._new_meta()
        temp_dir = self._save(self._new_model("classification"), meta)

        signature = meta.signatures["predict"]
        self.assertEqual([spec.name for spec in signature.inputs], [tfm_handler.FEATURES_COLUMN, _TARGET])
        self.assertEqual(_feature_dtype(signature.inputs[0]), model_signature.DataType.OBJECT)
        self.assertEqual(_feature_dtype(signature.inputs[1]), model_signature.DataType.STRING)
        self.assertEqual(
            [spec.name for spec in signature.outputs],
            [tfm_handler.OUTPUT_FEATURES_COLUMN, tfm_handler.PREDICTION_COLUMN],
        )
        self.assertEqual(
            meta.function_properties["predict"],
            {model_meta_schema.FunctionProperties.PARTITIONED.value: True},
        )

        options = _blob_options(meta)
        self.assertEqual(options["adapter"], "kumo_tabular")
        self.assertEqual(options["estimator_type"], "KumoTabular")
        self.assertEqual(options["model_type"], "classification")
        self.assertEqual(options["serving_mode"], "unbound")
        self.assertNotIn("context_file", options)

        init_params = self._init_params(meta, temp_dir)
        self.assertEqual(init_params["task"], "classification")
        self.assertEqual(init_params["size"], "small")
        self.assertEqual(init_params["num_estimators"], 8)
        self.assertNotIn("model", init_params)
        self.assertTrue(
            os.path.isfile(os.path.join(temp_dir, meta.name, "model", "foundation", "kumo_tabular.safetensors"))
        )

    def test_save_pins_local_sdm_version(self) -> None:
        from importlib import metadata

        meta = self._new_meta()
        self._save(self._new_model("regression"), meta)
        self.assertIn(
            f"structured-data-models=={metadata.version('structured-data-models')}", meta.env.pip_requirements
        )

    def test_unbound_sample_refines_scalar_types(self) -> None:
        meta = self._new_meta()
        self._save(self._new_model("regression"), meta, _packed_partition(_regression_labels()))

        signature = meta.signatures["predict"]
        self.assertEqual(_feature_dtype(signature.inputs[1]), model_signature.DataType.DOUBLE)
        self.assertEqual(_feature_dtype(signature.outputs[1]), model_signature.DataType.DOUBLE)

    def test_unbound_load_restores_weights_and_scores_partition(self) -> None:
        import torch

        model = self._new_model("classification")
        meta = self._new_meta()
        temp_dir = self._save(model, meta)

        loaded = self._load(meta, temp_dir)
        self.assertIsInstance(loaded, kumo.KumoTabularEstimator)
        self.assertFalse(loaded.__sklearn_is_fitted__())
        loaded_state = loaded.model.state_dict()
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, loaded_state[name]), name)

        custom = self._HANDLER.convert_as_custom_model(loaded, meta)
        output = custom.predict(_packed_partition(_class_labels()))  # type: ignore[attr-defined]
        self.assertEqual(list(output.columns), [tfm_handler.OUTPUT_FEATURES_COLUMN, tfm_handler.PREDICTION_COLUMN])
        self.assertEqual(len(output), _NUM_QUERY_ROWS)
        self.assertTrue(set(output[tfm_handler.PREDICTION_COLUMN]).issubset(_CLASS_LABELS))

    def test_unbound_regression_scores_doubles(self) -> None:
        meta = self._new_meta()
        temp_dir = self._save(self._new_model("regression"), meta)

        custom = self._HANDLER.convert_as_custom_model(self._load(meta, temp_dir), meta)
        output = custom.predict(_packed_partition(_regression_labels()))  # type: ignore[attr-defined]
        self.assertEqual(len(output), _NUM_QUERY_ROWS)
        self.assertEqual(output[tfm_handler.PREDICTION_COLUMN].dtype, np.float64)

    def test_fitted_model_is_detected_as_bound(self) -> None:
        model = self._new_model("classification")
        self.assertFalse(kumo.KumoAdapter.is_fitted(model))
        self._fit_natively(model, _class_labels(), num_estimators=2)
        self.assertTrue(kumo.KumoAdapter.is_fitted(model))
        model.clear()
        self.assertFalse(kumo.KumoAdapter.is_fitted(model))

    def test_bound_save_uses_fixed_signature_and_keeps_estimator_count(self) -> None:
        model = self._new_model("classification")
        self._fit_natively(model, _class_labels(), num_estimators=3)
        meta = self._new_meta()
        temp_dir = self._save(model, meta, _training_frame(_class_labels()))

        signature = meta.signatures["predict"]
        self.assertEqual(
            [(spec.name, _feature_dtype(spec)) for spec in signature.inputs],
            [
                ("AGE", model_signature.DataType.DOUBLE),
                ("CITY", model_signature.DataType.STRING),
                ("ACTIVE", model_signature.DataType.BOOL),
            ],
        )
        self.assertEqual(
            [(spec.name, _feature_dtype(spec)) for spec in signature.outputs],
            [(tfm_handler.PREDICTION_COLUMN, model_signature.DataType.STRING)],
        )
        self.assertFalse(signature.params)
        self.assertNotIn("predict", meta.function_properties)

        options = _blob_options(meta)
        self.assertEqual(options["serving_mode"], "bound")
        self.assertEqual(options["context_file"], "context.json")
        self.assertEqual(self._init_params(meta, temp_dir)["num_estimators"], 3)

    def test_bound_load_predicts_like_the_logged_context(self) -> None:
        model = self._new_model("regression")
        self._fit_natively(model, _regression_labels(), num_estimators=2)
        training_frame = _training_frame(_regression_labels())
        meta = self._new_meta()
        temp_dir = self._save(model, meta, training_frame)

        expected = (
            kumo.KumoAdapter.as_estimator(model)
            .fit(training_frame.drop(columns=[_TARGET]), training_frame[_TARGET].to_numpy())
            .predict(_query_frame())
        )
        loaded = self._load(meta, temp_dir)
        self.assertTrue(loaded.__sklearn_is_fitted__())
        self.assertEqual(loaded.num_estimators, 2)

        custom = self._HANDLER.convert_as_custom_model(loaded, meta)
        output = custom.predict(_query_frame())  # type: ignore[attr-defined]
        self.assertEqual(list(output.columns), [tfm_handler.PREDICTION_COLUMN])
        np.testing.assert_allclose(output[tfm_handler.PREDICTION_COLUMN].to_numpy(), expected, rtol=1e-5)

    def test_bound_requires_training_frame(self) -> None:
        model = self._new_model("regression")
        self._fit_natively(model, _regression_labels(), num_estimators=1)
        with self.assertRaisesRegex(ValueError, "require sample_input_data"):
            self._save(model, self._new_meta())

    def test_predictions_do_not_depend_on_batching(self) -> None:
        estimator = kumo.KumoAdapter.as_estimator(self._new_model("classification"))
        estimator.num_estimators = 4
        estimator.fit(_features().iloc[:_NUM_CONTEXT_ROWS], _class_labels())

        query = _query_frame()
        whole = estimator.predict(query)
        split = np.concatenate([estimator.predict(query.iloc[:3]), estimator.predict(query.iloc[3:])])
        np.testing.assert_array_equal(whole, split)

    def test_classification_returns_original_label_values(self) -> None:
        estimator = kumo.KumoAdapter.as_estimator(self._new_model("classification"))
        integer_labels = np.arange(_NUM_CONTEXT_ROWS) % 3
        estimator.fit(_features().iloc[:_NUM_CONTEXT_ROWS], integer_labels)

        predictions = estimator.predict(_query_frame())
        self.assertEqual(predictions.dtype.kind, "i")
        self.assertTrue(set(predictions.tolist()).issubset({0, 1, 2}))

    def test_estimator_rejects_unfitted_and_incomplete_input(self) -> None:
        estimator = kumo.KumoAdapter.as_estimator(self._new_model("regression"))
        with self.assertRaisesRegex(ValueError, "fit the model on a labeled context"):
            estimator.predict(_query_frame())

        estimator.fit(_features().iloc[:_NUM_CONTEXT_ROWS], _regression_labels())
        with self.assertRaisesRegex(ValueError, r"missing feature columns \['CITY'\]"):
            estimator.predict(_query_frame().drop(columns=["CITY"]))


if __name__ == "__main__":
    absltest.main()
