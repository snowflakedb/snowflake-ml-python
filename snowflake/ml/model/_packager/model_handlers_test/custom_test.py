import asyncio
import os
import tempfile
import warnings
from unittest import mock

import numpy as np
import pandas as pd
import yaml
from absl.testing import absltest

from snowflake.ml._internal import platform_capabilities
from snowflake.ml.model import custom_model, model_signature, type_hints as model_types
from snowflake.ml.model._packager import model_packager
from snowflake.ml.model._packager.model_meta import model_meta, model_meta_schema


class DemoModel(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"output": input["c1"]})


class DemoModelWithParams(custom_model.CustomModel):
    """Custom model with keyword-only parameters for testing parameter extraction."""

    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(
        self, input: pd.DataFrame, *, threshold: float = 0.5, max_iter: int = 100, name: str = "default"
    ) -> pd.DataFrame:
        return pd.DataFrame({"output": input["c1"] * threshold})


class PartitionedDemoModel(custom_model.CustomModel):
    @custom_model.partitioned_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"output": input["c1"]})


class MixedPartitionedDemoModel(custom_model.CustomModel):
    @custom_model.partitioned_api
    def predict_partitioned(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"output": input["c1"]})

    @custom_model.inference_api
    def predict_regular(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"output": input["c1"]})

    @custom_model.inference_api
    def predict_regular2(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"output": input["c1"]})

    @custom_model.partitioned_api
    def predict_partitioned2(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"output": input["c1"]})


class AnotherDemoModel(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(input[["c1", "c2"]])


class ComposeModel(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            (self.context.model_ref("m1").predict(input)["c1"] + self.context.model_ref("m2").predict(input)["output"])
            / 2,
            columns=["output"],
        )


class SortsBeforePrimaryComposeModel(custom_model.CustomModel):
    """Composes sub-models whose names sort before the fixed primary blob name."""

    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            (
                self.context.model_ref("A_FIRST").predict(input)["c1"]
                + self.context.model_ref("B_SECOND").predict(input)["output"]
            )
            / 2,
            columns=["output"],
        )


class AsyncComposeModel(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    async def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        res1 = await self.context.model_ref("m1").predict.async_run(input)
        res_sum = res1["output"] + self.context.model_ref("m2").predict(input)["output"]
        return pd.DataFrame(res_sum / 2)


class DemoModelWithArtifacts(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)
        with open(context.path("bias"), encoding="utf-8") as f:
            v = int(f.read())
        self.bias = v

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"output": input["c1"] + self.bias})


class DemoModelWithManyArtifacts(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)
        with open(os.path.join(context.path("bias"), "bias1"), encoding="utf-8") as f:
            v1 = int(f.read())
        with open(os.path.join(context.path("bias"), "bias2"), encoding="utf-8") as f:
            v2 = int(f.read())
        self.bias = v1 + v2

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"output": input["c1"] + self.bias})


class EchoModel(custom_model.CustomModel):
    """Echoes an open OBJECT map so callers can keep caller-chosen keys."""

    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"payload": input["payload"]})


class CustomHandlerTest(absltest.TestCase):
    def test_custom_model_with_multiple_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            os.mkdir(os.path.join(tmpdir, "bias"))
            with open(os.path.join(tmpdir, "bias", "bias1"), "w", encoding="utf-8") as f:
                f.write("25")
            with open(os.path.join(tmpdir, "bias", "bias2"), "w", encoding="utf-8") as f:
                f.write("68")
            lm = DemoModelWithManyArtifacts(
                custom_model.ModelContext(
                    models={}, artifacts={"bias": os.path.join(tmpdir, "bias", "")}
                )  # Test sanitizing user path input.
            )
            arr = np.array([[1, 2, 3], [4, 2, 5]])
            d = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
            s = {"predict": model_signature.infer_signature(d, lm.predict(d))}
            with self.assertRaises(NotImplementedError):
                model_packager.ModelPackager(os.path.join(tmpdir, "model1")).save(
                    name="model1",
                    model=lm,
                    signatures=s,
                    metadata={"author": "halu", "version": "1"},
                    options={"enable_explainability": True},
                )

            model_packager.ModelPackager(os.path.join(tmpdir, "model1")).save(
                name="model1",
                model=lm,
                signatures=s,
                metadata={"author": "halu", "version": "1"},
                options=model_types.CustomModelSaveOption(),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("error")

                pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
                pk.load()
                assert pk.model
                assert pk.meta
                assert isinstance(pk.model, DemoModelWithManyArtifacts)
                res = pk.model.predict(d)
                np.testing.assert_allclose(res["output"], pd.Series(np.array([94, 97])))

                pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
                pk.load(as_custom_model=True)
                assert pk.model
                assert pk.meta
                assert isinstance(pk.model, DemoModelWithManyArtifacts)
                res = pk.model.predict(d)
                np.testing.assert_allclose(res["output"], pd.Series(np.array([94, 97])))
                self.assertEqual(pk.meta.metadata["author"] if pk.meta.metadata else None, "halu")

                model_packager.ModelPackager(os.path.join(tmpdir, "model1_no_sig")).save(
                    name="model1_no_sig",
                    model=lm,
                    sample_input_data=d,
                    metadata={"author": "halu", "version": "1"},
                    options={"relax_version": False},
                )

                pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1_no_sig"))
                pk.load()
                assert pk.model
                assert pk.meta
                assert isinstance(pk.model, DemoModelWithManyArtifacts)
                res = pk.model.predict(d)
                np.testing.assert_allclose(res["output"], pd.Series(np.array([94, 97])))
                self.assertEqual(s, pk.meta.signatures)

    @mock.patch.object(model_meta, "_is_client_model_spec_v2_write_enabled", autospec=True, return_value=True)
    def test_v2_primary_model_is_written_under_fixed_blob_name(self, _: mock.Mock) -> None:
        d = pd.DataFrame(np.array([[1, 2, 3], [4, 2, 5]]), columns=["c1", "c2", "c3"])
        compose_model = SortsBeforePrimaryComposeModel(
            custom_model.ModelContext(
                models={
                    "A_FIRST": AnotherDemoModel(custom_model.ModelContext()),
                    "B_SECOND": DemoModel(custom_model.ModelContext()),
                }
            )
        )
        expected = compose_model.predict(d)
        signatures = {"predict": model_signature.infer_signature(d, expected)}

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            platform_capabilities.PlatformCapabilities.mock_features(
                {platform_capabilities.ENABLE_PIP_ONLY_PACKAGING: False}
            ),
        ):
            model_dir = os.path.join(tmpdir, "model1")
            model_packager.ModelPackager(model_dir).save(
                name="model1",
                model=compose_model,
                signatures=signatures,
                options=model_types.CustomModelSaveOption(),
            )

            primary_name = model_meta_schema.PRIMARY_MODEL_BLOB_NAME
            self.assertEqual(
                set(os.listdir(os.path.join(model_dir, model_packager.ModelPackager.MODEL_BLOBS_DIR))),
                {"A_FIRST", "B_SECOND", primary_name},
            )
            with open(os.path.join(model_dir, model_meta.MODEL_METADATA_FILE), encoding="utf-8") as spec_file:
                spec = yaml.safe_load(spec_file)
            self.assertNotIn("name", spec["model"])
            blob_names = list(spec["model"]["details"]["models"])
            self.assertEqual(set(blob_names), {"A_FIRST", "B_SECOND", primary_name})
            # Keys are written in sorted order, so a sub-model comes first and the primary is found by name.
            self.assertEqual(blob_names[0], "A_FIRST")

            loaded = model_packager.ModelPackager(model_dir)
            loaded.load()
            assert isinstance(loaded.model, SortsBeforePrimaryComposeModel)
            assert loaded.meta
            self.assertEqual(loaded.meta.name, primary_name)
            np.testing.assert_allclose(loaded.model.predict(d), expected)

    @mock.patch.object(model_meta, "_is_client_model_spec_v2_write_enabled", autospec=True, return_value=False)
    def test_legacy_primary_model_keeps_logged_name(self, _: mock.Mock) -> None:
        d = pd.DataFrame(np.array([[1, 2, 3], [4, 2, 5]]), columns=["c1", "c2", "c3"])
        compose_model = SortsBeforePrimaryComposeModel(
            custom_model.ModelContext(
                models={
                    "A_FIRST": AnotherDemoModel(custom_model.ModelContext()),
                    "B_SECOND": DemoModel(custom_model.ModelContext()),
                }
            )
        )
        expected = compose_model.predict(d)
        signatures = {"predict": model_signature.infer_signature(d, expected)}

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            platform_capabilities.PlatformCapabilities.mock_features(
                {platform_capabilities.ENABLE_PIP_ONLY_PACKAGING: False}
            ),
        ):
            model_dir = os.path.join(tmpdir, "model1")
            model_packager.ModelPackager(model_dir).save(
                name="model1",
                model=compose_model,
                signatures=signatures,
                options=model_types.CustomModelSaveOption(),
            )

            self.assertEqual(
                set(os.listdir(os.path.join(model_dir, model_packager.ModelPackager.MODEL_BLOBS_DIR))),
                {"A_FIRST", "B_SECOND", "model1"},
            )
            with open(os.path.join(model_dir, model_meta.MODEL_METADATA_FILE), encoding="utf-8") as spec_file:
                spec = yaml.safe_load(spec_file)
            self.assertEqual(spec["name"], "model1")
            self.assertIn("model1", spec["models"])
            self.assertNotIn(model_meta_schema.PRIMARY_MODEL_BLOB_NAME, spec["models"])

            loaded = model_packager.ModelPackager(model_dir)
            loaded.load()
            assert loaded.meta
            self.assertEqual(loaded.meta.name, "model1")

    @mock.patch.object(model_meta, "_is_client_model_spec_v2_write_enabled", autospec=True, return_value=True)
    def test_v2_rejects_sub_model_named_like_primary_blob(self, _: mock.Mock) -> None:
        d = pd.DataFrame(np.array([[1, 2, 3], [4, 2, 5]]), columns=["c1", "c2", "c3"])
        reserved_name = model_meta_schema.PRIMARY_MODEL_BLOB_NAME
        compose_model = ComposeModel(
            custom_model.ModelContext(
                models={
                    "m1": AnotherDemoModel(custom_model.ModelContext()),
                    "m2": DemoModel(custom_model.ModelContext()),
                    reserved_name: DemoModel(custom_model.ModelContext()),
                }
            )
        )
        signatures = {"predict": model_signature.infer_signature(d, compose_model.predict(d))}

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            platform_capabilities.PlatformCapabilities.mock_features(
                {platform_capabilities.ENABLE_PIP_ONLY_PACKAGING: False}
            ),
        ):
            with self.assertRaisesRegex(ValueError, "reserved for the primary model"):
                model_packager.ModelPackager(os.path.join(tmpdir, "model1")).save(
                    name="model1",
                    model=compose_model,
                    signatures=signatures,
                    options=model_types.CustomModelSaveOption(),
                )

    def test_model_composition(self) -> None:
        arr = np.array([[1, 2, 3], [4, 2, 5]])
        d = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
        aclf = AnotherDemoModel(custom_model.ModelContext())
        clf = DemoModel(custom_model.ModelContext())
        model_context = custom_model.ModelContext(
            models={
                "m1": aclf,
                "m2": clf,
            }
        )
        acm = ComposeModel(model_context)
        p1 = clf.predict(d)
        p2 = acm.predict(d)
        s = {"predict": model_signature.infer_signature(d, p2)}
        with tempfile.TemporaryDirectory() as tmpdir:
            model_packager.ModelPackager(os.path.join(tmpdir, "model1")).save(
                name="model1",
                model=acm,
                signatures=s,
                metadata={"author": "halu", "version": "1"},
                options=model_types.CustomModelSaveOption(),
            )
            pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
            pk.load()
            assert pk.model
            assert pk.meta
            assert isinstance(pk.model, ComposeModel)
            p3 = pk.model.predict(d)

            pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
            pk.load(as_custom_model=True)
            assert pk.model
            assert pk.meta
            assert isinstance(pk.model, ComposeModel)
            p4 = pk.model.predict(d)
            np.testing.assert_allclose(p1, p2)
            np.testing.assert_allclose(p2, p3)
            np.testing.assert_allclose(p2, p4)

    def test_async_model_composition(self) -> None:
        async def _test(self: "CustomHandlerTest") -> None:
            arr = np.array([[1, 2, 3], [4, 2, 5]])
            d = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
            clf = DemoModel(custom_model.ModelContext())
            model_context = custom_model.ModelContext(
                models={
                    "m1": clf,
                    "m2": clf,
                }
            )
            acm = AsyncComposeModel(model_context)
            p1 = clf.predict(d)
            p2 = await acm.predict(d)
            s = {"predict": model_signature.infer_signature(d, p2)}
            with tempfile.TemporaryDirectory() as tmpdir:
                model_packager.ModelPackager(os.path.join(tmpdir, "model1")).save(
                    name="model1",
                    model=acm,
                    signatures=s,
                    metadata={"author": "halu", "version": "1"},
                    options=model_types.CustomModelSaveOption(),
                )
                pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
                pk.load()
                assert pk.model
                assert pk.meta
                assert isinstance(pk.model, AsyncComposeModel)
                p3 = await pk.model.predict(d)

                pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
                pk.load(as_custom_model=True)
                assert pk.model
                assert pk.meta
                assert isinstance(pk.model, AsyncComposeModel)
                p4 = await pk.model.predict(d)
                np.testing.assert_allclose(p1, p2)
                np.testing.assert_allclose(p2, p3)
                np.testing.assert_allclose(p2, p4)

        asyncio.run(_test(self))

    def test_custom_model_with_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "bias"), "w", encoding="utf-8") as f:
                f.write("10")
            lm = DemoModelWithArtifacts(
                custom_model.ModelContext(models={}, artifacts={"bias": os.path.join(tmpdir, "bias")})
            )
            arr = np.array([[1, 2, 3], [4, 2, 5]])
            d = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
            s = {"predict": model_signature.infer_signature(d, lm.predict(d))}
            model_packager.ModelPackager(os.path.join(tmpdir, "model1")).save(
                name="model1",
                model=lm,
                signatures=s,
                metadata={"author": "halu", "version": "1"},
                options=model_types.CustomModelSaveOption(),
            )

            pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
            pk.load()
            assert pk.model
            assert pk.meta
            assert isinstance(pk.model, DemoModelWithArtifacts)
            res = pk.model.predict(d)
            np.testing.assert_allclose(res["output"], pd.Series(np.array([11, 14])))

            # test re-init when loading the model
            with open(
                os.path.join(tmpdir, "model1", "models", "model1", "artifacts", "bias"), "w", encoding="utf-8"
            ) as f:
                f.write("20")

            pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
            pk.load(as_custom_model=True)
            assert pk.model
            assert pk.meta
            assert isinstance(pk.model, DemoModelWithArtifacts)
            res = pk.model.predict(d)

            np.testing.assert_allclose(res["output"], pd.Series(np.array([21, 24])))
            self.assertEqual(pk.meta.metadata["author"] if pk.meta.metadata else None, "halu")

    def test_custom_model_with_artifacts_v2_spec_round_trip(self) -> None:
        """The v2 spec writes artifacts as {path, type} (what GS validates) and the model loads back from it."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "bias"), "w", encoding="utf-8") as f:
                f.write("10")
            lm = DemoModelWithArtifacts(
                custom_model.ModelContext(models={}, artifacts={"bias": os.path.join(tmpdir, "bias")})
            )
            d = pd.DataFrame(np.array([[1, 2, 3], [4, 2, 5]]), columns=["c1", "c2", "c3"])
            s = {"predict": model_signature.infer_signature(d, lm.predict(d))}

            with (
                mock.patch.object(model_meta, "_is_client_model_spec_v2_write_enabled", return_value=True),
                platform_capabilities.PlatformCapabilities.mock_features(
                    {platform_capabilities.ENABLE_PIP_ONLY_PACKAGING: False}
                ),
            ):
                model_packager.ModelPackager(os.path.join(tmpdir, "model1")).save(
                    name="model1",
                    model=lm,
                    signatures=s,
                    options=model_types.CustomModelSaveOption(),
                )

            with open(os.path.join(tmpdir, "model1", model_meta.MODEL_METADATA_FILE), encoding="utf-8") as spec_file:
                spec = yaml.safe_load(spec_file)
            self.assertEqual(spec["version"], "2.0")
            blob_name = next(iter(spec["model"]["details"]["models"]))
            artifacts = spec["model"]["details"]["models"][blob_name]["artifacts"]
            self.assertEqual(artifacts, {"bias": {"path": "artifacts/bias", "type": "file"}})

            pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
            pk.load()
            assert pk.model
            assert pk.meta
            self.assertEqual(pk.meta.original_metadata_version, "2.0")
            assert isinstance(pk.model, DemoModelWithArtifacts)
            np.testing.assert_allclose(pk.model.predict(d)["output"], pd.Series(np.array([11, 14])))

            # The artifact is read back from the packaged blob: changing it changes the loaded model.
            with open(
                os.path.join(tmpdir, "model1", "models", blob_name, "artifacts", "bias"), "w", encoding="utf-8"
            ) as f:
                f.write("20")
            pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
            pk.load(as_custom_model=True)
            assert isinstance(pk.model, DemoModelWithArtifacts)
            self.assertEqual(pk.model.bias, 20)

    def test_custom_model_with_partitioned_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lm = PartitionedDemoModel()

            arr = np.array([[1, 2, 3], [4, 2, 5]])
            d = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
            s = {"predict": model_signature.infer_signature(d, lm.predict(d))}
            model_metadata = model_packager.ModelPackager(os.path.join(tmpdir, "model1")).save(
                name="model1",
                model=lm,
                signatures=s,
                options=model_types.CustomModelSaveOption(),
            )

            pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
            pk.load()
            assert pk.model
            assert pk.meta

            assert model_metadata.function_properties == {
                "predict": {model_meta_schema.FunctionProperties.PARTITIONED.value: True}
            }
            assert isinstance(pk.model, PartitionedDemoModel)
            res = pk.model.predict(d)
            np.testing.assert_allclose(res["output"], pd.Series(np.array([1, 4])))

    def test_custom_model_with_parameters_inferred(self) -> None:
        """Test that parameters are automatically extracted from custom model methods."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lm = DemoModelWithParams(custom_model.ModelContext())

            arr = np.array([[1, 2, 3], [4, 2, 5]])
            d = pd.DataFrame(arr, columns=["c1", "c2", "c3"])

            # Save without explicit signature - parameters should be inferred
            model_packager.ModelPackager(os.path.join(tmpdir, "model1")).save(
                name="model1",
                model=lm,
                sample_input_data=d,
                options=model_types.CustomModelSaveOption(),
            )

            pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
            pk.load()
            assert pk.model
            assert pk.meta
            assert isinstance(pk.model, DemoModelWithParams)

            # Verify parameters were added to the signature
            sig = pk.meta.signatures["predict"]
            self.assertEqual(len(sig.params), 3)

            # Verify parameter details
            param_names = [p.name for p in sig.params]
            self.assertIn("threshold", param_names)
            self.assertIn("max_iter", param_names)
            self.assertIn("name", param_names)

            # Verify types and defaults
            for param in sig.params:
                assert isinstance(param, model_signature.ParamSpec)
                if param.name == "threshold":
                    self.assertEqual(param.dtype, model_signature.DataType.DOUBLE)
                    self.assertEqual(param.default_value, 0.5)
                elif param.name == "max_iter":
                    self.assertEqual(param.dtype, model_signature.DataType.INT64)
                    self.assertEqual(param.default_value, 100)
                elif param.name == "name":
                    self.assertEqual(param.dtype, model_signature.DataType.STRING)
                    self.assertEqual(param.default_value, "default")

    def test_custom_model_partitioned_function_properties(self) -> None:
        """Test that @partitioned_api gets PARTITIONED=True and @inference_api gets PARTITIONED=False."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lm = MixedPartitionedDemoModel(custom_model.ModelContext())

            arr = np.array([[1, 2, 3], [4, 2, 5]])
            d = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
            s = {
                "predict_partitioned": model_signature.infer_signature(d, lm.predict_partitioned(d)),
                "predict_regular": model_signature.infer_signature(d, lm.predict_regular(d)),
                "predict_regular2": model_signature.infer_signature(d, lm.predict_regular2(d)),
                "predict_partitioned2": model_signature.infer_signature(d, lm.predict_partitioned2(d)),
            }
            model_metadata = model_packager.ModelPackager(os.path.join(tmpdir, "model1")).save(
                name="model1",
                model=lm,
                signatures=s,
                options=model_types.CustomModelSaveOption(),
            )

            assert model_metadata.function_properties == {
                "predict_partitioned": {model_meta_schema.FunctionProperties.PARTITIONED.value: True},
                "predict_regular": {model_meta_schema.FunctionProperties.PARTITIONED.value: False},
                "predict_regular2": {model_meta_schema.FunctionProperties.PARTITIONED.value: False},
                "predict_partitioned2": {model_meta_schema.FunctionProperties.PARTITIONED.value: True},
            }

    def test_custom_model_with_user_provided_signature_preserves_params(self) -> None:
        """Test that user-provided signatures with params are not overwritten."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lm = DemoModelWithParams(custom_model.ModelContext())

            # Create signature with user-provided params
            user_sig = model_signature.ModelSignature(
                inputs=[model_signature.FeatureSpec(dtype=model_signature.DataType.INT64, name="c1")],
                outputs=[model_signature.FeatureSpec(dtype=model_signature.DataType.DOUBLE, name="output")],
                params=[
                    model_signature.ParamSpec(
                        name="custom_param", dtype=model_signature.DataType.FLOAT, default_value=1.0
                    )
                ],
            )

            model_packager.ModelPackager(os.path.join(tmpdir, "model1")).save(
                name="model1",
                model=lm,
                signatures={"predict": user_sig},
                options=model_types.CustomModelSaveOption(),
            )

            pk = model_packager.ModelPackager(os.path.join(tmpdir, "model1"))
            pk.load()
            assert pk.meta

            # Verify user-provided params are preserved (not overwritten)
            sig = pk.meta.signatures["predict"]
            self.assertEqual(len(sig.params), 1)
            self.assertEqual(sig.params[0].name, "custom_param")

    def test_echo_model_object_signature(self) -> None:
        lm = EchoModel(custom_model.ModelContext())
        payload_rows = [{"route": "delivery"}, {"urgent": True, "score": 0.9}]
        d = pd.DataFrame({"payload": payload_rows})
        object_sig = model_signature.ModelSignature(
            inputs=[model_signature.FeatureSpec(name="payload", dtype=model_signature.DataType.OBJECT)],
            outputs=[model_signature.FeatureSpec(name="payload", dtype=model_signature.DataType.OBJECT)],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            model_packager.ModelPackager(os.path.join(tmpdir, "echo")).save(
                name="echo",
                model=lm,
                signatures={"predict": object_sig},
                metadata={"author": "halu", "version": "1"},
                options=model_types.CustomModelSaveOption(),
            )
            pk = model_packager.ModelPackager(os.path.join(tmpdir, "echo"))
            pk.load()
            assert pk.model
            assert pk.meta
            assert isinstance(pk.model, EchoModel)
            saved_sig = pk.meta.signatures["predict"]
            input_spec = saved_sig.inputs[0]
            output_spec = saved_sig.outputs[0]
            assert isinstance(input_spec, model_signature.FeatureSpec)
            assert isinstance(output_spec, model_signature.FeatureSpec)
            self.assertEqual(input_spec._dtype, model_signature.DataType.OBJECT)
            self.assertEqual(output_spec._dtype, model_signature.DataType.OBJECT)
            self.assertNotIsInstance(input_spec, model_signature.FeatureGroupSpec)
            res = pk.model.predict(d)
            self.assertEqual(res.iloc[0]["payload"], payload_rows[0])
            self.assertEqual(res.iloc[1]["payload"], payload_rows[1])

    def test_echo_model_array_object_signature(self) -> None:
        lm = EchoModel(custom_model.ModelContext())
        payload_rows = [[{"route": "delivery"}, {"urgent": True}], [{"score": 0.9}]]
        d = pd.DataFrame({"payload": payload_rows})
        array_object_sig = model_signature.ModelSignature(
            inputs=[model_signature.FeatureSpec(name="payload", dtype=model_signature.DataType.OBJECT, shape=(-1,))],
            outputs=[model_signature.FeatureSpec(name="payload", dtype=model_signature.DataType.OBJECT, shape=(-1,))],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            model_packager.ModelPackager(os.path.join(tmpdir, "echo")).save(
                name="echo",
                model=lm,
                signatures={"predict": array_object_sig},
                metadata={"author": "halu", "version": "1"},
                options=model_types.CustomModelSaveOption(),
            )
            pk = model_packager.ModelPackager(os.path.join(tmpdir, "echo"))
            pk.load()
            assert pk.model
            assert pk.meta
            assert isinstance(pk.model, EchoModel)
            saved_sig = pk.meta.signatures["predict"]
            input_spec = saved_sig.inputs[0]
            output_spec = saved_sig.outputs[0]
            assert isinstance(input_spec, model_signature.FeatureSpec)
            assert isinstance(output_spec, model_signature.FeatureSpec)
            self.assertEqual(input_spec._dtype, model_signature.DataType.OBJECT)
            self.assertEqual(input_spec._shape, (-1,))
            self.assertEqual(output_spec._shape, (-1,))
            res = pk.model.predict(d)
            self.assertEqual(res.iloc[0]["payload"], payload_rows[0])
            self.assertEqual(res.iloc[1]["payload"], payload_rows[1])


if __name__ == "__main__":
    absltest.main()
