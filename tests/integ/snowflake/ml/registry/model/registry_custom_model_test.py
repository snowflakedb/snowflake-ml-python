import asyncio
import json
import os
import tempfile

import numpy as np
import pandas as pd
from absl.testing import absltest

from snowflake.ml._internal import platform_capabilities
from snowflake.ml.model import custom_model, model_signature
from snowflake.snowpark._internal import utils as snowpark_utils
from tests.integ.snowflake.ml.registry.model import registry_model_test_base
from tests.integ.snowflake.ml.test_utils import dataframe_utils


class DemoModel(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"output": input["c1"]})


class DemoModelSingleOutputWithNulls(custom_model.CustomModel):
    """Single DOUBLE output column that contains NaN, to exercise the native (non-OBJECT) return path."""

    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        out = input["c1"].astype("float64").copy()
        out[out < 0] = np.nan
        return pd.DataFrame({"output": out})


class DemoModelSPQuote(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({'"output"': input['"c1"']})


class DemoModelArray(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"output": input.values.tolist()})


class DemoModelMultipleStructured(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input_df: pd.DataFrame) -> pd.DataFrame:
        result = []
        for _, row in input_df.iterrows():
            result.append(
                {
                    "simple_dict": row.to_dict(),
                    "nested_dict": {"level1": {"level2": row.to_dict()}},
                    "array_data": [row["a"], row["b"]],
                    "metadata_array": [{"key": "value"}, {"another": "dict"}],
                }
            )
        return pd.DataFrame(result)


class AsyncComposeModel(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)
        self.m1 = self.context["m1"]

    @custom_model.inference_api
    async def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        res1 = await self.context.model_ref("m1").predict.async_run(input)
        res_sum = res1["output"] + self.context.model_ref("m2").predict(input)["output"]
        return pd.DataFrame({"output": res_sum / 2})


class DemoModelWithArtifacts(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)
        with open(context.path("bias"), encoding="utf-8") as f:
            v = int(f.read())
        self.bias = v

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"output": (input["c1"] + self.bias) > 12})


class DemoModelWithManyArtifacts(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)
        with open(os.path.join(context.path("bias"), "bias1"), encoding="utf-8") as f:
            v1 = int(f.read())
        with open(os.path.join(context.path("bias"), "bias2"), encoding="utf-8") as f:
            v2 = int(f.read())
        with open(context.path("offset"), encoding="utf-8") as f:
            v3 = int(f.read())
        self.bias = v1 + v2 + v3

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"output": input["c1"] + self.bias})


class DemoModelWithPdSeriesOutPut(custom_model.CustomModel):
    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.Series:
        return input["c1"]


class EchoModel(custom_model.CustomModel):
    """Echoes an open OBJECT map so callers can keep caller-chosen keys."""

    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"payload": input["payload"]})


class DemoModelPassthrough(custom_model.CustomModel):
    """Returns both input columns as output, coerced to float."""

    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"out_a": input["a"].astype(float), "out_b": input["b"].astype(float)})


class ComplexInputModel(custom_model.CustomModel):
    """Accepts a mix of scalar types (int, float, string, bool), a categorical column, a list column, a
    timestamp, and bytes.

    Predict deterministically combines the value-bearing columns (including the categorical ``level``);
    name, timestamp and payload are accepted but not used in the computation (timestamps would round-trip
    through ISO formatting and bytes are serialized as null by design, so neither contributes a stable
    value to compare against).
    """

    def __init__(self, context: custom_model.ModelContext) -> None:
        super().__init__(context)

    @custom_model.inference_api
    def predict(self, input: pd.DataFrame) -> pd.DataFrame:
        tag_counts = input["tags"].apply(lambda v: len(v) if v is not None else 0)
        active_flag = input["active"].astype(int)
        level = input["level"].astype(int)
        output = input["count"].astype(int) + tag_counts + active_flag + input["price"].astype(int) + level
        return pd.DataFrame({"output": output})


class TestRegistryCustomModelInteg(registry_model_test_base.RegistryModelTestBase):
    def test_async_model_composition(self) -> None:
        async def _test(self: "TestRegistryCustomModelInteg") -> None:
            arr = np.random.randint(100, size=(10000, 3))
            pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
            clf = DemoModel(custom_model.ModelContext())
            model_context = custom_model.ModelContext(
                models={
                    "m1": clf,
                    "m2": clf,
                }
            )
            acm = AsyncComposeModel(model_context)
            self._test_registry_model(
                model=acm,
                sample_input_data=pd_df,
                prediction_assert_fns={
                    "predict": (
                        pd_df,
                        lambda res: pd.testing.assert_frame_equal(
                            res,
                            pd.DataFrame(arr[:, 0], columns=["output"], dtype=pd.Float64Dtype()),
                        ),
                    ),
                },
            )

        asyncio.run(_test(self))

    @registry_model_test_base.RegistryModelTestBase.sproc_test(test_owners_rights=False)
    def test_large_input(self) -> None:
        arr = np.random.randint(100, size=(1_000_000, 3))
        pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
        clf = DemoModel(custom_model.ModelContext())
        self._test_registry_model(
            model=clf,
            sample_input_data=pd_df,
            prediction_assert_fns={
                "predict": (
                    pd_df,
                    lambda res: pd.testing.assert_frame_equal(
                        res,
                        pd.DataFrame(arr[:, 0], columns=["output"], dtype=pd.Int64Dtype()),
                        check_dtype=False,
                    ),
                ),
            },
            options={"embed_local_ml_library": True},
        )

    def test_custom_demo_model_sp(self) -> None:
        lm = DemoModel(custom_model.ModelContext())
        arr = [[1, 2, 3], [4, 2, 5]]
        sp_df = self.session.create_dataframe(arr, schema=['"c1"', '"c2"', '"c3"'])
        y_df_expected = pd.DataFrame([[1, 2, 3, 1], [4, 2, 5, 4]], columns=["c1", "c2", "c3", "output"])
        self._test_registry_model(
            model=lm,
            sample_input_data=sp_df,
            prediction_assert_fns={
                "predict": (sp_df, lambda res: dataframe_utils.check_sp_df_res(res, y_df_expected, check_dtype=False))
            },
        )

    def test_custom_single_output_native_type_with_nulls(self) -> None:
        # A single native (DOUBLE) output whose column contains NaN. The generated UDF returns the column
        # directly instead of a packed OBJECT, and `replace({pd.NA: None, np.nan: None})` upcasts the pandas
        # dtype to `object`, so this checks that NULLs still round-trip through the native return path.
        lm = DemoModelSingleOutputWithNulls(custom_model.ModelContext())
        pd_df = pd.DataFrame([[1.0, 2.0, 3.0], [-1.0, 2.0, 5.0], [7.0, 2.0, 5.0]], columns=["c1", "c2", "c3"])
        expected_values = [1.0, None, 7.0]

        def _assert_nulls_round_trip(res: pd.DataFrame) -> None:
            # Locate the output column without assuming the server's identifier casing.
            output_cols = [col for col in res.columns if str(col).strip('"').upper() == "OUTPUT"]
            assert len(output_cols) == 1, f"expected exactly one output column, got {list(res.columns)}"
            actual = list(res[output_cols[0]])
            assert len(actual) == len(expected_values), f"row count mismatch: {actual}"
            for actual_value, expected_value in zip(actual, expected_values):
                if expected_value is None:
                    assert actual_value is None or pd.isna(
                        actual_value
                    ), f"expected NULL for the NaN row, got {actual_value!r}"
                else:
                    assert actual_value == expected_value, f"expected {expected_value}, got {actual_value!r}"

        with platform_capabilities.PlatformCapabilities.mock_features(
            {platform_capabilities.ENABLE_SINGLE_OUTPUT_NATIVE_TYPE: True}
        ):
            self._test_registry_model(
                model=lm,
                sample_input_data=pd_df,
                prediction_assert_fns={"predict": (pd_df, _assert_nulls_round_trip)},
                is_object_output_assert={"predict": False},
            )

    def test_custom_demo_model_sp_one_query(self) -> None:
        lm = DemoModel(custom_model.ModelContext())
        arr = [[1, 2, 3], [4, 2, 5]]
        sp_df = self.session.create_dataframe(arr, schema=['"c1"', '"c2"', '"c3"'])
        table_name = snowpark_utils.random_name_for_temp_object(snowpark_utils.TempObjectType.TABLE)
        sp_df.write.save_as_table(table_name, mode="errorifexists", table_type="temporary")
        sp_df_2 = self.session.table(table_name)
        assert len(sp_df_2.queries["queries"]) == 1, sp_df_2.queries
        assert len(sp_df_2.queries["post_actions"]) == 0, sp_df_2.queries
        y_df_expected = pd.DataFrame([[1, 2, 3, 1], [4, 2, 5, 4]], columns=["c1", "c2", "c3", "output"])
        self._test_registry_model(
            model=lm,
            sample_input_data=sp_df_2,
            prediction_assert_fns={
                "predict": (sp_df_2, lambda res: dataframe_utils.check_sp_df_res(res, y_df_expected, check_dtype=False))
            },
        )

    def test_custom_demo_model_none(self) -> None:
        lm = DemoModel(custom_model.ModelContext())
        arr = [[1, 2, 3], [None, 2, 5]]
        pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
        self._test_registry_model(
            model=lm,
            sample_input_data=pd_df,
            prediction_assert_fns={
                "predict": (
                    pd_df,
                    lambda res: pd.testing.assert_frame_equal(
                        res,
                        pd.DataFrame([1, None], columns=["output"], dtype=pd.Int64Dtype()),
                        check_dtype=False,
                    ),
                )
            },
        )

    def test_custom_demo_model_none_multi_block(self) -> None:
        lm = DemoModel(custom_model.ModelContext())
        arr = [[1, 2]] * 5000 + [[None, 2]] * 5000
        pd_df = pd.DataFrame(arr, columns=["c1", "c2"])
        self._test_registry_model(
            model=lm,
            sample_input_data=pd_df,
            prediction_assert_fns={
                "predict": (
                    pd_df,
                    lambda res: pd.testing.assert_frame_equal(
                        res,
                        pd.DataFrame([1] * 5000 + [None] * 5000, columns=["output"], dtype=pd.Float64Dtype()),
                    ),
                )
            },
        )

    def test_custom_demo_model_none_sp(self) -> None:
        lm = DemoModel(custom_model.ModelContext())
        arr = [[1, 2, 3], [None, 2, 5]]
        sp_df = self.session.create_dataframe(arr, schema=['"c1"', '"c2"', '"c3"'])
        y_df_expected = pd.DataFrame([[1, 2, 3, 1], [None, 2, 5, None]], columns=["c1", "c2", "c3", "output"])
        self._test_registry_model(
            model=lm,
            sample_input_data=sp_df,
            prediction_assert_fns={
                "predict": (sp_df, lambda res: dataframe_utils.check_sp_df_res(res, y_df_expected, check_dtype=False))
            },
        )

    def test_custom_demo_model_none_sp_mix1(self) -> None:
        lm = DemoModel(custom_model.ModelContext())
        arr = [[1, 2, 3], [None, 2, 5]]
        pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
        sp_df = self.session.create_dataframe(arr, schema=['"c1"', '"c2"', '"c3"'])
        y_df_expected = pd.DataFrame([[1, 2, 3, 1], [None, 2, 5, None]], columns=["c1", "c2", "c3", "output"])
        self._test_registry_model(
            model=lm,
            sample_input_data=pd_df,
            prediction_assert_fns={
                "predict": (sp_df, lambda res: dataframe_utils.check_sp_df_res(res, y_df_expected, check_dtype=False))
            },
        )

    def test_custom_demo_model_none_sp_mix2(self) -> None:
        lm = DemoModel(custom_model.ModelContext())
        arr = [[1, 2, 3], [None, 2, 5]]
        pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
        sp_df = self.session.create_dataframe(arr, schema=['"c1"', '"c2"', '"c3"'])
        self._test_registry_model(
            model=lm,
            sample_input_data=sp_df,
            prediction_assert_fns={
                "predict": (
                    pd_df,
                    lambda res: pd.testing.assert_frame_equal(
                        res,
                        pd.DataFrame([1, None], columns=["output"], dtype=pd.Int64Dtype()),
                        check_dtype=False,
                    ),
                )
            },
        )

    def test_custom_demo_model_sp_quote(self) -> None:
        lm = DemoModelSPQuote(custom_model.ModelContext())
        arr = [[1, 2, 3], [4, 2, 5]]
        sp_df = self.session.create_dataframe(arr, schema=['"""c1"""', '"""c2"""', '"""c3"""'])
        pd_df = pd.DataFrame(arr, columns=['"c1"', '"c2"', '"c3"'])
        self._test_registry_model(
            model=lm,
            sample_input_data=sp_df,
            prediction_assert_fns={
                "predict": (
                    pd_df,
                    lambda res: pd.testing.assert_frame_equal(
                        res,
                        pd.DataFrame([1, 4], columns=['"output"'], dtype=pd.Int8Dtype()),
                    ),
                )
            },
        )

    def test_custom_demo_model_sp_mix_1(self) -> None:
        lm = DemoModel(custom_model.ModelContext())
        arr = [[1, 2, 3], [4, 2, 5]]
        pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
        sp_df = self.session.create_dataframe(arr, schema=['"c1"', '"c2"', '"c3"'])
        y_df_expected = pd.concat([pd_df, pd_df[["c1"]].rename(columns={"c1": "output"})], axis=1)
        self._test_registry_model(
            model=lm,
            sample_input_data=pd_df,
            prediction_assert_fns={
                "predict": (
                    sp_df,
                    lambda res: dataframe_utils.check_sp_df_res(res, y_df_expected, check_dtype=False),
                )
            },
        )

    def test_custom_demo_model_sp_mix_2(self) -> None:
        lm = DemoModel(custom_model.ModelContext())
        arr = [[1, 2, 3], [4, 2, 5]]
        pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
        sp_df = self.session.create_dataframe(arr, schema=['"c1"', '"c2"', '"c3"'])
        self._test_registry_model(
            model=lm,
            sample_input_data=sp_df,
            prediction_assert_fns={
                "predict": (
                    pd_df,
                    lambda res: pd.testing.assert_frame_equal(
                        res,
                        pd.DataFrame([1, 4], columns=["output"], dtype=pd.Int8Dtype()),
                    ),
                )
            },
        )

    def test_custom_demo_model_array(self) -> None:
        lm = DemoModelArray(custom_model.ModelContext())
        arr = np.array([[1, 2, 3], [4, 2, 5]])
        pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
        self._test_registry_model(
            model=lm,
            sample_input_data=pd_df,
            prediction_assert_fns={
                "predict": (
                    pd_df,
                    lambda res: pd.testing.assert_frame_equal(
                        res,
                        pd.DataFrame(data={"output": [[1, 2, 3], [4, 2, 5]]}),
                    ),
                )
            },
        )

    def test_custom_demo_model_structured(self) -> None:
        lm = DemoModelMultipleStructured(custom_model.ModelContext())
        input_data = [
            {"a": 1, "b": 2.8, "c": "a string", "d": [1, 2, 3]},
            {"a": 4, "b": 5.3, "c": "another string", "d": [4, 5, 6]},
        ]
        pd_df = pd.DataFrame(input_data)

        def _validate(res: pd.DataFrame) -> None:
            for _, row in res.iterrows():
                row_dict = row.to_dict()
                self.assertIn("simple_dict", row_dict)
                self.assertIn("nested_dict", row_dict)
                self.assertIn("array_data", row_dict)
                self.assertIn("metadata_array", row_dict)
                self.assertIn("a", row_dict["simple_dict"])
                self.assertIn("b", row_dict["simple_dict"])
                self.assertIn("c", row_dict["simple_dict"])
                self.assertIn("level1", row_dict["nested_dict"])
                self.assertIn("level2", row_dict["nested_dict"]["level1"])
                self.assertIn("a", row_dict["nested_dict"]["level1"]["level2"])
                self.assertIn("b", row_dict["nested_dict"]["level1"]["level2"])
                self.assertIn("c", row_dict["nested_dict"]["level1"]["level2"])
                self.assertIsInstance(row_dict["array_data"], list)
                self.assertIsInstance(row_dict["metadata_array"], list)
                self.assertIsInstance(row_dict["metadata_array"][0], dict)
                self.assertIsInstance(row_dict["metadata_array"][1], dict)
                self.assertIn("key", row_dict["metadata_array"][0])
                self.assertIn("another", row_dict["metadata_array"][1])

        self._test_registry_model(
            model=lm,
            sample_input_data=pd_df,
            prediction_assert_fns={
                "predict": (
                    pd_df,
                    _validate,
                )
            },
        )

    def test_custom_echo_model_object(self) -> None:
        lm = EchoModel(custom_model.ModelContext())
        pd_df = pd.DataFrame(
            {
                "payload": [
                    {"route": "delivery", "confidence": 0.94},
                    {"urgent": True},
                ]
            }
        )
        object_sig = model_signature.ModelSignature(
            inputs=[model_signature.FeatureSpec(name="payload", dtype=model_signature.DataType.OBJECT)],
            outputs=[model_signature.FeatureSpec(name="payload", dtype=model_signature.DataType.OBJECT)],
        )

        def _validate(res: pd.DataFrame) -> None:
            self.assertEqual(res.iloc[0]["payload"], {"route": "delivery", "confidence": 0.94})
            self.assertEqual(res.iloc[1]["payload"], {"urgent": True})

        self._test_registry_model(
            model=lm,
            sample_input_data=pd_df,
            signatures={"predict": object_sig},
            prediction_assert_fns={
                "predict": (
                    pd_df,
                    _validate,
                )
            },
            is_object_output_assert={"predict": True},
        )

    def test_custom_echo_model_array_object(self) -> None:
        lm = EchoModel(custom_model.ModelContext())
        pd_df = pd.DataFrame(
            {
                "payload": [
                    [{"route": "delivery", "confidence": 0.94}, {"urgent": True}],
                    [{"score": 0.9}],
                ]
            }
        )
        array_object_sig = model_signature.ModelSignature(
            inputs=[model_signature.FeatureSpec(name="payload", dtype=model_signature.DataType.OBJECT, shape=(-1,))],
            outputs=[model_signature.FeatureSpec(name="payload", dtype=model_signature.DataType.OBJECT, shape=(-1,))],
        )

        def _validate(res: pd.DataFrame) -> None:
            self.assertEqual(
                res.iloc[0]["payload"],
                [{"route": "delivery", "confidence": 0.94}, {"urgent": True}],
            )
            self.assertEqual(res.iloc[1]["payload"], [{"score": 0.9}])

        self._test_registry_model(
            model=lm,
            sample_input_data=pd_df,
            signatures={"predict": array_object_sig},
            prediction_assert_fns={
                "predict": (
                    pd_df,
                    _validate,
                )
            },
        )

    @absltest.skip("Skip until we support pd.Series as output")
    def test_custom_demo_model_pd_series(self) -> None:
        lm = DemoModelWithPdSeriesOutPut(custom_model.ModelContext())
        arr = np.array([[1, 2, 3], [4, 2, 5]])
        pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
        self._test_registry_model(
            model=lm,
            sample_input_data=pd_df,
            prediction_assert_fns={
                "predict": (
                    pd_df,
                    lambda res: pd.testing.assert_series_equal(
                        res["output"],
                        pd.Series([1, 4], name="output"),
                    ),
                )
            },
        )

    def test_custom_demo_model_str_sp_none(self) -> None:
        lm = DemoModel(custom_model.ModelContext())
        pd_df = pd.DataFrame([[None, "Civia", "Echo"], ["Artia", "Doris", "Rosalyn"]], columns=["c1", "c2", "c3"])
        sp_df = self.session.create_dataframe(pd_df)
        y_df_expected = pd.DataFrame(
            [[None, "Civia", "Echo", None], ["Artia", "Doris", "Rosalyn", "Artia"]],
            columns=["c1", "c2", "c3", "output"],
        )
        self._test_registry_model(
            model=lm,
            sample_input_data=sp_df,
            prediction_assert_fns={
                "predict": (
                    sp_df,
                    lambda res: dataframe_utils.check_sp_df_res(res, y_df_expected, check_dtype=False),
                )
            },
        )

    def test_custom_demo_model_array_sp(self) -> None:
        lm = DemoModelArray(custom_model.ModelContext())
        arr = np.array([[1, 2, 3], [4, 2, 5]])
        pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
        sp_df = self.session.create_dataframe(pd_df)
        y_df_expected = pd.concat([pd_df, pd.DataFrame(data={"output": [[1, 2, 3], [4, 2, 5]]})], axis=1)
        self._test_registry_model(
            model=lm,
            sample_input_data=sp_df,
            prediction_assert_fns={
                "predict": (
                    sp_df,
                    lambda res: dataframe_utils.check_sp_df_res(res, y_df_expected, check_dtype=False),
                )
            },
        )

    def test_custom_demo_model_str_sp(self) -> None:
        lm = DemoModel(custom_model.ModelContext())
        pd_df = pd.DataFrame([["Yogiri", "Civia", "Echo"], ["Artia", "Doris", "Rosalyn"]], columns=["c1", "c2", "c3"])
        sp_df = self.session.create_dataframe(pd_df)
        y_df_expected = pd.concat([pd_df, pd.DataFrame(data={"output": ["Yogiri", "Artia"]})], axis=1)
        self._test_registry_model(
            model=lm,
            sample_input_data=sp_df,
            prediction_assert_fns={
                "predict": (
                    sp_df,
                    lambda res: dataframe_utils.check_sp_df_res(res, y_df_expected),
                )
            },
        )

    def test_custom_demo_model_array_str(self) -> None:
        lm = DemoModelArray(custom_model.ModelContext())
        pd_df = pd.DataFrame([["Yogiri", "Civia", "Echo"], ["Artia", "Doris", "Rosalyn"]], columns=["c1", "c2", "c3"])
        self._test_registry_model(
            model=lm,
            sample_input_data=pd_df,
            prediction_assert_fns={
                "predict": (
                    pd_df,
                    lambda res: pd.testing.assert_frame_equal(
                        res,
                        pd.DataFrame(data={"output": [["Yogiri", "Civia", "Echo"], ["Artia", "Doris", "Rosalyn"]]}),
                    ),
                )
            },
        )

    def test_custom_model_with_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "bias"), "w", encoding="utf-8") as f:
                f.write("10")
            lm = DemoModelWithArtifacts(
                custom_model.ModelContext(models={}, artifacts={"bias": os.path.join(tmpdir, "bias")})
            )
            arr = np.array([[1, 2, 3], [4, 2, 5]])
            pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
            self._test_registry_model(
                model=lm,
                sample_input_data=pd_df,
                prediction_assert_fns={
                    "predict": (
                        pd_df,
                        lambda res: pd.testing.assert_frame_equal(
                            res,
                            pd.DataFrame([False, True], columns=["output"], dtype=pd.BooleanDtype()),
                        ),
                    )
                },
            )

    def test_custom_model_with_directory_and_file_artifacts(self) -> None:
        # A directory artifact and a file artifact: each is recorded in the spec with its path and type.
        with tempfile.TemporaryDirectory() as tmpdir:
            os.mkdir(os.path.join(tmpdir, "bias"))
            with open(os.path.join(tmpdir, "bias", "bias1"), "w", encoding="utf-8") as f:
                f.write("25")
            with open(os.path.join(tmpdir, "bias", "bias2"), "w", encoding="utf-8") as f:
                f.write("68")
            with open(os.path.join(tmpdir, "offset"), "w", encoding="utf-8") as f:
                f.write("1")
            lm = DemoModelWithManyArtifacts(
                custom_model.ModelContext(
                    models={},
                    artifacts={"bias": os.path.join(tmpdir, "bias"), "offset": os.path.join(tmpdir, "offset")},
                )
            )
            pd_df = pd.DataFrame(np.array([[1, 2, 3], [4, 2, 5]]), columns=["c1", "c2", "c3"])
            self._test_registry_model(
                model=lm,
                sample_input_data=pd_df,
                prediction_assert_fns={
                    "predict": (
                        pd_df,
                        lambda res: np.testing.assert_allclose(res["output"].to_numpy(dtype=float), [95, 98]),
                    )
                },
            )

    def test_custom_model_with_model_ref(self) -> None:
        class DemoModelWithXGB(custom_model.CustomModel):
            def __init__(self, context: custom_model.ModelContext) -> None:
                super().__init__(context)

            @custom_model.inference_api
            def predict(self, input: pd.DataFrame) -> pd.DataFrame:
                return pd.DataFrame(self.context["bias"].predict(input), columns=["output"])

        from sklearn.datasets import load_breast_cancer
        from sklearn.model_selection import train_test_split
        from xgboost import XGBClassifier

        data = load_breast_cancer()
        X = data.data
        y = data.target

        # Split into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Initialize the classifier
        model = XGBClassifier(
            objective="binary:logistic",  # For binary classification
            eval_metric="logloss",  # Evaluation metric
            use_label_encoder=False,  # Disable the use of label encoder to avoid warnings
            random_state=42,  # For reproducibility
            n_jobs=1,
        )

        # Train the model
        model.fit(X_train, y_train)

        output = pd.DataFrame(model.predict(X_test), columns=["output"])

        lm = DemoModelWithXGB(custom_model.ModelContext(bias=model))

        self._test_registry_model(
            model=lm,
            sample_input_data=X_test,
            prediction_assert_fns={
                "predict": (
                    X_test,
                    lambda res: pd.testing.assert_frame_equal(
                        res,
                        output,
                        check_dtype=False,
                    ),
                )
            },
        )

    def test_custom_model_with_kwargs(self) -> None:
        class DemoModelWithKwargs(custom_model.CustomModel):
            def __init__(self, context: custom_model.ModelContext) -> None:
                super().__init__(context)
                with open(context["bias"], encoding="utf-8") as f:
                    v = int(f.read())
                self.bias = v

            @custom_model.inference_api
            def predict(self, input: pd.DataFrame) -> pd.DataFrame:
                return pd.DataFrame({"output": (input["c1"] + self.bias) > 12})

        with tempfile.TemporaryDirectory() as tmpdir:
            bias_path = os.path.join(tmpdir, "bias")
            with open(bias_path, "w", encoding="utf-8") as f:
                f.write("10")
            lm = DemoModelWithKwargs(custom_model.ModelContext(bias=bias_path))
            arr = np.array([[1, 2, 3], [4, 2, 5]])
            pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
            self._test_registry_model(
                model=lm,
                sample_input_data=pd_df,
                prediction_assert_fns={
                    "predict": (
                        pd_df,
                        lambda res: pd.testing.assert_frame_equal(
                            res,
                            pd.DataFrame([False, True], columns=["output"]),
                            check_dtype=False,
                        ),
                    )
                },
            )

    def test_custom_model_bool_sp(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "bias"), "w", encoding="utf-8") as f:
                f.write("10")
            lm = DemoModelWithArtifacts(
                custom_model.ModelContext(models={}, artifacts={"bias": os.path.join(tmpdir, "bias")})
            )
            arr = np.array([[1, 2, 3], [4, 2, 5]])
            pd_df = pd.DataFrame(arr, columns=["c1", "c2", "c3"])
            sp_df = self.session.create_dataframe(pd_df)
            y_df_expected = pd.concat([pd_df, pd.DataFrame([False, True], columns=["output"])], axis=1)
            self._test_registry_model(
                model=lm,
                sample_input_data=sp_df,
                prediction_assert_fns={
                    "predict": (
                        sp_df,
                        lambda res: dataframe_utils.check_sp_df_res(res, y_df_expected, check_dtype=False),
                    )
                },
            )

    def test_table_function_with_inference_api(self) -> None:
        """Test @inference_api with TABLE_FUNCTION: verifies output column names and is_partitioned=False."""

        class RowOrderModel(custom_model.CustomModel):
            @custom_model.inference_api
            def predict(self, X: pd.DataFrame) -> pd.DataFrame:
                return pd.DataFrame(
                    {
                        "ascending": list(range(len(X))),
                        "output": X["feature_0"],
                    }
                )

        input_df = pd.DataFrame({"feature_0": [1]})
        model = RowOrderModel(custom_model.ModelContext())
        expected_output_df = model.predict(input_df)
        self._test_registry_model(
            model=RowOrderModel(custom_model.ModelContext()),
            sample_input_data=input_df,
            prediction_assert_fns={
                "predict": (
                    input_df,
                    lambda res: pd.testing.assert_index_equal(res.columns, expected_output_df.columns),
                ),
            },
            options={"function_type": "TABLE_FUNCTION"},
            is_partitioned_assert={"predict": False},
        )

    def test_nan_position_consistent_signature_inference(self) -> None:
        """Signature inferred from sample_input_data with NaN must be DOUBLE for float64 columns
        and BOOL for boolean columns with None, regardless of NaN/None position. The logged model
        must accept pure int64, pure double, mixed int/double, and float-with-NaN inputs at
        prediction time."""
        from snowflake.ml.model import model_signature as ms

        rng = np.random.default_rng(42)
        n_rows = 100
        n_nan_rows = 5

        int_vals_a = rng.integers(20, 80, size=n_rows).tolist()
        int_vals_b = rng.integers(1, 10, size=n_rows).tolist()
        bool_vals = [rng.choice([True, False]) for _ in range(n_rows)]
        nan_vals: list[float] = [np.nan] * n_nan_rows
        none_vals: list[None] = [None] * n_nan_rows

        # Verify boolean columns with None infer as BOOL regardless of None position
        bool_nans_back = pd.DataFrame({"flag": bool_vals + none_vals})
        bool_nans_front = pd.DataFrame({"flag": none_vals + bool_vals})

        sig_bool_back = ms.infer_signature(bool_nans_back, bool_nans_front)
        sig_bool_front = ms.infer_signature(bool_nans_front, bool_nans_back)
        for spec in list(sig_bool_back.inputs) + list(sig_bool_front.inputs):
            self.assertEqual(
                spec._dtype,
                ms.DataType.BOOL,
                f"Expected BOOL for column {spec.name}, got {spec._dtype}",
            )

        # Verify float64 columns with NaN infer as DOUBLE regardless of NaN position
        sample_nans_back = pd.DataFrame({"a": int_vals_a + nan_vals, "b": nan_vals + int_vals_b})
        sample_nans_front = pd.DataFrame({"a": nan_vals + int_vals_a, "b": int_vals_b + nan_vals})

        sig_back = ms.infer_signature(sample_nans_back, sample_nans_front)
        sig_front = ms.infer_signature(sample_nans_front, sample_nans_back)
        for spec in list(sig_back.inputs) + list(sig_front.inputs):
            self.assertEqual(
                spec._dtype,
                ms.DataType.DOUBLE,
                f"Expected DOUBLE for column {spec.name}, got {spec._dtype}",
            )

        lm = DemoModelPassthrough(custom_model.ModelContext())
        name = f"model_{self._run_id}_nan_pos"
        mv = self.registry.log_model(
            model=lm,
            model_name=name,
            sample_input_data=sample_nans_back,
            options={"embed_local_ml_library": True},
        )

        def _check(res: pd.DataFrame, expected_input: pd.DataFrame) -> None:
            pd.testing.assert_frame_equal(
                res,
                pd.DataFrame(
                    {
                        "out_a": expected_input["a"].astype(float),
                        "out_b": expected_input["b"].astype(float),
                    },
                ),
                check_dtype=False,
            )

        input_pure_int = pd.DataFrame(
            {
                "a": rng.integers(20, 80, size=5).tolist(),
                "b": rng.integers(1, 10, size=5).tolist(),
            }
        )
        _check(mv.run(input_pure_int, function_name="predict"), input_pure_int)

        input_pure_double = pd.DataFrame(
            {
                "a": (rng.random(5) * 100).tolist(),
                "b": (rng.random(5) * 10).tolist(),
            }
        )
        _check(mv.run(input_pure_double, function_name="predict"), input_pure_double)

        input_int_and_double = pd.DataFrame(
            {
                "a": rng.integers(20, 80, size=5).tolist() + [np.nan] * 5 + (rng.random(5) * 10).tolist(),
                "b": (rng.random(5) * 10).tolist() + [np.nan] * 5 + rng.integers(20, 80, size=5).tolist(),
            }
        )
        _check(mv.run(input_int_and_double, function_name="predict"), input_int_and_double)

        input_with_nans = pd.DataFrame(
            {
                "a": [1.0, 2.0, np.nan, 4.0, 5.0],
                "b": [np.nan, 2.0, 3.0, 4.0, 5.0],
            }
        )
        _check(mv.run(input_with_nans, function_name="predict"), input_with_nans)

        input_with_only_nans = pd.DataFrame(
            {
                "a": [np.nan, np.nan, None, None, np.nan],
                "b": [np.nan, np.nan, np.nan, np.nan, None],
            }
        )
        _check(mv.run(input_with_only_nans, function_name="predict"), input_with_only_nans)

    def _list_model_version_stage_files(self, fully_qualified_model_name: str, version_name: str) -> list[str]:
        rows = self.session.sql(f"LIST 'snow://model/{fully_qualified_model_name}/versions/{version_name}/'").collect()
        return [row["name"] for row in rows]

    def test_capture_sample_input_data(self) -> None:
        """The sample input data is persisted as a separate fileon the model stage and the
        server-side inference template function returns templates populated from the captured row."""
        lm = DemoModel(custom_model.ModelContext())
        sample_df = pd.DataFrame([[1, 2, 3], [4, 2, 5]], columns=["c1", "c2", "c3"])

        name = f"model_test_capture_sample_input_data_{self._run_id}".upper()
        version = f"ver_{self._run_id}"

        mv = self.registry.log_model(
            model=lm,
            model_name=name,
            version_name=version,
            sample_input_data=sample_df,
            options={"embed_local_ml_library": True},
        )

        stage_files = self._list_model_version_stage_files(mv.fully_qualified_model_name, mv.version_name)
        self.assertTrue(
            any(f.endswith("sample_input_data.json") for f in stage_files),
            f"Expected 'sample_input_data.json' on stage; found: {stage_files}",
        )

        self.session.sql("ALTER SESSION SET ALLOW_CALLING_MODEL_SERVING_FUNCTIONS_OUTSIDE_UI = TRUE").collect()
        try:
            result = self.session.sql(
                f"SELECT SYSTEM$GENERATE_MODEL_INFERENCE_TEMPLATE("
                f"'{mv.fully_qualified_model_name}', '{mv.version_name}')"
            ).collect()
        finally:
            self.session.sql("ALTER SESSION UNSET ALLOW_CALLING_MODEL_SERVING_FUNCTIONS_OUTSIDE_UI").collect()

        response = json.loads(result[0][0])

        expected_sql = (
            "WITH input_data AS (\n"
            "    SELECT\n"
            "        1::BIGINT AS c1,\n"
            "        2::BIGINT AS c2,\n"
            "        3::BIGINT AS c3\n"
            ")\n"
            "SELECT\n"
            "    *,\n"
            "    MODEL(\n"
            f"        {mv.fully_qualified_model_name},\n"
            f"        {mv.version_name}\n"
            "    )!predict(\n"
            "        c1,\n"
            "        c2,\n"
            "        c3\n"
            "    )\n"
            "FROM\n"
            "    input_data;"
        )
        self.assertEqual(expected_sql, response["SQL"]["predict"]["template"].strip())

        expected_python = (
            "import pandas as pd\n"
            "from snowflake.ml.registry import Registry\n"
            "\n"
            "reg = Registry(session=session)\n"
            f'mv = reg.get_model("{mv.fully_qualified_model_name}").version("{mv.version_name}")\n'
            "\n"
            "output_df = mv.run(\n"
            "    pd.DataFrame.from_records([{\n"
            '        "c1": 1,\n'
            '        "c2": 2,\n'
            '        "c3": 3\n'
            "    }]),\n"
            '    function_name="predict"\n'
            ")"
        )
        self.assertEqual(expected_python, response["PYTHON"]["predict"]["template"].strip())

        captured_row = sample_df.head(1).reset_index(drop=True)
        sql_rows = self.session.sql(response["SQL"]["predict"]["template"]).collect()
        self.assertEqual(len(sql_rows), 1)
        sql_prediction_object = list(sql_rows[0].as_dict().values())[-1]
        if isinstance(sql_prediction_object, str):
            sql_prediction_object = json.loads(sql_prediction_object)
        run_result_df = mv.run(captured_row, function_name="predict")
        self.assertEqual(int(sql_prediction_object["output"]), int(run_result_df.iloc[0]["output"]))

    def test_capture_sample_input_data_complex_types(self) -> None:
        """Capture path runs end-to-end for a model spanning scalars, categorical, list, timestamp, and bytes."""
        lm = ComplexInputModel(custom_model.ModelContext())
        sample_df = pd.DataFrame(
            {
                "count": [5, 3],
                "price": [9.99, 19.99],
                "name": ["alpha", "beta"],
                "active": [True, False],
                "level": pd.Categorical([2, 1]),
                "tags": [["red", "blue"], ["green"]],
                "created_at": pd.to_datetime(["2026-01-15 10:30:00", "2026-02-20 14:00:00"]),
                "payload": [b"\x00\x01", b"\x02"],
            }
        )

        name = f"model_test_capture_sample_input_data_complex_{self._run_id}".upper()
        version = f"ver_{self._run_id}"

        mv = self.registry.log_model(
            model=lm,
            model_name=name,
            version_name=version,
            sample_input_data=sample_df,
            options={"embed_local_ml_library": True},
        )

        stage_files = self._list_model_version_stage_files(mv.fully_qualified_model_name, mv.version_name)
        self.assertTrue(
            any(f.endswith("sample_input_data.json") for f in stage_files),
            f"Expected 'sample_input_data.json' on stage; found: {stage_files}",
        )

        self.session.sql("ALTER SESSION SET ALLOW_CALLING_MODEL_SERVING_FUNCTIONS_OUTSIDE_UI = TRUE").collect()
        try:
            result = self.session.sql(
                f"SELECT SYSTEM$GENERATE_MODEL_INFERENCE_TEMPLATE("
                f"'{mv.fully_qualified_model_name}', '{mv.version_name}')"
            ).collect()
        finally:
            self.session.sql("ALTER SESSION UNSET ALLOW_CALLING_MODEL_SERVING_FUNCTIONS_OUTSIDE_UI").collect()
        response = json.loads(result[0][0])

        captured_row = sample_df.head(1).reset_index(drop=True)
        sql_rows = self.session.sql(response["SQL"]["predict"]["template"]).collect()
        self.assertEqual(len(sql_rows), 1)
        sql_prediction_object = list(sql_rows[0].as_dict().values())[-1]
        if isinstance(sql_prediction_object, str):
            sql_prediction_object = json.loads(sql_prediction_object)
        run_result_df = mv.run(captured_row, function_name="predict")
        self.assertEqual(int(sql_prediction_object["output"]), int(run_result_df.iloc[0]["output"]))

    def test_capture_sample_input_data_opt_out(self) -> None:
        """Opt-out path: the sample input file is not persisted when
        capture_sample_input_data is explicitly disabled."""
        lm = DemoModel(custom_model.ModelContext())
        sample_df = pd.DataFrame([[1, 2, 3], [4, 2, 5]], columns=["c1", "c2", "c3"])

        name = f"model_test_capture_sample_input_data_opt_out_{self._run_id}".upper()
        version = f"ver_{self._run_id}"

        mv = self.registry.log_model(
            model=lm,
            model_name=name,
            version_name=version,
            sample_input_data=sample_df,
            options={"embed_local_ml_library": True, "capture_sample_input_data": False},
        )

        stage_files = self._list_model_version_stage_files(mv.fully_qualified_model_name, mv.version_name)
        self.assertFalse(
            any(f.endswith("sample_input_data.json") for f in stage_files),
            f"Did not expect 'sample_input_data.json' on stage; found: {stage_files}",
        )


if __name__ == "__main__":
    absltest.main()
