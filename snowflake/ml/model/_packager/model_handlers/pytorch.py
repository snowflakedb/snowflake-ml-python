import os
import sys
from typing import TYPE_CHECKING, Any, Callable, cast, final

import cloudpickle
import pandas as pd
from typing_extensions import TypeGuard, Unpack

from snowflake.ml._internal import type_utils
from snowflake.ml.model import custom_model, model_signature, type_hints as model_types
from snowflake.ml.model._packager.model_env import model_env
from snowflake.ml.model._packager.model_handlers import _base, _utils as handlers_utils
from snowflake.ml.model._packager.model_handlers_migrator import (
    base_migrator,
    pytorch_migrator_2023_12_01,
)
from snowflake.ml.model._packager.model_meta import (
    model_blob_meta,
    model_meta as model_meta_api,
    model_meta_schema,
)
from snowflake.ml.model._signatures import (
    pytorch_handler,
    utils as model_signature_utils,
)

if TYPE_CHECKING:
    import torch


@final
class PyTorchHandler(_base.BaseModelHandler["torch.nn.Module"]):
    """Handler for PyTorch based model.

    Currently torch.nn.Module based classes are supported.
    """

    HANDLER_TYPE = "pytorch"
    HANDLER_VERSION = "2025-03-01"
    _MIN_SNOWPARK_ML_VERSION = "1.8.0"
    _HANDLER_MIGRATOR_PLANS: dict[str, type[base_migrator.BaseModelHandlerMigrator]] = {
        "2023-12-01": pytorch_migrator_2023_12_01.PyTorchHandlerMigrator20231201
    }

    MODEL_BLOB_FILE_OR_DIR = "model.pt"
    DEFAULT_TARGET_METHODS = ["forward"]

    @classmethod
    def can_handle(
        cls,
        model: model_types.SupportedModelType,
    ) -> TypeGuard["torch.nn.Module"]:
        return (
            type_utils.LazyType("torch.nn.Module").isinstance(model)
            and not type_utils.LazyType("torch.jit.ScriptModule").isinstance(model)
            and not type_utils.LazyType("sentence_transformers.SentenceTransformer").isinstance(model)
            and not type_utils.LazyType("keras.Model").isinstance(model)
            # Kumo Tabular is a torch module served by the tabular foundation model handler.
            and not type_utils.LazyType("sdm.models.KumoTabular").isinstance(model)
        )

    @classmethod
    def cast_model(
        cls,
        model: model_types.SupportedModelType,
    ) -> "torch.nn.Module":
        import torch

        assert isinstance(model, torch.nn.Module)

        return cast(torch.nn.Module, model)

    @classmethod
    def save_model(
        cls,
        name: str,
        model: "torch.nn.Module",
        model_meta: model_meta_api.ModelMetadata,
        model_blobs_dir_path: str,
        sample_input_data: model_types.SupportedDataType | None = None,
        is_sub_model: bool | None = False,
        **kwargs: Unpack[model_types.PyTorchSaveOptions],
    ) -> None:
        enable_explainability = kwargs.get("enable_explainability", False)
        if enable_explainability:
            raise NotImplementedError("Explainability is not supported for PyTorch model.")
        multiple_inputs = kwargs.get("multiple_inputs", False)

        import torch

        assert isinstance(model, torch.nn.Module)

        if not is_sub_model:
            target_methods = handlers_utils.get_target_methods(
                model=model,
                target_methods=kwargs.pop("target_methods", None),
                default_target_methods=cls.DEFAULT_TARGET_METHODS,
            )

            def get_prediction(
                target_method_name: str, sample_input_data: "model_types.SupportedLocalDataType"
            ) -> model_types.SupportedLocalDataType:
                if multiple_inputs:
                    if not pytorch_handler.SeqOfPyTorchTensorHandler.can_handle(sample_input_data):
                        sample_input_data = pytorch_handler.SeqOfPyTorchTensorHandler.convert_from_df(
                            model_signature._convert_local_data_to_df(sample_input_data)
                        )
                else:
                    if not pytorch_handler.PyTorchTensorHandler.can_handle(sample_input_data):
                        sample_input_data = pytorch_handler.PyTorchTensorHandler.convert_from_df(
                            model_signature._convert_local_data_to_df(sample_input_data)
                        )

                model.eval()
                target_method = getattr(model, target_method_name, None)
                assert callable(target_method)
                with torch.no_grad():
                    if multiple_inputs:
                        predictions_df = target_method(*sample_input_data)
                        if not isinstance(predictions_df, tuple):
                            predictions_df = [predictions_df]
                    else:
                        predictions_df = target_method(sample_input_data)

                return predictions_df

            model_meta = handlers_utils.validate_signature(
                model=model,
                model_meta=model_meta,
                target_methods=target_methods,
                sample_input_data=sample_input_data,
                get_prediction_fn=get_prediction,
            )

        # Torch.save using pickle will not pickle the model definition if defined in the top level of a module.
        # Make sure that the module where the model is defined get pickled by value as well.
        cloudpickle.register_pickle_by_value(sys.modules[model.__module__])
        model_blob_path = os.path.join(model_blobs_dir_path, name)
        os.makedirs(model_blob_path, exist_ok=True)
        with open(os.path.join(model_blob_path, cls.MODEL_BLOB_FILE_OR_DIR), "wb") as f:
            torch.save(model, f, pickle_module=cloudpickle)
        base_meta = model_blob_meta.ModelBlobMeta(
            name=name,
            model_type=cls.HANDLER_TYPE,
            handler_version=cls.HANDLER_VERSION,
            path=cls.MODEL_BLOB_FILE_OR_DIR,
            options=model_meta_schema.PyTorchModelBlobOptions(multiple_inputs=multiple_inputs),
        )
        model_meta.models[name] = base_meta
        model_meta.min_snowpark_ml_version = cls._MIN_SNOWPARK_ML_VERSION

        model_meta.env.include_if_absent(
            [model_env.ModelDependency(requirement="pytorch", pip_name="torch")], check_local_version=True
        )
        model_meta.env.cuda_version = kwargs.get("cuda_version", handlers_utils.get_default_cuda_version())

    @classmethod
    def load_model(
        cls,
        name: str,
        model_meta: model_meta_api.ModelMetadata,
        model_blobs_dir_path: str,
        **kwargs: Unpack[model_types.PyTorchLoadOptions],
    ) -> "torch.nn.Module":
        import torch

        model_blob_path = os.path.join(model_blobs_dir_path, name)
        model_blobs_metadata = model_meta.models
        model_blob_metadata = model_blobs_metadata[name]
        model_blob_filename = model_blob_metadata.path
        with open(os.path.join(model_blob_path, model_blob_filename), "rb") as f:
            m = torch.load(
                f,
                map_location="cuda" if kwargs.get("use_gpu", False) else "cpu",
                weights_only=False,
            )
        assert isinstance(m, torch.nn.Module)

        return m

    @classmethod
    def convert_as_custom_model(
        cls,
        raw_model: "torch.nn.Module",
        model_meta: model_meta_api.ModelMetadata,
        background_data: pd.DataFrame | None = None,
        **kwargs: Unpack[model_types.PyTorchLoadOptions],
    ) -> custom_model.CustomModel:
        import torch

        from snowflake.ml.model import custom_model

        load_use_gpu = kwargs.get("use_gpu", False)

        def _create_custom_model(
            raw_model: "torch.nn.Module",
            model_meta: model_meta_api.ModelMetadata,
        ) -> type[custom_model.CustomModel]:
            multiple_inputs = cast(
                model_meta_schema.PyTorchModelBlobOptions, model_meta.models[model_meta.name].options
            )["multiple_inputs"]

            def fn_factory(
                raw_model: "torch.nn.Module",
                signature: model_signature.ModelSignature,
                target_method: str,
            ) -> Callable[[custom_model.CustomModel, pd.DataFrame], pd.DataFrame]:
                @custom_model._internal_inference_api
                def fn(self: custom_model.CustomModel, X: pd.DataFrame, **forward_kwargs: Any) -> pd.DataFrame:
                    if X.isnull().any(axis=None):
                        raise ValueError("Tensor cannot handle null values.")

                    raw_model.eval()
                    if multiple_inputs:
                        st = pytorch_handler.SeqOfPyTorchTensorHandler.convert_from_df(X, signature.inputs)

                        if load_use_gpu:
                            st = [element.cuda() for element in st]

                        with torch.no_grad():
                            res = getattr(raw_model, target_method)(*st, **forward_kwargs)

                        if not isinstance(res, tuple):
                            res = [res]
                    else:
                        t = pytorch_handler.PyTorchTensorHandler.convert_from_df(X, signature.inputs)
                        if load_use_gpu:
                            t = t.cuda()

                        with torch.no_grad():
                            res = getattr(raw_model, target_method)(t, **forward_kwargs)

                    return model_signature_utils.rename_pandas_df(
                        model_signature._convert_local_data_to_df(res, ensure_serializable=True),
                        features=signature.outputs,
                    )

                return fn

            pytorch_type_dict: dict[str, Any] = {"_allows_kwargs": True}
            for target_method_name, sig in model_meta.signatures.items():
                pytorch_type_dict[target_method_name] = fn_factory(raw_model, sig, target_method_name)

            _PyTorchModel = type(
                "_PyTorchModel",
                (custom_model.CustomModel,),
                pytorch_type_dict,
            )

            return _PyTorchModel

        _PyTorchModel = _create_custom_model(raw_model, model_meta)
        pytorch_model = _PyTorchModel(custom_model.ModelContext())

        return pytorch_model
