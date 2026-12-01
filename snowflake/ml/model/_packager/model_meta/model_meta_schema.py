# This files contains schema definition of what will be written into model.yml
# Changing this file should lead to a change of the schema version.
from enum import Enum
from typing import Any, TypedDict, Union

from typing_extensions import NotRequired, Required

from snowflake.ml.model import type_hints

MODEL_METADATA_VERSION = "2023-12-01"
MODEL_METADATA_MIN_SNOWPARK_ML_VERSION = "1.0.12"
# Blob name and folder (``model/models/<name>/``) of the primary model in a version 2.0 specification.
# Sub-models keep the names they were given in the model context.
PRIMARY_MODEL_BLOB_NAME = "SNOWFLAKE_PRIMARY_MODEL"


class FunctionProperties(Enum):
    PARTITIONED = "PARTITIONED"


class ModelRuntimeDependenciesDict(TypedDict):
    conda: NotRequired[str]
    pip: NotRequired[str]
    artifact_repository_map: NotRequired[dict[str, str] | None]


class ModelRuntimeDict(TypedDict):
    imports: Required[list[str]]
    dependencies: Required[ModelRuntimeDependenciesDict]
    resource_constraint: NotRequired[dict[str, str] | None]


class ModelEnvDict(TypedDict):
    conda: NotRequired[str]
    pip: NotRequired[str]
    pip_extra_index_urls: NotRequired[list[str]]
    artifact_repository_map: NotRequired[dict[str, str] | None]
    resource_constraint: NotRequired[dict[str, str] | None]
    python_version: Required[str]
    cuda_version: NotRequired[str | None]
    snowpark_ml_version: Required[str]


def env_dict_is_packaged_pip_only(env_dict: ModelEnvDict) -> bool:
    """Return True when the packaged model env omits conda.yml (pip-only layout)."""
    return "conda" not in env_dict


class BaseModelBlobOptions(TypedDict):
    ...


class CatBoostModelBlobOptions(BaseModelBlobOptions):
    catboost_estimator_type: Required[str]


class HuggingFacePipelineModelBlobOptions(BaseModelBlobOptions):
    task: Required[str]
    batch_size: Required[int]
    model: NotRequired[str | None]
    has_tokenizer: NotRequired[bool]
    has_feature_extractor: NotRequired[bool]
    has_image_preprocessor: NotRequired[bool]
    is_repo_downloaded: NotRequired[bool | None]


class LightGBMModelBlobOptions(BaseModelBlobOptions):
    lightgbm_estimator_type: Required[str]


class MLFlowModelBlobOptions(BaseModelBlobOptions):
    artifact_path: Required[str]


class XgboostModelBlobOptions(BaseModelBlobOptions):
    xgb_estimator_type: Required[str]
    enable_categorical: NotRequired[bool]


class PyTorchModelBlobOptions(BaseModelBlobOptions):
    multiple_inputs: Required[bool]


class TorchScriptModelBlobOptions(BaseModelBlobOptions):
    multiple_inputs: Required[bool]


class TensorflowModelBlobOptions(BaseModelBlobOptions):
    save_format: Required[str]
    multiple_inputs: Required[bool]


class SentenceTransformersModelBlobOptions(BaseModelBlobOptions):
    batch_size: NotRequired[int]
    model: NotRequired[str | None]
    truncate_dim: NotRequired[int]
    is_repo_downloaded: NotRequired[bool | None]


class ProphetModelBlobOptions(BaseModelBlobOptions):
    date_column: NotRequired[str | None]
    target_column: NotRequired[str | None]


class PeftAdapterModelBlobOptions(BaseModelBlobOptions):
    base_model_name: Required[str]
    base_model_version: Required[str]
    peft_type: NotRequired[str]
    lora_rank: NotRequired[int]
    lora_extra_vocab_size: NotRequired[int]


class TabularFoundationModelBlobOptions(BaseModelBlobOptions):
    adapter: Required[str]
    estimator_type: Required[str]
    init_params_file: Required[str]
    foundation_dir: Required[str]
    device: Required[str]
    model_type: Required[str]
    serving_mode: NotRequired[str]
    target_column: NotRequired[str]
    context_file: NotRequired[str]


ModelBlobOptions = Union[
    BaseModelBlobOptions,
    CatBoostModelBlobOptions,
    HuggingFacePipelineModelBlobOptions,
    MLFlowModelBlobOptions,
    XgboostModelBlobOptions,
    PyTorchModelBlobOptions,
    TorchScriptModelBlobOptions,
    TensorflowModelBlobOptions,
    SentenceTransformersModelBlobOptions,
    ProphetModelBlobOptions,
    PeftAdapterModelBlobOptions,
    TabularFoundationModelBlobOptions,
]


class ExplainabilityMetadataDict(TypedDict):
    algorithm: Required[str]


class ModelBlobMetadataDict(TypedDict):
    name: Required[str]
    model_type: Required[type_hints.SupportedModelHandlerType]
    path: Required[str]
    handler_version: Required[str]
    function_properties: NotRequired[dict[str, dict[str, Any]]]
    artifacts: NotRequired[dict[str, str]]
    options: NotRequired[ModelBlobOptions]


class ModelMetadataDict(TypedDict):
    creation_timestamp: Required[str]
    env: Required[ModelEnvDict]
    runtimes: NotRequired[dict[str, ModelRuntimeDict]]
    metadata: NotRequired[dict[str, str] | None]
    model_type: Required[type_hints.SupportedModelHandlerType]
    models: Required[dict[str, ModelBlobMetadataDict]]
    name: Required[str]
    signatures: Required[dict[str, dict[str, Any]]]
    version: Required[str]
    min_snowpark_ml_version: Required[str]
    task: Required[str]
    explainability: NotRequired[ExplainabilityMetadataDict | None]
    function_properties: NotRequired[dict[str, dict[str, Any]]]
    method_options: NotRequired[dict[str, dict[str, Any]]]
    case_sensitive: NotRequired[bool]


class ModelExplainAlgorithm(Enum):
    SHAP = "shap"
