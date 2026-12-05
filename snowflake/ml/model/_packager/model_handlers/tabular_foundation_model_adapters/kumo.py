# mypy: disable-error-code="import"
"""Kumo Tabular adapter: users log NVIDIA's ``sdm.models.KumoTabular`` module directly.

``KumoTabular`` is a ``torch.nn.Module`` over ``sdm.TableTensor`` inputs rather than a scikit-learn
estimator, so the adapter wraps it in ``KumoTabularEstimator`` -- a pandas ``fit``/``predict`` view --
which is what the generic handler fits, scores, packages, and loads. As with TabICL, a module fit before
logging (``KumoTabular.fit``) is served bound and a bare module is served unbound. The module must be
built for a single task.
"""

import dataclasses
import os
import sys
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from snowflake.ml.model._packager.model_handlers.tabular_foundation_model_adapters import (
    base,
)
from snowflake.ml.model._packager.model_meta import model_meta as model_meta_api

# PyPI-only distribution of the ``sdm`` package. The bundled weights are a state dict whose layout
# follows the installed release, so serving pins the version the model was logged with.
_SDM_PIP_REQUIREMENT = "structured-data-models>=0.3,<1"

_TASKS = ("classification", "regression")
# The ensemble width NVIDIA's examples use. A module fit before logging keeps its own estimator count.
_DEFAULT_NUM_ESTIMATORS = 8
_DEFAULT_RANDOM_STATE = 42
# Only ever the sole column of the target tensor, so it cannot collide with a feature name.
_TARGET_NAME = "target"
_WEIGHTS_FILENAME = "kumo_tabular.safetensors"
_SINGLE_TASK_ERROR = (
    "Kumo Tabular: build the model for one task, task='classification' or task='regression', before logging it."
)


def _task_of(model: Any) -> str:
    """Return the single task a ``KumoTabular`` module was built for.

    Args:
        model: An ``sdm.models.KumoTabular`` module.

    Returns:
        ``"classification"`` or ``"regression"``.

    Raises:
        ValueError: If the module was built for both tasks (the ``task=None`` default).
    """
    tasks = {str(getattr(task, "value", task)) for task in getattr(model, "tasks", ())}
    if len(tasks) != 1 or not tasks.issubset(_TASKS):
        raise ValueError(_SINGLE_TASK_ERROR)
    return tasks.pop()


def _published_sizes() -> tuple[str, ...]:
    """Return the sizes the installed ``sdm`` release can build, such as ``"small"``."""
    from sdm.models.kumo.tabular import model as kumo_tabular_model

    return tuple(kumo_tabular_model.MODEL_KWARGS)


def _size_of(model: Any) -> str:
    """Return the published size of a ``KumoTabular`` module, which the module does not store.

    Each size is rebuilt on the ``meta`` device, which allocates no memory, and matched on parameter
    shapes, so fine-tuned weights of any size are recognized exactly.

    Args:
        model: An ``sdm.models.KumoTabular`` module.

    Returns:
        One of the sizes the installed ``sdm`` release publishes.

    Raises:
        ValueError: If the module's parameter shapes match no published size.
    """
    import sdm

    task = _task_of(model)
    shapes = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
    sizes = _published_sizes()
    for size in sizes:
        candidate = sdm.models.KumoTabular(task=task, size=size, pretrained=False, device="meta")
        if {name: tuple(tensor.shape) for name, tensor in candidate.state_dict().items()} == shapes:
            return size
    raise ValueError(f"Kumo Tabular: the model's architecture matches none of the published sizes: {', '.join(sizes)}.")


def _fitted_num_estimators(model: Any) -> int | None:
    """Return the estimator count a fitted ``KumoTabular`` module was fit with, or None if unfitted."""
    fitted_cache = getattr(model, "_cache", None)
    if fitted_cache is None:
        return None
    try:
        return int(fitted_cache["recipe_execution"].num_members)
    except (AssertionError, AttributeError, KeyError, TypeError):
        return None


def _module_device(module: Any) -> Any:
    return next(module.parameters()).device


@dataclasses.dataclass(frozen=True)
class _Context:
    """A labeled context, tensorized once at ``fit`` and reused by every ``predict``."""

    feature_columns: list[str]
    feature_stypes: dict[str, Any]
    features: Any
    target: Any
    # Output class columns are named ``str(label)``; this maps each name back to the original label.
    labels_by_name: dict[str, Any]


class KumoTabularEstimator:
    """Scikit-learn style view of an ``sdm.models.KumoTabular`` module over pandas frames.

    ``fit`` only tensorizes the labeled context; ``predict`` runs one in-context forward pass over that
    context and the query rows. The module is never mutated, so the unfitted copies the handler builds
    from ``get_params`` share one set of weights while each holds its own context.
    """

    def __init__(
        self,
        model: Any,
        *,
        task: str,
        size: str,
        num_estimators: int = _DEFAULT_NUM_ESTIMATORS,
        random_state: int = _DEFAULT_RANDOM_STATE,
    ) -> None:
        self.model = model
        self.task = task
        self.size = size
        self.num_estimators = num_estimators
        self.random_state = random_state
        self._context: _Context | None = None

    def get_params(self, deep: bool = False) -> dict[str, Any]:
        del deep
        return {
            "model": self.model,
            "task": self.task,
            "size": self.size,
            "num_estimators": self.num_estimators,
            "random_state": self.random_state,
        }

    def __sklearn_is_fitted__(self) -> bool:
        return self._context is not None

    def fit(self, X: pd.DataFrame, y: Any) -> "KumoTabularEstimator":
        """Store a labeled context.

        Args:
            X: Context feature rows. Numeric columns are numerical features; string and boolean columns are
                categorical features.
            y: Context labels aligned with ``X``.

        Returns:
            This estimator.

        Raises:
            ValueError: If ``X`` and ``y`` have different row counts.
        """
        import sdm

        features = pd.DataFrame(X).reset_index(drop=True)
        labels = np.asarray(y).reshape(-1)
        if len(features) != len(labels):
            raise ValueError(
                f"Kumo Tabular: got {len(features)} context feature rows but {len(labels)} context labels."
            )
        if self.task == "classification":
            target_stype = "categorical"
            labels_by_name = {str(label): label for label in pd.unique(labels)}
        else:
            target_stype = "numerical"
            labels = labels.astype(np.float64)
            labels_by_name = {}

        device = _module_device(self.model)
        feature_stypes = sdm.infer_stypes(features)
        self._context = _Context(
            feature_columns=[str(column) for column in features.columns],
            feature_stypes=feature_stypes,
            features=sdm.TableTensor.from_pandas(df=features, stypes=feature_stypes, device=device),
            target=sdm.TableTensor.from_pandas(
                df=pd.DataFrame({_TARGET_NAME: labels}), stypes={_TARGET_NAME: target_stype}, device=device
            ),
            labels_by_name=labels_by_name,
        )
        return self

    def predict(self, X: pd.DataFrame) -> npt.NDArray[Any]:
        """Score query rows against the stored context.

        Args:
            X: Query rows carrying every context feature column.

        Returns:
            One prediction per row: the most probable class label (classification) or the mean of the
            predicted target quantiles (regression).

        Raises:
            ValueError: If the estimator has no context yet, or ``X`` lacks a context feature column.
        """
        import sdm
        import torch

        context = self._context
        if context is None:
            raise ValueError("Kumo Tabular: fit the model on a labeled context before scoring rows.")
        query_frame = pd.DataFrame(X)
        missing_columns = [column for column in context.feature_columns if column not in query_frame.columns]
        if missing_columns:
            raise ValueError(f"Kumo Tabular: the input rows are missing feature columns {missing_columns}.")
        if len(query_frame) == 0:
            return np.asarray([])

        device = _module_device(self.model)
        query = sdm.TableTensor.from_pandas(
            df=query_frame[context.feature_columns].reset_index(drop=True),
            stypes=context.feature_stypes,
            device=device,
        )
        # The recipe shuffles columns and categories per estimator; a fixed seed makes each row score the
        # same regardless of which batch it arrives in.
        generator = torch.Generator(device).manual_seed(self.random_state)
        with (
            torch.inference_mode(),
            torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"),
        ):
            output = self.model(
                x_context=context.features,
                y_context=context.target,
                x_query=query,
                num_estimators=self.num_estimators,
                generator=generator,
            )
        scores = output.numerical.double().cpu().numpy()
        if self.task == "regression":
            # The columns are 999 sorted quantiles of the target distribution.
            return np.asarray(scores.mean(axis=-1), dtype=np.float64)
        class_names = output.numerical_columns
        return np.asarray([context.labels_by_name[class_names[index]] for index in scores.argmax(axis=-1)])


class KumoAdapter(base.ModelAdapter):
    """NVIDIA Kumo Tabular, logged as ``sdm.models.KumoTabular``."""

    ADAPTER_ID = "kumo_tabular"
    MODULE = "sdm.models"
    # One class serves both tasks; the task is a constructor argument.
    CLASSIFIER_CLASS = "KumoTabular"
    REGRESSOR_CLASS = "KumoTabular"
    EXCLUDED_INIT_PARAMS = ("model",)

    @classmethod
    def claimed_types(cls) -> tuple[str, ...]:
        return (f"{cls.MODULE}.{cls.CLASSIFIER_CLASS}",)

    @classmethod
    def matches(cls, model: Any) -> bool:
        if isinstance(model, KumoTabularEstimator):
            return True
        # A KumoTabular instance implies sdm is already imported, so checking first keeps logging any other
        # model from importing sdm and torch.
        if "sdm" not in sys.modules:
            return False
        return super().matches(model)

    @classmethod
    def estimator_kind(cls, model: Any) -> str:
        if isinstance(model, KumoTabularEstimator):
            return model.task
        return _task_of(model)

    @classmethod
    def is_fitted(cls, model: Any) -> bool:
        if isinstance(model, KumoTabularEstimator):
            return model.__sklearn_is_fitted__()
        # ``KumoTabular.fit`` caches the encoded context on the module and ``clear()`` drops it.
        return getattr(model, "_cache", None) is not None

    @classmethod
    def as_estimator(cls, model: Any) -> KumoTabularEstimator:
        if isinstance(model, KumoTabularEstimator):
            return model
        return KumoTabularEstimator(
            model,
            task=_task_of(model),
            size=_size_of(model),
            num_estimators=_fitted_num_estimators(model) or _DEFAULT_NUM_ESTIMATORS,
        )

    @classmethod
    def save_foundation(cls, model: Any, foundation_dir: str) -> None:
        from safetensors import torch as safetensors_torch

        module = model.model if isinstance(model, KumoTabularEstimator) else model
        # ``save_model`` (unlike ``save_file``) handles the rotary-embedding buffers the layers share.
        safetensors_torch.save_model(module, os.path.join(foundation_dir, _WEIGHTS_FILENAME))

    @classmethod
    def load_estimator(
        cls,
        *,
        estimator_type: str,
        model_type: str,
        foundation_dir: str,
        init_params: dict[str, Any],
        device: str,
    ) -> base.TabularModel:
        import sdm
        from safetensors import torch as safetensors_torch

        del estimator_type, model_type
        task = init_params.get("task")
        size = init_params.get("size")
        if task not in _TASKS:
            raise ValueError("Kumo Tabular: the logged model records no task of 'classification' or 'regression'.")
        sizes = _published_sizes()
        if size not in sizes:
            raise ValueError(
                f"Kumo Tabular: the logged model's size {size!r} is not one the installed structured-data-models "
                f"release can build: {', '.join(sizes)}."
            )

        weights_path = base.assert_path_within_directory(
            os.path.join(foundation_dir, _WEIGHTS_FILENAME), foundation_dir
        )
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Kumo Tabular weights not found at {weights_path}")

        # ``pretrained=False`` builds the architecture without downloading; the bundled weights replace it.
        foundation = sdm.models.KumoTabular(task=task, size=size, pretrained=False, device=device)
        safetensors_torch.load_model(foundation, weights_path, device=device)
        foundation.eval()
        return KumoTabularEstimator(
            foundation,
            task=task,
            size=size,
            num_estimators=int(init_params.get("num_estimators", _DEFAULT_NUM_ESTIMATORS)),
            random_state=int(init_params.get("random_state", _DEFAULT_RANDOM_STATE)),
        )

    @classmethod
    def add_dependencies(cls, model_meta: model_meta_api.ModelMetadata) -> None:
        model_meta.env._include_if_absent_pip([_SDM_PIP_REQUIREMENT], check_local_version=True)
