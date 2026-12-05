import contextlib
import functools
import json
import logging
import sys
import traceback
import warnings
from collections.abc import Callable
from types import TracebackType
from typing import Any
from urllib.parse import quote

from snowflake import snowpark
from snowflake.ml import model as ml_model, registry
from snowflake.ml._internal import env_utils
from snowflake.ml._internal.human_readable_id import hrid_generator
from snowflake.ml._internal.utils import connection_params, sql_identifier, tee
from snowflake.ml.experiment import (
    _entities as entities,
    _experiment_info as experiment_info,
    _logging as experiment_logging,
    _source_info as source_info,
)
from snowflake.ml.experiment._client import (
    artifact,
    experiment_tracking_sql_client as sql_client,
)
from snowflake.ml.experiment._entities import run_metadata
from snowflake.ml.model import type_hints
from snowflake.ml.utils import sql_client as sql_client_utils
from snowflake.snowpark import functions

DEFAULT_EXPERIMENT_NAME = sql_identifier.SqlIdentifier("DEFAULT")

logger = logging.getLogger(__name__)


class ExperimentTracking:
    """
    Class to manage experiments in Snowflake.
    """

    _instance: "ExperimentTracking | None" = None

    def __new__(cls, *args: Any, **kwargs: Any) -> "ExperimentTracking":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        session: snowpark.Session,
        *,
        database_name: str | None = None,
        schema_name: str | None = None,
        capture_source_info: bool = True,
        model_registry: registry.Registry | None = None,
        warnings_as_errors: bool = False,
    ) -> None:
        """
        Initializes experiment tracking within a pre-created schema.
        This is a singleton class, so if an instance already exists, it will not reinitialize.

        Args:
            session: The Snowpark Session to connect with Snowflake.
            database_name: The name of the database. If None, the current database of the session
                will be used. Defaults to None.
            schema_name: The name of the schema. If None, the current schema of the session
                will be used. If there is no active schema, the PUBLIC schema will be used. Defaults to None.
            capture_source_info: If True, each new run records best-effort source provenance — the
                entry-point filename, any surrounding git commit, branch, and remote URL, and the id
                of the enclosing ML job when running inside one. Set to False to skip collection
                entirely. Collection is always non-fatal and never blocks run creation. Defaults to
                True.
            model_registry: An optional Registry instance to use for ``log_model``. When provided,
                models are logged to the database and schema owned by this registry instead of the
                experiment's database and schema. This is useful when the experiment lives in one
                schema (e.g. ``analytics.experiments``) but models should be stored in another
                (e.g. ``ml.models``). If None, models are logged to the same location as the
                experiment. Defaults to None.
            warnings_as_errors: If True, conditions that are normally reported as warnings are raised
                instead.

        Raises:
            ValueError: If no database is provided and no active database exists in the session.
        """
        # Applied on every construction (even when reusing the singleton)
        self._capture_source_info = capture_source_info
        self._warnings_as_errors = warnings_as_errors

        if hasattr(self, "_initialized"):
            logger.info(
                "ExperimentTracking is a singleton class. Reusing the existing instance, which has the setting:\n"
                f"    Database: {self._database_name}, Schema: {self._schema_name}\n"
                "To change the database or schema, use the database_name and schema_name arguments to set_experiment."
            )
            return

        # Declare types for mypy
        self._database_name: sql_identifier.SqlIdentifier
        self._schema_name: sql_identifier.SqlIdentifier
        self._sql_client: sql_client.ExperimentTrackingSQLClient

        if database_name:
            self._database_name = sql_identifier.SqlIdentifier(database_name)
        elif session_db := session.get_current_database():
            self._database_name = sql_identifier.SqlIdentifier(session_db)
        else:
            raise ValueError("You need to provide a database to use experiment tracking.")

        if schema_name:
            self._schema_name = sql_identifier.SqlIdentifier(schema_name)
        elif session_schema := session.get_current_schema():
            self._schema_name = sql_identifier.SqlIdentifier(session_schema)
        else:
            self._schema_name = sql_identifier.SqlIdentifier("PUBLIC")

        self._sql_client = sql_client.ExperimentTrackingSQLClient(
            session,
            database_name=self._database_name,
            schema_name=self._schema_name,
        )
        self._registry = model_registry
        self._session = session

        # The experiment in context
        self._experiment: entities.Experiment | None = None
        # The run in context
        self._run: entities.Run | None = None
        # The logging context used for patching stdout and stderr.
        self._logging_context: experiment_logging.ExperimentLoggingContext | None = None
        self._live_logging_enabled = False

        self._initialized = True

    def __getstate__(self) -> dict[str, Any]:
        # Use getattr to avoid type checker issues across Python versions
        # (object.__getstate__ was added in Python 3.11)
        parent_getstate = getattr(super(), "__getstate__", None)
        if parent_getstate is not None:
            parent_state = parent_getstate()
            if isinstance(parent_state, dict):
                state = dict(parent_state)
            else:
                state = dict(self.__dict__)
        else:
            state = dict(self.__dict__)

        # Remove unpicklable attributes; save registry coordinates for reconstruction.
        if self._registry is not None:
            state["_registry_database_name"] = self._registry._database_name
            state["_registry_schema_name"] = self._registry._schema_name
        state["_session"] = None
        state["_sql_client"] = None
        state["_registry"] = None
        # Save logger buffer state before clearing _logging_context
        if self._logging_context:
            state["_stdout_buffer"] = self._logging_context.stdout_logger._buffer
            state["_stderr_buffer"] = self._logging_context.stderr_logger._buffer
        state["_logging_context"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        stdout_buffer = state.pop("_stdout_buffer", "")
        stderr_buffer = state.pop("_stderr_buffer", "")

        if hasattr(super(), "__setstate__"):
            super().__setstate__(state)  # type: ignore[misc]
        else:
            self.__dict__.update(state)

        # Restore unpicklable attributes
        options: dict[str, Any] = connection_params.SnowflakeLoginOptions()
        options["client_session_keep_alive"] = True  # Needed for long-running training jobs
        self._session = snowpark.Session.builder.configs(options).getOrCreate()
        self._sql_client = sql_client.ExperimentTrackingSQLClient(
            session=self._session,
            database_name=self._database_name,
            schema_name=self._schema_name,
        )
        registry_db = state.pop("_registry_database_name", None)
        registry_schema = state.pop("_registry_schema_name", None)
        if registry_db is not None:
            self._registry = registry.Registry(
                session=self._session,
                database_name=registry_db,
                schema_name=registry_schema,
            )
        if self._run:
            self._patch_stdout_and_stderr()
            # _patch_stdout_and_stderr sets _logging_context if live logging is enabled
            if self._logging_context:
                self._logging_context.stdout_logger._buffer = stdout_buffer
                self._logging_context.stderr_logger._buffer = stderr_buffer

    def set_experiment(
        self,
        experiment_name: str,
        database_name: str | None = None,
        schema_name: str | None = None,
    ) -> entities.Experiment:
        """
        Set the experiment in context. Creates a new experiment if it doesn't exist.

        Args:
            experiment_name: The name of the experiment.
            database_name: The name of the database. If None, reuse the current database. Defaults to None.
            schema_name: The name of the schema. If None, the behavior depends on whether `database_name` is specified.
                If `database_name` is specified, the schema is set to "PUBLIC".
                If `database_name` is not specified, reuse the current schema. Defaults to None.

        Returns:
            Experiment: The experiment that was set.
        """
        if database_name is not None:
            if schema_name is None:
                schema_name = "PUBLIC"
        database_name = (
            sql_identifier.SqlIdentifier(database_name) if database_name is not None else self._database_name
        )
        schema_name = sql_identifier.SqlIdentifier(schema_name) if schema_name is not None else self._schema_name

        experiment_name = sql_identifier.SqlIdentifier(experiment_name)
        if not (
            self._experiment
            and self._experiment.name == experiment_name
            and self._database_name == database_name
            and self._schema_name == schema_name
        ):
            # If the requested experiment differs from the current one, switch context (and drop any active run)
            self._update_database_and_schema(database_name, schema_name)
            self._experiment = entities.Experiment(experiment_name=experiment_name)
            self._unset_run()

        # Always attempt to create idempotently so an experiment that was deleted (e.g. via the UI) is restored.
        self._sql_client.create_experiment(
            experiment_name=experiment_name,
            creation_mode=sql_client_utils.CreationMode(if_not_exists=True),
        )
        return self._experiment

    def delete_experiment(
        self,
        experiment_name: str,
        database_name: str | None = None,
        schema_name: str | None = None,
    ) -> None:
        """
        Delete an experiment.

        Args:
            experiment_name: The name of the experiment.
            database_name: The name of the database. If None, reuse the current database.
                Must be specified if `schema_name` is specified. Defaults to None.
            schema_name: The name of the schema. If None, reuse the current schema.
                Must be specified if `database_name` is specified. Defaults to None.

        Raises:
            ValueError: If database_name is specified but schema_name is not.
        """
        if (database_name is None) ^ (schema_name is None):  # if only one of database_name and schema_name is set
            raise ValueError(
                "If one of database_name and schema_name is specified, the other one must also be specified."
            )
        database_name = (
            sql_identifier.SqlIdentifier(database_name) if database_name is not None else self._database_name
        )
        schema_name = sql_identifier.SqlIdentifier(schema_name) if schema_name is not None else self._schema_name

        self._sql_client.drop_experiment(
            database_name=database_name,
            schema_name=schema_name,
            experiment_name=sql_identifier.SqlIdentifier(experiment_name),
        )
        if (
            self._experiment
            and self._experiment.name == experiment_name
            and self._database_name == database_name
            and self._schema_name == schema_name
        ):
            self._experiment = None
            self._unset_run()

    @functools.wraps(registry.Registry.log_model)
    def log_model(
        self,
        model: type_hints.SupportedModelType | ml_model.ModelVersion,
        *,
        model_name: str,
        **kwargs: Any,
    ) -> ml_model.ModelVersion:
        run = self._get_or_start_run()
        target_registry = (
            self._registry
            if self._registry is not None
            else registry.Registry(
                session=self._session,
                database_name=self._database_name,
                schema_name=self._schema_name,
            )
        )
        with experiment_info.ExperimentInfoPatcher(experiment_info=run._get_experiment_info()):
            return target_registry.log_model(model, model_name=model_name, **kwargs)

    def list_model_versions(self, run_name: str | None = None) -> list[ml_model.ModelVersion]:
        """
        List the model versions that were logged under a run.

        Models logged via ``log_model`` inside a run are linked to that run through Snowflake lineage. This method
        traverses that lineage to return the corresponding model versions.

        Args:
            run_name: The name of the run to list model versions from. If None, uses the currently active run.

        Returns:
            A list of ModelVersion objects that were logged under the run.

        Raises:
            RuntimeError: If no experiment is set, or if no run_name is provided and no run is active.
        """
        if not self._experiment:
            raise RuntimeError("No experiment set. Please set an experiment before listing model versions.")

        if run_name:
            resolved_run_name = sql_identifier.SqlIdentifier(run_name)
        elif self._run:
            resolved_run_name = self._run.name
        else:
            raise RuntimeError("No run is active. Please provide a run_name or start a run.")

        if self._run and self._run.name == resolved_run_name:
            run_node = self._run
        else:
            run_node = entities.Run(
                experiment_tracking=self,
                experiment_name=self._experiment.name,
                run_name=resolved_run_name,
            )
        logged_models = run_node.lineage(direction="downstream", domain_filter={"model"})
        return [model for model in logged_models if isinstance(model, ml_model.ModelVersion)]

    def start_run(
        self,
        run_name: str | None = None,
    ) -> entities.Run:
        """
        Start a new run, or resume an existing running or paused run.

        If ``run_name`` names an existing run, a running run is resumed as-is and a paused run is set back to
        running. A finished, failed, or cancelled run cannot be resumed, and starting it raises a ``RuntimeError``.

        If a run is already active, it is replaced and left running, and a warning is issued.

        Args:
            run_name: The name of the run. If None, a default name will be generated.

        Returns:
            Run: The run that was started or resumed.

        Raises:
            RuntimeWarning: If a run is already active and warnings_as_errors is True.
        """
        if self._run:
            message = f"Active run {self._run.name} is being replaced and will remain running."
            if self._warnings_as_errors:
                raise RuntimeWarning(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            self._unset_run()
        experiment = self._get_or_set_experiment()

        if run_name is None:
            run_name = self._generate_run_name(experiment)
        elif self._resume_run(experiment, run_name):
            assert self._run is not None  # for mypy
            return self._run

        run_name = sql_identifier.SqlIdentifier(run_name)
        source_info_json: str | None = None
        if self._capture_source_info:
            captured = source_info.SourceInfo.collect()
            if not captured.is_empty():
                source_info_json = json.dumps(captured.to_json_dict())
        self._sql_client.add_run(
            experiment_name=experiment.name,
            run_name=run_name,
            source_info=source_info_json,
        )
        self._set_run(entities.Run(experiment_tracking=self, experiment_name=experiment.name, run_name=run_name))
        assert self._run is not None  # for mypy
        return self._run

    def end_run(self, run_name: str | None = None, status: str | None = None) -> None:
        """
        End a run. If no run name is provided, the current run is ended.

        A paused run is set back to running before it is ended.

        Args:
            run_name: The name of the run to be ended. If None, the current run is ended.
            status: The final status for the run: "FINISHED", "FAILED", or "CANCELLED". If None, the status is
                omitted and the server finishes the run.

        Raises:
            RuntimeError: If no experiment is set, or if no run is active and ``run_name`` is None.
            ValueError: If the status value is not a terminal status.
        """
        if not self._experiment:
            raise RuntimeError("No experiment set. Please set an experiment before ending a run.")
        experiment_name = self._experiment.name

        if run_name:
            run_name = sql_identifier.SqlIdentifier(run_name)
        elif self._run:
            run_name = self._run.name
        else:
            raise RuntimeError("No run is active. Please start a run before ending it.")

        run_status: run_metadata.RunStatus | None = None
        if status is not None:
            supported = [member.value for member in run_metadata.RunStatus if member.is_terminal()]
            message = f"Unsupported status value: '{status}'. Supported values are: {supported}."
            try:
                run_status = run_metadata.RunStatus(status)
            except ValueError as error:
                raise ValueError(message) from error
            if not run_status.is_terminal():
                raise ValueError(message)

        if self._lookup_run_status(experiment_name, run_name.identifier()) == run_metadata.RunStatus.PAUSED.value:
            self._sql_client.modify_run_set_status(
                experiment_name=experiment_name,
                run_name=run_name,
                status=run_metadata.RunStatus.RUNNING,
            )
        self._sql_client.commit_run(
            experiment_name=experiment_name,
            run_name=run_name,
            status=run_status,
        )
        if self._run and run_name == self._run.name:
            self._unset_run()
        self._print_urls(experiment_name=experiment_name, run_name=run_name)

    def pause_run(self, run_name: str | None = None) -> None:
        """
        Pause a running run.

        A paused run is not mutable: metrics, parameters, and artifacts can only be logged while a run is
        running. Pausing the active run deactivates it, so a surrounding ``start_run`` context does not end
        the run on exit. Call ``start_run`` with the same name to resume it.

        Pausing a run that is already paused leaves it paused.

        Args:
            run_name: The name of the run to pause. If None, the current run is paused.

        Raises:
            RuntimeError: If no experiment is set, no run is active and ``run_name`` is None, the run does
                not exist, or the run is in a terminal status.
        """
        if not self._experiment:
            raise RuntimeError("No experiment set. Please set an experiment before pausing a run.")

        if run_name:
            resolved_run_name = sql_identifier.SqlIdentifier(run_name)
        elif self._run:
            resolved_run_name = self._run.name
        else:
            raise RuntimeError("No run is active. Please start a run before pausing it.")

        status = self._lookup_run_status(self._experiment.name, resolved_run_name.identifier())
        if status is None:
            raise RuntimeError(f"Run {resolved_run_name} does not exist.")
        if status == run_metadata.RunStatus.PAUSED.value:
            if self._run and resolved_run_name == self._run.name:
                self._unset_run()
            return
        if status != run_metadata.RunStatus.RUNNING.value:
            raise RuntimeError(f"Run {resolved_run_name} cannot be paused because its status is {status}.")

        self._sql_client.modify_run_set_status(
            experiment_name=self._experiment.name,
            run_name=resolved_run_name,
            status=run_metadata.RunStatus.PAUSED,
        )
        if self._run and resolved_run_name == self._run.name:
            self._unset_run()

    def delete_run(
        self,
        run_name: str,
    ) -> None:
        """
        Delete a run.

        Args:
            run_name: The name of the run to be deleted.

        Raises:
            RuntimeError: If no experiment is set.
        """
        if not self._experiment:
            raise RuntimeError("No experiment set. Please set an experiment before deleting a run.")
        self._sql_client.drop_run(
            experiment_name=self._experiment.name,
            run_name=sql_identifier.SqlIdentifier(run_name),
        )
        if self._run and self._run.name == run_name:
            self._unset_run()

    def log_metric(
        self,
        key: str,
        value: float,
        step: int = 0,
    ) -> None:
        """
        Log a metric under the current run. If no run is active, this method will create a new run.

        Args:
            key: The name of the metric.
            value: The value of the metric.
            step: The step of the metric. Defaults to 0.
        """
        self.log_metrics(metrics={key: value}, step=step)

    def log_metrics(
        self,
        metrics: dict[str, float],
        step: int = 0,
    ) -> None:
        """
        Log metrics under the current run. If no run is active, this method will create a new run.

        Args:
            metrics: Dictionary containing metric keys and float values.
            step: The step of the metrics. Defaults to 0.

        Raises:
            snowpark.exceptions.SnowparkSQLException: If logging metrics fails due to Snowflake SQL errors,
                except for run metadata size limit errors which will issue a warning instead of raising.
        """
        run = self._get_or_start_run()
        metrics_list = []
        for key, value in metrics.items():
            metrics_list.append(entities.Metric(key, value, step))
        try:
            self._sql_client.modify_run_add_metrics(
                experiment_name=run.experiment_name,
                run_name=run.name,
                metrics=json.dumps([metric.to_dict() for metric in metrics_list]),
            )
        except snowpark.exceptions.SnowparkSQLException as e:
            if e.sql_error_code == 400003:  # EXPERIMENT_RUN_PROPERTY_SIZE_LIMIT_EXCEEDED
                run._handle_run_metadata_size_limit(e.message)
            else:
                raise

    def log_param(
        self,
        key: str,
        value: Any,
    ) -> None:
        """
        Log a parameter under the current run. If no run is active, this method will create a new run.

        Args:
            key: The name of the parameter.
            value: The value of the parameter. Values can be of any type, but will be converted to string.
        """
        self.log_params({key: value})

    def log_params(
        self,
        params: dict[str, Any],
    ) -> None:
        """
        Log parameters under the current run. If no run is active, this method will create a new run.

        Args:
            params: Dictionary containing parameter keys and values. Values can be of any type, but will be converted
                to string.

        Raises:
            snowpark.exceptions.SnowparkSQLException: If logging parameters fails due to Snowflake SQL errors,
                except for run metadata size limit errors which will issue a warning instead of raising.
        """
        run = self._get_or_start_run()
        params_list = []
        for key, value in params.items():
            params_list.append(entities.Param(key, str(value)))
        try:
            self._sql_client.modify_run_add_params(
                experiment_name=run.experiment_name,
                run_name=run.name,
                params=json.dumps([param.to_dict() for param in params_list]),
            )
        except snowpark.exceptions.SnowparkSQLException as e:
            if e.sql_error_code == 400003:  # EXPERIMENT_RUN_PROPERTY_SIZE_LIMIT_EXCEEDED
                run._handle_run_metadata_size_limit(e.message)
            else:
                raise

    def log_artifact(
        self,
        local_path: str,
        artifact_path: str | None = None,
    ) -> None:
        """
        Log an artifact or a directory of artifacts under the current run. If no run is active, this method will create
        a new run.

        Args:
            local_path: The path to the local file or directory to write.
            artifact_path: The directory within the run directory to write the artifacts to. If None, the artifacts will
                be logged in the root directory of the run.
        """
        run = self._get_or_start_run()
        for file_path, dest_artifact_path in artifact.get_put_path_pairs(local_path, artifact_path or ""):
            self._sql_client.put_artifact(
                experiment_name=run.experiment_name,
                run_name=run.name,
                artifact_path=dest_artifact_path,
                file_path=file_path,
            )

    def list_metrics(self, run_name: str | None = None) -> snowpark.DataFrame:
        """
        List metrics for runs within the current experiment.

        When a metric is logged at multiple steps, the returned value corresponds to the highest step.
        Use ``get_metric_history`` to retrieve every logged step.

        The returned DataFrame has a ``run_name`` column (str) and one float column per distinct metric name.
        Runs that did not log a given metric have ``NULL`` for that column.

        Example output::

              run_name  accuracy  loss    f1
            0 RUN_1     0.95      0.05    0.90
            1 RUN_2     0.90      0.10    NULL

        Args:
            run_name: Name of the run to list metrics from. If None, lists metrics for all runs in the current
                experiment.

        Returns:
            A Snowpark DataFrame (one row per run). Use ``.to_pandas()`` for a pandas DataFrame or
            ``.collect()`` for a list of Row objects.

        Raises:
            RuntimeError: If no experiment is currently set.
        """
        if not self._experiment:
            raise RuntimeError("No experiment set. Please use the `set_experiment` method before listing metrics.")

        if run_name:
            run_names = [run_name]
        else:
            runs = self._sql_client.show_runs_in_experiment(experiment_name=self._experiment.name)
            run_names = [r[sql_client.RUN_NAME_COL_NAME] for r in runs]

        rows = self._sql_client.show_run_metrics_in_experiment(
            experiment_name=self._experiment.name,
            run_name=sql_identifier.SqlIdentifier(run_name) if run_name else None,
        )

        return sql_client.pivot_run_attributes(self._session, rows, run_names=run_names, cast_value=float)

    def get_metric_history(
        self,
        run_name: str | None = None,
        metric_name: str | None = None,
    ) -> snowpark.DataFrame:
        """Return the full history of metrics logged under a run as a Snowpark DataFrame.

        Unlike ``list_metrics``, which collapses each metric to its highest step, this returns every
        recorded point. The result has columns ``name``, ``step``, ``value``, and ``timestamp``,
        ordered by name then step.

        Filtering and aggregation are pushed down to Snowflake::

            history = experiment.get_metric_history(run_name="RUN_A", metric_name="accuracy")
            best = history.agg(functions.max_(functions.col('"value"'))).collect()[0][0]

        Args:
            run_name: Run to query. If None, uses the currently active run.
            metric_name: Metric to filter on. If None, returns all metrics of the run.

        Returns:
            A Snowpark DataFrame. Use ``.to_pandas()`` for a pandas DataFrame or ``.collect()``
            for a list of Row objects.

        Raises:
            RuntimeError: If no experiment is set, or if no run is active and ``run_name`` is None.
        """
        if not self._experiment:
            raise RuntimeError("No experiment set. Please set an experiment before getting metric history.")

        if run_name:
            resolved_run_name = sql_identifier.SqlIdentifier(run_name)
        elif self._run:
            resolved_run_name = self._run.name
        else:
            raise RuntimeError("No run is active. Please provide a run_name or start a run.")

        history = self._sql_client.get_run_metrics_history(
            experiment_name=self._experiment.name,
            run_name=resolved_run_name,
        )
        if metric_name is not None:
            history = history.filter(functions.col('"name"') == metric_name)
        return history

    def list_params(self, run_name: str | None = None) -> snowpark.DataFrame:
        """
        List parameters for runs within the current experiment.

        The returned DataFrame has a ``run_name`` column (str) and one string column per distinct parameter name.
        Use ``.cast()`` for numeric comparisons on parameter values. Runs that did not log a given parameter
        have ``NULL`` for that column.

        Example output::

              run_name  learning_rate  batch_size  optimizer
            0 RUN_1     0.01           32          adam
            1 RUN_2     0.02           64          NULL

        Args:
            run_name: Name of the run to list parameters from. If None, lists parameters for all runs in the current
                experiment.

        Returns:
            A Snowpark DataFrame (one row per run). Use ``.to_pandas()`` for a pandas DataFrame or
            ``.collect()`` for a list of Row objects.

        Raises:
            RuntimeError: If no experiment is currently set.
        """
        if not self._experiment:
            raise RuntimeError("No experiment set. Please use the `set_experiment` method before listing parameters.")

        if run_name:
            run_names = [run_name]
        else:
            runs = self._sql_client.show_runs_in_experiment(experiment_name=self._experiment.name)
            run_names = [r[sql_client.RUN_NAME_COL_NAME] for r in runs]

        rows = self._sql_client.show_run_parameters_in_experiment(
            experiment_name=self._experiment.name,
            run_name=sql_identifier.SqlIdentifier(run_name) if run_name else None,
        )

        return sql_client.pivot_run_attributes(self._session, rows, run_names=run_names)

    def list_artifacts(
        self,
        run_name: str,
        artifact_path: str | None = None,
    ) -> list[artifact.ArtifactInfo]:
        """
        List artifacts for a given run within the current experiment.

        Args:
            run_name: Name of the run to list artifacts from.
            artifact_path: Optional subdirectory within the run's artifact directory to scope the listing.
                If None, lists from the root of the run's artifact directory.

        Returns:
            A list of artifact entries under the specified path.

        Raises:
            RuntimeError: If no experiment is currently set.
        """
        if not self._experiment:
            raise RuntimeError("No experiment set. Please set an experiment before listing artifacts.")

        return self._sql_client.list_artifacts(
            experiment_name=self._experiment.name,
            run_name=sql_identifier.SqlIdentifier(run_name),
            artifact_path=artifact_path or "",
        )

    def download_artifacts(
        self,
        run_name: str,
        artifact_path: str | None = None,
        target_path: str | None = None,
    ) -> None:
        """
        Download artifacts from a run to a local directory.

        Args:
            run_name: Name of the run to download artifacts from.
            artifact_path: Optional path to file or subdirectory within the run's artifact directory to download.
                If None, downloads all artifacts from the root of the run's artifact directory.
            target_path: Optional local directory to download files into. If None, downloads into the
                current working directory.

        Raises:
            RuntimeError: If no experiment is currently set.
        """
        if not self._experiment:
            raise RuntimeError("No experiment set. Please set an experiment before downloading artifacts.")

        artifacts = self.list_artifacts(run_name=run_name, artifact_path=artifact_path or "")
        for relative_path, local_dir in artifact.get_download_path_pairs(artifacts, target_path or ""):
            self._sql_client.get_artifact(
                experiment_name=self._experiment.name,
                run_name=sql_identifier.SqlIdentifier(run_name),
                artifact_path=relative_path,
                target_path=local_dir,
            )

    def set_live_logging_status(self, enabled: bool) -> None:
        """
        Enable or disable live logging. When enabled, stdout and stderr are captured and logged to persistent storage.

        Args:
            enabled: If True, enables live logging. If False, disables it.

        Raises:
            RuntimeError: If called from outside of Snowpark Container Services (SPCS).
        """
        if env_utils.get_execution_context() != "SPCS":
            raise RuntimeError("Live logging is only supported in Snowpark Container Services (SPCS).")

        self._live_logging_enabled = enabled
        if enabled and self._run:
            self._patch_stdout_and_stderr()
        if not enabled:
            self._unpatch_stdout_and_stderr()

    def _get_or_set_experiment(self) -> entities.Experiment:
        if self._experiment:
            return self._experiment
        return self.set_experiment(experiment_name=DEFAULT_EXPERIMENT_NAME)

    def _get_or_start_run(self) -> entities.Run:
        if self._run:
            return self._run
        return self.start_run()

    def _resume_run(self, experiment: entities.Experiment, run_name: str, *, set_active: bool = True) -> bool:
        """Resume an existing running or paused run.

        A running run is left running. A paused run is set back to running. When ``set_active`` is true, the
        resumed run becomes the active run.

        Args:
            experiment: Experiment that contains the run.
            run_name: Name of the run to resume.
            set_active: If true, make the resumed run the active run.

        Returns:
            True when a run with this name was resumed. False when no such run exists.

        Raises:
            RuntimeError: When the run exists in a terminal status.
        """
        existing_status = self._lookup_run_status(experiment.name, run_name)
        if existing_status is None:
            return False

        resolved_run_name = sql_identifier.SqlIdentifier(run_name)
        if existing_status == run_metadata.RunStatus.PAUSED.value:
            self._sql_client.modify_run_set_status(
                experiment_name=experiment.name,
                run_name=resolved_run_name,
                status=run_metadata.RunStatus.RUNNING,
            )
        elif existing_status != run_metadata.RunStatus.RUNNING.value:
            raise RuntimeError(f"Run {run_name} exists but cannot be resumed because its status is {existing_status}.")

        if set_active:
            self._set_run(
                entities.Run(
                    experiment_tracking=self,
                    experiment_name=experiment.name,
                    run_name=resolved_run_name,
                )
            )
        return True

    def _lookup_run_status(self, experiment_name: sql_identifier.SqlIdentifier, run_name: str) -> str | None:
        """Return the status of a run, or None when no run matches ``run_name``.

        Args:
            experiment_name: Name of the experiment to search.
            run_name: Run name or LIKE pattern passed to SHOW RUNS.

        Returns:
            The run status, or None when no run matches.
        """
        runs = self._sql_client.show_runs_in_experiment(experiment_name=experiment_name, like=run_name)
        if not runs:
            return None
        metadata = json.loads(runs[0][sql_client.RUN_METADATA_COL_NAME])
        return str(metadata["status"])

    def _generate_run_name(self, experiment: entities.Experiment) -> sql_identifier.SqlIdentifier:
        generator = hrid_generator.HRID16()
        existing_runs = self._sql_client.show_runs_in_experiment(experiment_name=experiment.name)
        existing_run_names = [row[sql_client.RUN_NAME_COL_NAME] for row in existing_runs]
        for _ in range(1000):
            run_name = generator.generate()[1]
            if run_name not in existing_run_names:
                return sql_identifier.SqlIdentifier(run_name)
        raise RuntimeError("Random run name generation failed.")

    def _update_database_and_schema(
        self, database_name: sql_identifier.SqlIdentifier, schema_name: sql_identifier.SqlIdentifier
    ) -> None:
        self._database_name = database_name
        self._schema_name = schema_name
        self._sql_client = sql_client.ExperimentTrackingSQLClient(
            session=self._session,
            database_name=database_name,
            schema_name=schema_name,
        )

    def _print_urls(
        self,
        experiment_name: sql_identifier.SqlIdentifier,
        run_name: sql_identifier.SqlIdentifier,
        scheme: str = "https",
        host: str = "app.snowflake.com",
    ) -> None:
        experiment_url = (
            f"{scheme}://{host}/_deeplink/#/experiments"
            f"/databases/{quote(str(self._database_name))}"
            f"/schemas/{quote(str(self._schema_name))}"
            f"/experiments/{quote(str(experiment_name))}"
        )
        run_url = experiment_url + f"/runs/{quote(str(run_name))}"
        sys.stdout.write(f"🏃 View run {run_name} at: {run_url}\n")
        sys.stdout.write(f"🧪 View experiment at: {experiment_url}\n")

    def _set_run(self, run: entities.Run) -> None:
        self._run = run
        self._patch_stdout_and_stderr()

    def _unset_run(self) -> None:
        self._run = None
        self._unpatch_stdout_and_stderr()

    def _try_patch_ipython_showtraceback(
        self, stderr_logger: experiment_logging.ExperimentLogger
    ) -> tuple[Any, Callable[..., None] | None]:
        try:
            from IPython import get_ipython

            ip = get_ipython()
            if ip:
                original_showtraceback = ip._showtraceback

                def _patched_showtraceback(
                    etype: type[BaseException],
                    evalue: BaseException | None,
                    stb: list[str],
                ) -> None:
                    try:
                        text = ip.InteractiveTB.stb2text(stb)
                        stderr_logger.write(text)
                        stderr_logger.flush()
                    except Exception:
                        pass
                    if original_showtraceback is not None:  # for mypy
                        original_showtraceback(etype, evalue, stb)

                ip._showtraceback = _patched_showtraceback

                return ip, original_showtraceback

        except Exception:
            pass  # Never let IPython patching break logging setup

        return None, None

    def _try_log_exception(
        self,
        exc_type: type[BaseException],
        exc_value: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Append a traceback to the stderr logger before unpatching.

        On exception, `Run.__exit__` ends the run and restores `sys.stderr` before the
        interpreter prints the traceback for the exception, so the default traceback path
        never reaches the stderr logger.

        Args:
            exc_type: The type of the exception.
            exc_value: The value of the exception.
            exc_tb: The traceback of the exception.
        """
        if self._logging_context is None:
            return
        ip = self._logging_context.ipython_instance
        if ip:
            try:
                stb = ip.InteractiveTB.structured_traceback(exc_type, exc_value, exc_tb)
                text = ip.InteractiveTB.stb2text(stb)
                self._logging_context.stderr_logger.write(text)
                self._logging_context.stderr_logger.flush()
                return
            except Exception:
                pass
        err_msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        self._logging_context.stderr_logger.write(err_msg)
        self._logging_context.stderr_logger.flush()

    def _patch_stdout_and_stderr(self) -> None:
        if not self._live_logging_enabled:
            return

        if self._logging_context:
            return  # already patched

        assert self._experiment is not None and self._run is not None  # for mypy
        stdout_logger, stderr_logger, stdout_ctx, stderr_ctx = None, None, None, None  # for exception handling
        ip: Any = None
        original_showtraceback: Callable[..., None] | None = None
        try:
            exp_id = self._sql_client.get_experiment_id(self._experiment.name)
            run_id = self._sql_client.get_run_id(
                experiment_name=self._experiment.name,
                run_name=self._run.name,
            )
            stdout_logger = experiment_logging.ExperimentLogger(exp_id=exp_id, run_id=run_id, stream="STDOUT")
            stderr_logger = experiment_logging.ExperimentLogger(exp_id=exp_id, run_id=run_id, stream="STDERR")
            stdout_ctx = contextlib.redirect_stdout(tee.OutputTee(sys.stdout, stdout_logger))
            stderr_ctx = contextlib.redirect_stderr(tee.OutputTee(sys.stderr, stderr_logger))
            stdout_ctx.__enter__()
            stderr_ctx.__enter__()

            ip, original_showtraceback = self._try_patch_ipython_showtraceback(stderr_logger)

            self._logging_context = experiment_logging.ExperimentLoggingContext(
                stdout_logger=stdout_logger,
                stderr_logger=stderr_logger,
                stdout_ctx=stdout_ctx,
                stderr_ctx=stderr_ctx,
                ipython_instance=ip,
                original_showtraceback=original_showtraceback,
            )

        except Exception as e:
            if ip:
                ip._showtraceback = original_showtraceback
            if stdout_ctx:
                stdout_ctx.__exit__(None, None, None)
            if stderr_ctx:
                stderr_ctx.__exit__(None, None, None)
            if stdout_logger:
                stdout_logger.close()
            if stderr_logger:
                stderr_logger.close()
            self._logging_context = None
            raise RuntimeError(
                "Failed to patch stdout and stderr for experiment logging. "
                "To disable live logging, call experiment.set_live_logging_status(False)."
            ) from e

    def _unpatch_stdout_and_stderr(self) -> None:
        if self._logging_context:
            if self._logging_context.ipython_instance:
                self._logging_context.ipython_instance._showtraceback = self._logging_context.original_showtraceback
            self._logging_context.stdout_ctx.__exit__(None, None, None)
            self._logging_context.stderr_ctx.__exit__(None, None, None)
            self._logging_context.stdout_logger.close()
            self._logging_context.stderr_logger.close()
            self._logging_context = None
