from typing import List, NamedTuple, Optional

from kfp import dsl
from kfp_components.utils.consts import AUTOML_IMAGE  # pyright: ignore[reportMissingImports]


@dsl.component(
    base_image=AUTOML_IMAGE,  # noqa: E501
    install_kfp_package=False,
)
def autogluon_timeseries_models_training(
    target: str,
    id_column: str,
    timestamp_column: str,
    train_data_path: str,
    test_data: dsl.Input[dsl.Dataset],
    top_n: int,
    workspace_path: str,
    pipeline_name: str,
    run_id: str,
    models_artifact: dsl.Output[dsl.Model],
    extra_train_data_path: str,
    html_artifact: dsl.Output[dsl.HTML],
    experiment_notebook: dsl.Output[dsl.Artifact],
    component_status: dsl.Output[dsl.Artifact],
    uses_synthetic_id: bool = False,
    sample_rows: str = "[]",
    sampling_config: Optional[dict] = None,
    split_config: Optional[dict] = None,
    prediction_length: int = 1,
    known_covariates_names: Optional[List[str]] = None,
    preset: str = "speed",
    eval_metric: str = "mean_absolute_scaled_error",
    run_name: str = "",
    test_data_bucket_name: str = "",
    test_data_file_key: str = "",
    train_data_secret_name: str = "",
    train_data_bucket_name: str = "",
    train_data_file_key: str = "",
    freq: str = "",
) -> NamedTuple(
    "outputs",
    top_models=List[str],
    predictor_path=str,
    eval_metric=str,
    model_config=dict,
    best_model_name=str,
):
    """Train, select, and full-refit top N AutoGluon timeseries models.

    This component combines model generation and full-refit into one step to avoid
    pipeline-level ``ParallelFor``. It trains multiple AutoGluon TimeSeries models on
    the selection training data, ranks them on the test set, then sequentially refits
    the unique base dependencies of the top N models on full train data (selection
    split + extra split). Selected ensembles retain their learned weights and
    dependency configurations; shared dependencies are trained only once.

    Refit outputs for all selected models are written under one ``models_artifact``,
    and a ranked HTML leaderboard is written to ``html_artifact``.

    Args:
        target: Name of the target column to forecast.
        id_column: Name of the column identifying each time series (item_id).
        timestamp_column: Name of the timestamp/datetime column.
        freq: Optional pandas frequency (e.g. "D"). Empty uses AutoGluon's inference for regular data
            or infers a shared grid from gaps in the full training data. A grid inferred from gaps
            must preserve observed timestamps; other frequencies allow AutoGluon resampling.
        train_data_path: Path to the selection training Parquet file.
        test_data: Test dataset artifact for evaluation.
        top_n: Number of top models to select for full refit.
        workspace_path: Workspace directory where predictor will be saved.
        pipeline_name: Pipeline name used in generated notebook placeholders.
        run_id: Pipeline run id used in generated notebook placeholders.
        train_data_secret_name: Kubernetes secret name for S3 credentials used by the pipeline.
        train_data_bucket_name: S3 bucket containing the training dataset.
        train_data_file_key: S3 object key for the training dataset.
        models_artifact: Combined output artifact containing all refitted models.
        extra_train_data_path: Path to extra train split for full refit.
        html_artifact: Output HTML artifact containing the ranked leaderboard page.
        experiment_notebook: Output artifact containing the run-level experiment launcher notebook.
        component_status: Output artifact containing stage-level progress tracking for this component.
        uses_synthetic_id: True if the loader injected a synthetic ID column for two-column datasets.
        sample_rows: Sample rows JSON string used in generated notebook placeholders.
        sampling_config: Optional sampling config stored in artifact metadata.
        split_config: Optional split config stored in artifact metadata.
        prediction_length: Forecast horizon (number of timesteps).
        known_covariates_names: Optional list of known covariate column names.
        preset: Training quality tier. ``"speed"`` (default, AutoGluon ``medium_quality``),
            ``"balanced"`` (AutoGluon ``high_quality``), or ``"quality"`` (two-hour
            selection budget with AutoGluon ``best_quality``).
        eval_metric: Metric for model ranking (e.g. ``"mean_absolute_scaled_error"``,
            ``"weighted_quantile_loss"``). Defaults to ``"mean_absolute_scaled_error"``.
            Legacy uppercase acronyms (e.g. ``"MASE"``) are accepted and normalized to snake_case.
        run_name: Per-execution MLflow run name recorded as a tag on child runs. Falls
            back to ``pipeline_name`` when empty.
        test_data_bucket_name: Optional S3 bucket for user-provided external test data.
        test_data_file_key: Optional S3 object key for user-provided external test data.

    MLflow logging:
        When the platform injects ``KFP_MLFLOW_CONFIG``, results are logged to MLflow
        incrementally: the parent run is opened before the refit loop and each refitted
        model becomes a nested child run as it finishes, with parent aggregates plus
        best-model registration finalized at the end. ``TimeSeriesPredictor`` has no
        callback API, so there is no live per-candidate streaming during ``fit()``. All
        MLflow work is best-effort and never fails training.

    Returns:
        NamedTuple: top_models list, predictor_path, eval_metric, model_config.
    """
    import json
    import logging
    import time
    from pathlib import Path

    import pandas as pd
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
    from autogluon.timeseries.metrics import AVAILABLE_METRICS, METRIC_ALIASES
    from kfp_components.components.training.automl.shared.component_status import ComponentStatusTracker
    from kfp_components.components.training.automl.shared.run_status import shared_automl_dir

    logger = logging.getLogger(__name__)

    from kfp_components.components.training.automl.shared.back_testing import (
        build_back_testing_json,
        filter_finite_metrics,
    )
    from kfp_components.components.training.automl.shared.back_testing_charts import (
        notebook_backtest_charts_source,
    )
    from kfp_components.components.training.automl.shared.timeseries_frequency import (
        MAX_GAP_EXPANSION,
        infer_frequency_from_gaps,
        validate_frequency_expansion,
        validate_frequency_grid,
    )
    from kfp_components.components.training.automl.shared.timeseries_notebook_utils import (
        build_predict_sample_artifact,
        notebook_timeseries_sample_helpers_source,
    )

    status = ComponentStatusTracker(component_status.path, "autogluon_timeseries_models_training")
    with status:
        status.set_metadata(display_name="Timeseries Models Training Status")
        component_status.metadata["display_name"] = "Timeseries Models Training Status"
        TOP_N_MAX = 7
        VALID_PRESETS = {"speed", "balanced", "quality"}
        # high_quality uses the best_quality model set with one validation window.
        # best_quality adds multi-window backtests.
        PRESET_AG_NAMES = {"speed": "medium_quality", "balanced": "high_quality", "quality": "best_quality"}
        PRESET_TIME_LIMITS = {"speed": 10 * 60, "balanced": 60 * 60, "quality": 120 * 60}
        # Pretrained foundation models. Toto2 is a distinct AutoGluon 1.6 model and is not covered by Toto.
        EXCLUDED_MODEL_TYPES = ["Chronos", "Toto", "Chronos2", "Toto2"]

        # Normalize eval_metric to snake_case; accept legacy uppercase acronyms (e.g. "MASE") for back-compat.
        _acronym_to_snake = {acronym: snake for snake, acronym in METRIC_ALIASES.items()}
        eval_metric = _acronym_to_snake.get(eval_metric, eval_metric)

        # Input validation
        if preset not in VALID_PRESETS:
            raise ValueError(f"preset must be one of {VALID_PRESETS}; got {preset!r}.")
        for param, value in (
            ("target", target),
            ("id_column", id_column),
            ("timestamp_column", timestamp_column),
            ("train_data_path", train_data_path),
            ("workspace_path", workspace_path),
            ("eval_metric", eval_metric),
        ):
            if not isinstance(value, str) or not value.strip():
                raise TypeError(f"{param} must be a non-empty string.")
        if eval_metric not in METRIC_ALIASES:
            raise ValueError(f"eval_metric must be one of {sorted(METRIC_ALIASES)}; got {eval_metric!r}.")
        # Scorer metadata restores natural values, including legitimately signed diagnostics.
        metric_directions = {}
        for name, scorer_cls in AVAILABLE_METRICS.items():
            name = _acronym_to_snake.get(name, name)
            scorer = scorer_cls()
            metric_directions[name] = "higher_is_better" if scorer.greater_is_better_internal else "lower_is_better"
            if scorer.evaluate_only:
                metric_directions[name] = "diagnostic"
        metric_export_metadata = {
            "metrics_convention": "natural_v1",
            "metric_directions": metric_directions,
        }
        metric_direction = metric_directions[eval_metric]
        if not isinstance(top_n, int):
            raise TypeError("top_n must be an integer.")
        if top_n <= 0 or top_n > TOP_N_MAX:
            raise ValueError(f"top_n must be an integer in the range (0, {TOP_N_MAX}]; got {top_n}.")
        if not isinstance(prediction_length, int):
            raise TypeError("prediction_length must be an integer.")
        if prediction_length <= 0:
            raise ValueError("prediction_length must be greater than 0.")
        if known_covariates_names is not None:
            if not isinstance(known_covariates_names, list) or any(
                (not isinstance(v, str) or not v.strip()) for v in known_covariates_names
            ):
                raise TypeError("known_covariates_names must be a list of non-empty strings or None.")
        for param, value in (
            ("pipeline_name", pipeline_name),
            ("run_id", run_id),
            ("extra_train_data_path", extra_train_data_path),
        ):
            if not isinstance(value, str) or not value.strip():
                raise TypeError(f"{param} must be a non-empty string.")
        if not isinstance(sample_rows, str):
            raise TypeError("sample_rows must be a string.")
        if models_artifact is not None and not hasattr(models_artifact, "path"):
            raise TypeError("models_artifact must be a KFP output artifact or None.")
        if not hasattr(component_status, "path"):
            raise TypeError("component_status must be a KFP output artifact.")
        if not hasattr(models_artifact, "path"):
            raise TypeError("models_artifact must be a KFP output artifact.")
        if sampling_config is not None and not isinstance(sampling_config, dict):
            raise TypeError("sampling_config must be a dictionary or None.")
        if split_config is not None and not isinstance(split_config, dict):
            raise TypeError("split_config must be a dictionary or None.")
        sampling_config = sampling_config or {}
        split_config = split_config or {}
        if not isinstance(freq, str):
            raise ValueError("freq must be a string.")
        effective_freq = freq.strip() or None
        if effective_freq is not None:
            try:
                offset = pd.tseries.frequencies.to_offset(effective_freq)
                if offset.n <= 0:
                    raise ValueError("Frequency must be positive.")
                effective_freq = offset.freqstr
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"freq {freq!r} is not a valid positive pandas frequency.") from exc
        time_limit = PRESET_TIME_LIMITS[preset]

        def load_timeseries(path, **read_options):
            data = pd.read_parquet(path, **read_options)
            # The loader writes naive timestamps. Also normalize tz-aware Parquet
            # supplied by direct callers to the naive UTC timestamps AutoGluon needs.
            data[timestamp_column] = pd.to_datetime(data[timestamp_column], utc=True).dt.tz_localize(None)
            return TimeSeriesDataFrame.from_data_frame(data, id_column=id_column, timestamp_column=timestamp_column)

        train_ts = load_timeseries(train_data_path)
        test_ts = load_timeseries(test_data.path)
        logger.info(
            "Train TimeSeriesDataFrame: %s rows, %s items; test: %s rows, %s items",
            len(train_ts),
            train_ts.num_items,
            len(test_ts),
            test_ts.num_items,
        )

        def load_training_timestamps(selection_data):
            # Only the cadence is needed before selection. Read features once, at refit.
            extra_keys = load_timeseries(extra_train_data_path, columns=[id_column, timestamp_column])
            return TimeSeriesDataFrame(pd.concat([selection_data.iloc[:, :0], extra_keys]))

        def infer_training_frequency(data):
            try:
                return data.infer_frequency(num_items=None, raise_if_irregular=True), "inferred"
            except ValueError:
                gap_freq = infer_frequency_from_gaps(data)
                logger.warning(
                    "Strict frequency inference failed; inferred freq=%r from timestamp gaps. "
                    "Set freq explicitly to override this heuristic.",
                    gap_freq,
                )
                return gap_freq, "gaps"

        def resample(data, value, name):
            started = time.perf_counter()
            result = data.convert_frequency(value)
            logger.info(
                "Resampled %s to freq=%r: %s -> %s rows in %.3f seconds",
                name,
                value,
                len(data),
                len(result),
                time.perf_counter() - started,
            )
            return result

        def prepare_holdout(data, value, source):
            # Match AutoGluon: resampling an already regular index can shift its timestamps.
            if data.infer_frequency(num_items=None) != value:
                if source == "gaps":
                    validate_frequency_grid(data, value, name="test data")
                else:
                    validate_frequency_expansion(data, value, name="test data")
                data = resample(data, value, "test data")
            required_periods = prediction_length + 1
            for item_id, periods in data.num_timesteps_per_item().items():
                if periods < required_periods:
                    raise ValueError(
                        f"Series {item_id!r} in test data has {periods} periods at frequency {value!r}; "
                        f"requires at least {required_periods} periods (prediction_length={prediction_length} "
                        "plus one history period)."
                    )
            return data

        # Create predictor path in workspace
        predictor_path = Path(workspace_path) / "timeseries_predictor"

        status.record("model_selection", "started")
        frequency_source = "explicit"
        if effective_freq is None:
            frequency_source = "inferred"
            try:
                effective_freq = train_ts.infer_frequency(num_items=None, raise_if_irregular=True)
            except ValueError:
                train_keys = load_training_timestamps(train_ts)
                effective_freq, frequency_source = infer_training_frequency(train_keys)
                del train_keys
                if frequency_source == "gaps":
                    validate_frequency_grid(train_ts, effective_freq, name="selection training data")
                else:
                    validate_frequency_expansion(train_ts, effective_freq, name="selection training data")
        else:
            train_keys = load_training_timestamps(train_ts)
            if train_keys.infer_frequency(num_items=None) != effective_freq:
                validate_frequency_expansion(train_keys, effective_freq, name="full training data")
            del train_keys
            if train_ts.infer_frequency(num_items=None) != effective_freq:
                validate_frequency_expansion(train_ts, effective_freq, name="selection training data")

        status.record(
            "model_selection",
            "started",
            message={"level": "info", "text": f"Using frequency {effective_freq!r} (source: {frequency_source})."},
            metrics={"freq": effective_freq, "frequency_source": frequency_source},
        )
        test_ts = prepare_holdout(test_ts, effective_freq, frequency_source)

        # Create TimeSeriesPredictor
        predictor = TimeSeriesPredictor(
            freq=effective_freq,
            prediction_length=prediction_length,
            target=target,
            eval_metric=eval_metric,
            path=str(predictor_path),
            verbosity=2,
            known_covariates_names=known_covariates_names,
        )

        logger.info(
            "Timeseries selection: training (preset=%s, time_limit=%ss, prediction_length=%s)...",
            preset,
            time_limit,
            prediction_length,
        )
        # Accumulates only the model-fitting call durations (selection fit + refit loop) for the
        # parent metric, excluding leaderboard, evaluation, notebook and logging overhead.
        total_fit_time_seconds = 0.0
        fit_start_time = time.perf_counter()
        try:
            predictor.fit(
                train_data=train_ts,
                presets=PRESET_AG_NAMES[preset],
                time_limit=time_limit,
                excluded_model_types=EXCLUDED_MODEL_TYPES,
            )
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            raise ValueError(f"TimeSeriesPredictor training failed: {str(e)}") from e
        total_fit_time_seconds += time.perf_counter() - fit_start_time

        try:
            leaderboard = predictor.leaderboard(test_ts)
        except Exception as e:
            logger.error(f"Leaderboard generation failed: {str(e)}")
            raise ValueError(f"Failed to generate leaderboard: {str(e)}") from e

        if top_n > len(leaderboard):
            raise ValueError(
                f"top_n must be less than or equal to number_of_models_trained ({len(leaderboard)}); got {top_n}."
            )

        top_models = leaderboard.head(top_n)["model"].values.tolist()
        from kfp_components.components.training.automl.shared.timeseries_refit import TimeSeriesRefitPlan

        refit_plan = TimeSeriesRefitPlan(predictor, top_models, time_limit)
        # Refit is a separate stage, so give it one preset-sized budget in total,
        # divided between unique base configurations, including ensemble dependencies.
        refit_time_limit = refit_plan.time_limit_per_model
        status.record(
            "model_selection",
            "completed",
            metrics={
                "top_n": top_n,
                "selected_models": top_models,
                "refit_base_models": list(refit_plan.base_models),
                "refit_time_limit_per_model_seconds": refit_time_limit,
            },
        )
        logger.info(
            "Timeseries selection done: top_%s=%s best_score_test=%s",
            top_n,
            top_models,
            leaderboard.iloc[0]["score_test"],
        )

        # Create model config
        model_config = {
            "prediction_length": prediction_length,
            "eval_metric": eval_metric,
            "target": target,
            "id_column": id_column,
            "timestamp_column": timestamp_column,
            "presets": preset,
            "time_limit": time_limit,
            "refit_time_limit_per_model": refit_time_limit,
            "refit_base_models": list(refit_plan.base_models),
            "known_covariates_names": known_covariates_names or [],
            "num_models_trained": len(leaderboard),
        }

        sample_row_list = json.loads(sample_rows or "[]")
        if not isinstance(sample_row_list, list):
            raise ValueError("sample_rows must be a JSON list.")

        def retrieve_pipeline_name(name: str) -> str:
            if not name:
                return name
            trimmed_name = name.rstrip("-")
            if "-" not in trimmed_name:
                return trimmed_name
            tokens = trimmed_name.split("-")
            return "-".join(tokens[:-1]) if len(tokens) > 1 else tokens[0]

        pipeline_name_trimmed = retrieve_pipeline_name(pipeline_name)
        model_names_full = []
        models_metadata = []
        failed_models = []

        status.record("refit_and_evaluate", "started")

        extra_train_ts_df = TimeSeriesDataFrame.from_path(
            path=extra_train_data_path,
            id_column=id_column,
            timestamp_column=timestamp_column,
        )
        full_train_ts_df = TimeSeriesDataFrame(pd.concat([train_ts, extra_train_ts_df], axis=0))
        del extra_train_ts_df, train_ts
        if not full_train_ts_df.index.is_monotonic_increasing:
            full_train_ts_df = full_train_ts_df.sort_index()

        def replace_placeholder_in_notebook(notebook, replacements):
            for cell in notebook.get("cells", []):
                if cell.get("cell_type") != "code":
                    continue
                new_source = []
                src = cell.get("source", [])
                if isinstance(src, str):
                    src = [src]
                for line in src:
                    for placeholder, value in replacements.items():
                        line = line.replace(placeholder, value)
                    new_source.append(line)
                cell["source"] = new_source
            return notebook

        def _dtype_to_datatype(dtype) -> str:
            name = str(dtype).lower()
            match name:
                case _ if "bool" in name:
                    return "boolean"
                case _ if "int" in name:
                    return "integer"
                case _ if "float" in name:
                    return "number"
                case _:
                    return "string"

        def _build_timeseries_inference_block():
            try:
                covariates = known_covariates_names or []

                def _cov_datatype(col):
                    return (
                        _dtype_to_datatype(full_train_ts_df[col].dtype) if col in full_train_ts_df.columns else "string"
                    )

                instance_fields = []
                sample_instance = {}
                if not uses_synthetic_id:
                    instance_fields.append({"name": id_column, "datatype": "string", "role": "id", "required": True})
                    sample_instance[id_column] = "<string>"
                instance_fields.append(
                    {"name": timestamp_column, "datatype": "string", "role": "timestamp", "required": True}
                )
                sample_instance[timestamp_column] = "<string>"
                instance_fields.append({"name": target, "datatype": "number", "role": "target", "required": True})
                sample_instance[target] = "<number>"
                for col in covariates:
                    dt = _cov_datatype(col)
                    instance_fields.append({"name": col, "datatype": dt, "role": "known_covariate", "required": True})
                    sample_instance[col] = f"<{dt}>"

                schema = {
                    "protocol": "v1_json",
                    "prediction_length": prediction_length,
                    "instances": {"required": True, "fields": instance_fields},
                }
                payload = {"instances": [sample_instance]}

                if covariates:
                    cov_fields = []
                    sample_cov = {}
                    if not uses_synthetic_id:
                        cov_fields.append({"name": id_column, "datatype": "string", "role": "id", "required": True})
                        sample_cov[id_column] = "<string>"
                    cov_fields.append(
                        {"name": timestamp_column, "datatype": "string", "role": "timestamp", "required": True}
                    )
                    sample_cov[timestamp_column] = "<string>"
                    for col in covariates:
                        dt = _cov_datatype(col)
                        cov_fields.append({"name": col, "datatype": dt, "role": "known_covariate", "required": True})
                        sample_cov[col] = f"<{dt}>"
                    schema["known_covariates"] = {"required": True, "fields": cov_fields}
                    payload["known_covariates"] = [sample_cov]

                return {"input_data_schema": schema, "sample_payload": payload}
            except Exception as e:
                logger.warning("Could not build inference block; skipping: %s", e)
                return None

        ts_inference_block = _build_timeseries_inference_block()

        # In the default path, detect the refit cadence independently as AutoGluon did
        # before freq was exposed. The gap path already resolved it from both splits.
        refit_freq, refit_frequency_source = effective_freq, frequency_source
        if frequency_source == "inferred":
            refit_freq, refit_frequency_source = infer_training_frequency(full_train_ts_df)
        # Reuse the converted panel across all refits and backtest windows.
        if refit_frequency_source == "gaps":
            validate_frequency_expansion(
                full_train_ts_df, refit_freq, name="full training data", max_expansion=MAX_GAP_EXPANSION
            )
            full_train_ts_df = resample(full_train_ts_df, refit_freq, "full training data")
        elif refit_frequency_source == "explicit" and full_train_ts_df.infer_frequency(num_items=None) != refit_freq:
            validate_frequency_expansion(full_train_ts_df, refit_freq, name="full training data")
            full_train_ts_df = resample(full_train_ts_df, refit_freq, "full training data")

        if refit_freq != effective_freq:
            # Apply the new cadence to the original observations, including any rows
            # aggregated for selection. Reload only when the cadences differ.
            test_ts = prepare_holdout(load_timeseries(test_data.path), refit_freq, refit_frequency_source)
            model_config["selection_freq"] = effective_freq
        model_config.update(freq=refit_freq, frequency_source=refit_frequency_source)

        # Open the MLflow parent run around the refit loop so each model is logged as a
        # nested child run the moment it finishes (incremental updates). TimeSeriesPredictor
        # has no callback API, so there is no live per-candidate streaming during fit().
        # Best-effort: a disabled logger is a no-op. Entered via ExitStack to avoid
        # re-indenting the loop; closed just before status recording below.
        from contextlib import ExitStack, suppress

        from kfp_components.components.training.automl.shared.mlflow_tracking import (
            experiment_run_logger,
        )

        # Fall back to the pipeline name when no per-run name was provided, so the parent
        # MLflow run (and its experiment, on the create path) is named instead of anonymous.
        effective_run_name = run_name or pipeline_name

        mlflow_stack = ExitStack()
        try:
            run_logger = mlflow_stack.enter_context(
                experiment_run_logger(
                    task_type="time_series",
                    eval_metric=eval_metric,
                    run_name=effective_run_name,
                    metric_direction=metric_direction,
                    metrics_convention="natural_v1",
                )
            )
            # Non-secret dataset identity for the parent run; credentials stay in the K8s secret.
            dataset_uri = f"s3://{train_data_bucket_name}/{train_data_file_key}" if train_data_bucket_name else ""
            test_dataset_uri = f"s3://{test_data_bucket_name}/{test_data_file_key}" if test_data_bucket_name else ""
            run_logger.log_header(
                pipeline_name=pipeline_name,
                kfp_run_id=run_id,
                kfp_run_name=effective_run_name,
                preset=preset,
                top_n=top_n,
                data_config={"sampling_config": sampling_config, "split_config": split_config},
                dataset_uri=dataset_uri,
                test_dataset_uri=test_dataset_uri,
            )

            for model_name in top_models:
                try:
                    model_name_full = f"{model_name}_FULL"
                    output_path = Path(models_artifact.path) / model_name_full
                    output_path.mkdir(parents=True, exist_ok=True)
                    predictor_output = output_path / "predictor"

                    refit_plan.fit_base_models(
                        model_name,
                        train_data=full_train_ts_df,
                        path=Path(workspace_path) / "timeseries_refit",
                        predictor_kwargs={
                            "freq": refit_freq,
                            "prediction_length": prediction_length,
                            "target": target,
                            "eval_metric": eval_metric,
                            "verbosity": 2,
                            "known_covariates_names": known_covariates_names,
                        },
                    )
                    predictor_refit = refit_plan.export(model_name, predictor_output)
                    evaluation_started = time.perf_counter()
                    metrics = predictor_refit.evaluate(
                        test_ts, model=model_name, metrics=list(AVAILABLE_METRICS.keys())
                    )
                    logger.info(
                        "Test evaluation for %s took %.3f seconds",
                        model_name_full,
                        time.perf_counter() - evaluation_started,
                    )
                    # Normalize signs once, before exporting or tracking; keep canonical snake_case keys.
                    metrics_dict = {_acronym_to_snake.get(k, k): v for k, v in filter_finite_metrics(metrics).items()}

                    if eval_metric not in metrics_dict:
                        raise ValueError(
                            f"Eval metric '{eval_metric}' was NaN/Inf for model '{model_name_full}' "
                            "and was dropped from metrics. Cannot produce a valid leaderboard entry."
                        )

                    # Save additional metadata about the selected model
                    predictor_metadata = {
                        **metric_export_metadata,
                        "model_name": model_name_full,
                        "base_model": model_name,
                        "prediction_length": prediction_length,
                        "eval_metric": eval_metric,
                        "target": target,
                        "id_column": id_column,
                        "timestamp_column": timestamp_column,
                        "known_covariates_names": known_covariates_names or [],
                        "uses_synthetic_id": uses_synthetic_id,
                        **refit_plan.metadata(model_name),
                    }
                    predictor_output.mkdir(parents=True, exist_ok=True)
                    with (predictor_output / "predictor_metadata.json").open("w", encoding="utf-8") as f:
                        json.dump(predictor_metadata, f, indent=2)

                    metrics_path = output_path / "metrics"
                    metrics_path.mkdir(parents=True, exist_ok=True)
                    with (metrics_path / "metrics.json").open("w", encoding="utf-8") as f:
                        json.dump(metrics_dict, f, indent=2)

                    back_testing_available = False
                    try:
                        back_testing_payload = build_back_testing_json(
                            predictor_refit,
                            model_name=model_name,
                            model_name_full=model_name_full,
                            train_data=full_train_ts_df,
                            eval_metric=eval_metric,
                            target=target,
                            id_column=id_column,
                            timestamp_column=timestamp_column,
                            prediction_length=prediction_length,
                            metrics=list(AVAILABLE_METRICS.keys()),
                        )
                        serialization_started = time.perf_counter()
                        with (metrics_path / "back_testing.json").open("w", encoding="utf-8") as f:
                            json.dump(back_testing_payload, f, indent=2)
                        logger.info(
                            "Backtest serialization for %s took %.3f seconds",
                            model_name_full,
                            time.perf_counter() - serialization_started,
                        )
                        back_testing_available = True
                    except Exception as backtest_exc:
                        logger.warning(
                            "Could not generate back_testing.json for model %r: %s. Skipping backtest artifact.",
                            model_name_full,
                            backtest_exc,
                        )

                    notebook_file = "timeseries_notebook.ipynb"
                    with (shared_automl_dir() / "notebook_templates" / notebook_file).open("r", encoding="utf-8") as f:
                        notebook = json.load(f)
                    predict_sample = build_predict_sample_artifact(
                        predictor_refit,
                        sample_row_list,
                        id_column,
                        timestamp_column,
                        known_covariates_names,
                    )
                    replacements = {
                        "<REPLACE_RUN_ID>": run_id,
                        "<REPLACE_PIPELINE_NAME>": pipeline_name_trimmed,
                        "<REPLACE_MODEL_NAME>": model_name_full,
                        "<REPLACE_PREDICT_SAMPLE>": str(predict_sample),
                        "<REPLACE_BACKTEST_PLOT_HELPERS>": notebook_backtest_charts_source(),
                        "<REPLACE_TIMESERIES_SAMPLE_HELPERS>": notebook_timeseries_sample_helpers_source(),
                    }
                    notebook = replace_placeholder_in_notebook(notebook, replacements)

                    notebook_path = output_path / "notebooks"
                    notebook_path.mkdir(parents=True, exist_ok=True)
                    with (notebook_path / "automl_predictor_notebook.ipynb").open("w", encoding="utf-8") as f:
                        json.dump(notebook, f)

                    model_location = {
                        "model_directory": model_name_full,
                        "predictor": str(Path(model_name_full) / "predictor"),
                        "notebook": str(Path(model_name_full) / "notebooks" / "automl_predictor_notebook.ipynb"),
                        "metrics": str(Path(model_name_full) / "metrics"),
                    }
                    # Only include back_testing path if file was successfully written
                    if back_testing_available:
                        model_location["back_testing"] = str(Path(model_name_full) / "metrics" / "back_testing.json")

                    model_metadata = {
                        **metric_export_metadata,
                        "name": model_name_full,
                        "refit": refit_plan.metadata(model_name),
                        "location": model_location,
                        "metrics": {
                            "test_data": metrics_dict,
                        },
                    }
                    if ts_inference_block is not None:
                        model_metadata["inference"] = ts_inference_block
                    with (output_path / "model.json").open("w", encoding="utf-8") as f:
                        json.dump(model_metadata, f, indent=2)

                    # Only append to successful models lists after all operations succeed
                    model_names_full.append(model_name_full)
                    models_metadata.append(model_metadata)

                    # Log this model to MLflow as a nested child run as soon as it is finalized,
                    # so the experiment updates live. Best-effort: never fails the refit loop.
                    run_logger.log_model(
                        model_name=model_name_full,
                        model_uri=f"{models_artifact.uri.rstrip('/')}/{model_name_full}",
                        metrics={"test_data": metrics_dict},
                    )

                except Exception as e:
                    logger.error("Refit failed for model '%s': %s", model_name, e)
                    failed_models.append(model_name)

            # Report partial failures
            total_fit_time_seconds += refit_plan.fit_time_seconds
            model_config["refit_records"] = refit_plan.refit_records
            models_artifact.metadata["refit_records"] = refit_plan.refit_records
            if failed_models:
                logger.warning("The following models failed refit: %s", failed_models)

            # Ensure at least one model succeeded
            if not model_names_full:
                raise RuntimeError("All models failed refit. No artifacts written.")

            status.record(
                "refit_and_evaluate",
                "completed",
                metrics={
                    "freq": refit_freq,
                    "frequency_source": refit_frequency_source,
                    "model_count": len(model_names_full),
                    "eval_metric": eval_metric,
                    "refit_base_models": list(refit_plan.fitted),
                    "refit_fit_time_seconds": refit_plan.fit_time_seconds,
                },
            )

            # Phase C: leaderboard generation - uses models_metadata already built in the refit loop
            status.record("build_leaderboard", "started")

            import importlib.resources

            from kfp_components.components.training.automl.shared.leaderboard_utils import (
                _build_leaderboard_html,
                _build_leaderboard_table,
                _format_metric_value,
            )

            models_by_name = {model["name"]: model for model in models_metadata}
            base_uri = models_artifact.uri.rstrip("/")
            leaderboard_rows = []
            for model_name_full, model_metadata in models_by_name.items():
                model_uri = f"{base_uri}/{model_name_full}"
                leaderboard_rows.append(
                    {
                        "model": model_name_full,
                        **model_metadata["metrics"]["test_data"],
                        "notebook": f"{model_uri}/notebooks/automl_predictor_notebook.ipynb",
                        "predictor": f"{model_uri}/predictor",
                    }
                )

            # Successful models have a finite eval_metric; rank before rounding for display.
            leaderboard_df = pd.DataFrame(leaderboard_rows).sort_values(
                by=eval_metric, ascending=metric_direction == "lower_is_better", na_position="last", kind="stable"
            )
            n = len(leaderboard_df)
            best_model_name = str(leaderboard_df.iloc[0]["model"])
            leaderboard_df.index = pd.RangeIndex(start=1, stop=n + 1, name="rank")

            # Persist the final leaderboard position for consumers loading individual model.json files.
            for rank, model_name_full in enumerate(leaderboard_df["model"], start=1):
                model_metadata = models_by_name[model_name_full]
                model_path = Path(models_artifact.path) / model_name_full / "model.json"
                temporary_path = model_path.with_suffix(".json.tmp")
                try:
                    with temporary_path.open("w", encoding="utf-8") as f:
                        json.dump({**model_metadata, "rank": rank}, f, indent=2)
                    temporary_path.replace(model_path)
                except OSError as exc:
                    # Keep the successful per-model export and its metadata unchanged.
                    logger.warning(
                        "Could not persist rank for model '%s'; retaining its successful export: %s",
                        model_name_full,
                        exc,
                    )
                    with suppress(OSError):
                        temporary_path.unlink(missing_ok=True)
                else:
                    model_metadata["rank"] = rank

            _metric_cols = [c for c in leaderboard_df.columns if c not in ("model", "notebook", "predictor")]
            leaderboard_df[_metric_cols] = leaderboard_df[_metric_cols].map(_format_metric_value)
            html_table = _build_leaderboard_table(leaderboard_df)

            _template_ref = (
                importlib.resources.files("kfp_components.components.training.automl.shared")
                / "leaderboard_html_template.html"
            )
            with importlib.resources.as_file(_template_ref) as template_path:
                html_content = _build_leaderboard_html(
                    template_path=template_path,
                    table_html=html_table,
                    eval_metric=eval_metric,
                    best_model_name=best_model_name,
                    num_models=n,
                )
            with open(html_artifact.path, "w", encoding="utf-8") as f:
                f.write(html_content)

            html_artifact.metadata.update(metric_export_metadata)
            html_artifact.metadata["data"] = leaderboard_df.to_json(orient="records")
            html_artifact.metadata["display_name"] = "automl_leaderboard"
            status.record(
                "build_leaderboard",
                "completed",
                metrics={"best_model": best_model_name, "model_count": n},
            )

            # Generate the run-level experiment launcher notebook. Best-effort.
            from kfp_components.components.training.automl.shared.experiment_notebook_utils import (
                TimeseriesExperimentNotebookConfig,
                timeseries_experiment_notebook_replacements,
                write_experiment_notebook,
            )

            try:
                experiment_notebook_config = TimeseriesExperimentNotebookConfig(
                    train_data_secret_name=train_data_secret_name,
                    train_data_bucket_name=train_data_bucket_name,
                    train_data_file_key=train_data_file_key,
                    test_data_bucket_name=test_data_bucket_name,
                    test_data_file_key=test_data_file_key,
                    target=target,
                    id_column=id_column,
                    timestamp_column=timestamp_column,
                    known_covariates_names=known_covariates_names,
                    prediction_length=prediction_length,
                    top_n=top_n,
                    eval_metric=eval_metric,
                    preset=preset,
                    freq=freq,
                )
                write_experiment_notebook(
                    output_dir=Path(experiment_notebook.path),
                    kind="timeseries",
                    include_user_test_data=experiment_notebook_config.include_user_test_data,
                    replacements=timeseries_experiment_notebook_replacements(experiment_notebook_config),
                )
                experiment_notebook.metadata["display_name"] = "automl_experiment_notebook"
            except Exception as notebook_exc:
                logger.warning("Could not generate experiment notebook: %s", notebook_exc)

            # Log parent aggregates + leaderboard, then close the MLflow parent run.
            # Best-effort: never fails the training step.
            status.record("log_mlflow_results", "started")
            run_logger.finalize(
                total_fit_time_seconds=total_fit_time_seconds,
            )
            logged_to_mlflow, mlflow_tracking_info = run_logger.result()
            mlflow_stack.close()
            if logged_to_mlflow:
                for key, value in mlflow_tracking_info.items():
                    component_status.metadata[key] = value
                status.record(
                    "log_mlflow_results",
                    "completed",
                    message={"level": "info", "text": "Logged run results to MLflow."},
                )
            elif run_logger.configured:
                # MLflow was injected but every write was swallowed (server unreachable, auth
                # rejected, ...). Report the failure instead of claiming success; the stage
                # still completes because tracking is best-effort and training itself is fine.
                for key, value in mlflow_tracking_info.items():
                    component_status.metadata[key] = value
                reason = mlflow_tracking_info.get("mlflow_tracking_error", "no MLflow write succeeded")
                status.record(
                    "log_mlflow_results",
                    "completed",
                    message={
                        "level": "warning",
                        "text": f"MLflow tracking is configured but no results were logged: {reason}",
                    },
                )
            else:
                # No MLflow config injected (KFP_MLFLOW_CONFIG absent): tracking is disabled.
                # The stage still completes so the component reports done; the message records
                # that nothing was logged.
                status.record(
                    "log_mlflow_results",
                    "completed",
                    message={"level": "info", "text": "MLflow tracking disabled; no results logged."},
                )

            models_artifact.metadata["model_names"] = json.dumps(model_names_full)
            models_artifact.metadata.update(metric_export_metadata)
            models_artifact.metadata["context"] = {
                **metric_export_metadata,
                "data_config": {
                    "sampling_config": sampling_config,
                    "split_config": split_config,
                },
                "model_config": model_config,
                "best_model_name": best_model_name,
                "models": models_metadata,
            }
        finally:
            # Always end the MLflow parent run, even if training or artifact
            # processing raised, so it never leaks in RUNNING state (idempotent).
            mlflow_stack.close()

        outputs = NamedTuple(
            "outputs",
            top_models=List[str],
            predictor_path=str,
            eval_metric=str,
            model_config=dict,
            best_model_name=str,
        )
        return outputs(
            top_models=top_models,
            predictor_path=str(predictor_path),
            eval_metric=eval_metric,
            model_config=model_config,
            best_model_name=best_model_name,
        )


if __name__ == "__main__":
    from kfp.compiler import Compiler

    Compiler().compile(
        autogluon_timeseries_models_training,
        package_path=__file__.replace(".py", "_component.yaml"),
    )
