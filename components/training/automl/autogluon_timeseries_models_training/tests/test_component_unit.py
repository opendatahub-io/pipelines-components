"""Unit tests for the autogluon_timeseries_models_training component."""

import json
import logging
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from ..component import autogluon_timeseries_models_training


@pytest.fixture(autouse=True, scope="module")
def isolated_sys_modules():
    """Mock component dependencies while keeping notebook helpers on real pandas."""
    import pandas as pd
    from kfp_components.components.training.automl.shared import timeseries_frequency, timeseries_notebook_utils

    # A cached helper retains its own pandas reference. Exercise it with real
    # pandas even when this suite runs before the loader or shared tests.
    with (
        mock.patch.object(timeseries_notebook_utils, "pd", pd),
        mock.patch.object(timeseries_frequency, "pd", pd),
        mock.patch.dict(sys.modules, clear=False) as mocked_modules,
    ):
        mocked_modules["pandas"] = mock.MagicMock()
        mocked_modules["pandas"].tseries.frequencies.to_offset = pd.tseries.frequencies.to_offset
        _ag = mock.MagicMock()
        _ag.__path__ = []
        _ag.__spec__ = None
        mocked_modules["autogluon"] = _ag
        _ts = mock.MagicMock()
        _ts.__spec__ = None
        mocked_modules["autogluon.timeseries"] = _ts

        # Mock additional autogluon submodules
        _metrics = mock.MagicMock()
        _metrics.METRIC_ALIASES = {
            "mean_absolute_scaled_error": "MASE",
            "root_mean_squared_error": "RMSE",
            "weighted_quantile_loss": "WQL",
            "mean_squared_error": "MSE",
            "mean_absolute_error": "MAE",
            "root_mean_squared_scaled_error": "RMSSE",
        }
        _metrics.METRIC_ALIASES["higher_score"] = "HIGHER"
        _metrics.AVAILABLE_METRICS = {
            name: mock.Mock(
                return_value=mock.Mock(
                    sign=1 if name in {"BIAS", "HIGHER"} else -1,
                    greater_is_better_internal=name in {"BIAS", "HIGHER"},
                    evaluate_only=name == "BIAS",
                )
            )
            for name in [*_metrics.METRIC_ALIASES.values(), "BIAS", "SQL"]
        }
        _metrics.__spec__ = None
        mocked_modules["autogluon.timeseries.metrics"] = _metrics

        _models = mock.MagicMock()
        _models.__spec__ = None
        mocked_modules["autogluon.timeseries.models"] = _models

        _ensemble = mock.MagicMock()
        _ensemble.AbstractTimeSeriesEnsembleModel = type("AbstractTimeSeriesEnsembleModel", (), {})
        _ensemble.__spec__ = None
        mocked_modules["autogluon.timeseries.models.ensemble"] = _ensemble
        with mock.patch("kfp_components.components.training.automl.shared.timeseries_refit.shutil.copytree"):
            yield


@pytest.fixture(autouse=True)
def mock_frequency_grid():
    """Grid behavior is tested on real pandas separately from mocked SDK calls."""
    with mock.patch(
        "kfp_components.components.training.automl.shared.timeseries_frequency.validate_frequency_grid"
    ) as validate:
        yield validate


@pytest.fixture(autouse=True)
def mock_frequency_expansion():
    """Expansion arithmetic is tested on real pandas independently of SDK doubles."""
    with mock.patch(
        "kfp_components.components.training.automl.shared.timeseries_frequency.validate_frequency_expansion"
    ) as validate:
        yield validate


@pytest.fixture
def frequency_component_kwargs(mock_artifacts, tmp_path):
    """Common component arguments for frequency failure tests."""
    models, extra_path, html, notebook = mock_artifacts
    return {
        "target": "target",
        "id_column": "item_id",
        "timestamp_column": "timestamp",
        "train_data_path": "/tmp/train.parquet",
        "test_data": mock.MagicMock(),
        "top_n": 1,
        "workspace_path": str(tmp_path),
        "pipeline_name": "pipeline",
        "run_id": "run",
        "models_artifact": models,
        "extra_train_data_path": extra_path,
        "html_artifact": html,
        "experiment_notebook": notebook,
        "component_status": _make_component_status_artifact(tmp_path),
    }


@pytest.fixture
def mock_artifacts():
    """Create mock artifacts for full-refit path."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create mock models_artifact
        models_artifact = mock.MagicMock()
        models_artifact.path = str(Path(tmpdir) / "models")
        models_artifact.metadata = {}
        Path(models_artifact.path).mkdir(parents=True, exist_ok=True)

        extra_train_path = str(Path(tmpdir) / "extra_train.parquet")
        Path(extra_train_path).touch()

        html_artifact = _make_html_artifact(Path(tmpdir))
        experiment_notebook = _make_experiment_notebook_artifact(Path(tmpdir))

        yield models_artifact, extra_train_path, html_artifact, experiment_notebook


def _mock_leaderboard(model_names):
    """Create a leaderboard mock supporting head()['model'].values.tolist()."""

    def _head(n):
        head_mock = mock.MagicMock()
        col = mock.MagicMock()
        col.values.tolist.return_value = model_names[:n]
        head_mock.__getitem__.return_value = col
        return head_mock

    leaderboard = mock.MagicMock()
    leaderboard.head.side_effect = _head
    leaderboard.__len__.return_value = len(model_names)
    leaderboard.iloc = [{"score_test": 0.123}]
    return leaderboard


def _make_component_status_artifact(tmp_path):
    art = mock.MagicMock()
    art.path = str(tmp_path / "component_status_out")
    art.metadata = {}
    return art


def _make_html_artifact(tmp_path):
    art = mock.MagicMock()
    art.path = str(tmp_path / "leaderboard.html")
    art.metadata = {}
    return art


def _make_experiment_notebook_artifact(tmp_path):
    art = mock.MagicMock()
    art.path = str(tmp_path / "experiment_notebook")
    art.metadata = {}
    return art


_DEFAULT_COMPONENT_STATUS = _make_component_status_artifact(Path("/tmp"))
_DEFAULT_HTML_ARTIFACT = _make_html_artifact(Path("/tmp"))
_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT = _make_experiment_notebook_artifact(Path("/tmp"))


def _mock_ts_df():
    ts_df = mock.MagicMock()
    ts_df.num_items = 3
    ts_df.__len__.return_value = 30
    ts_df.infer_frequency.return_value = "D"
    ts_df.convert_frequency.return_value = ts_df
    return ts_df


def _configure_predictor_api(predictor_cls, extra_models=None):
    """Give SDK doubles explicit model identities and predictor reload behavior."""
    predictors = list(predictor_cls.side_effect)
    selection = predictors[0]
    hyperparameters = selection.fit_summary.return_value["model_hyperparams"]
    models = {}
    for name, params in hyperparameters.items():
        model = mock.MagicMock()
        model._get_model_base.return_value = model
        model.get_params.return_value = {"hyperparameters": params}
        models[name] = model
    models.update(extra_models or {})
    selection._trainer.load_model.side_effect = models.__getitem__
    remaining = iter(predictors)

    def construct(**kwargs):
        predictor = next(remaining)
        predictor.path = kwargs["path"]
        if predictor is not selection:
            predictor.model_names.return_value = [Path(kwargs["path"]).name]
        return predictor

    predictor_cls.side_effect = construct
    predictor_cls.load.side_effect = [p for p in predictors[1:] if p.fit.side_effect is None]


class TestTimeseriesModelsTrainingUnitTests:
    """Unit tests for autogluon_timeseries_models_training behavior."""

    def test_component_function_exists(self):
        """Component exposes KFP python_func."""
        assert callable(autogluon_timeseries_models_training)
        assert hasattr(autogluon_timeseries_models_training, "python_func")

    @mock.patch("pandas.read_parquet")
    @pytest.mark.parametrize("freq", ["invalid", "0D", "-1D", None, 1])
    def test_invalid_frequency_fails_before_loading_or_model_selection(
        self, read_parquet, frequency_component_kwargs, freq
    ):
        """Reject invalid user input before loading data or recording model selection."""
        with pytest.raises(ValueError, match="freq"):
            autogluon_timeseries_models_training.python_func(**frequency_component_kwargs, freq=freq)
        read_parquet.assert_not_called()
        status_path = Path(frequency_component_kwargs["component_status"].path) / "component_status.json"
        assert json.loads(status_path.read_text())["stages"] == []

    @mock.patch("pandas.read_parquet")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    @mock.patch(
        "kfp_components.components.training.automl.shared.timeseries_frequency.infer_frequency_from_gaps",
        return_value="D",
    )
    def test_incompatible_test_grid_fails_before_fitting(
        self, infer_gaps, predictor, ts_frame, read_parquet, mock_frequency_grid, frequency_component_kwargs
    ):
        """Reject incompatible evaluation timestamps when cadence is guessed from gaps."""
        train_ts, test_ts, keys = _mock_ts_df(), _mock_ts_df(), _mock_ts_df()
        train_ts.infer_frequency.side_effect = ValueError("Irregular timestamps")
        test_ts.infer_frequency.return_value = "h"
        ts_frame.from_data_frame.side_effect = [train_ts, test_ts, keys]
        ts_frame.return_value = _mock_ts_df()
        ts_frame.return_value.infer_frequency.side_effect = ValueError("Irregular timestamps")
        mock_frequency_grid.side_effect = [None, ValueError("test data has incompatible timestamps")]
        with pytest.raises(ValueError, match="test data has incompatible"):
            autogluon_timeseries_models_training.python_func(**frequency_component_kwargs)
        predictor.assert_not_called()
        assert mock_frequency_grid.call_args_list[-1].kwargs["name"] == "test data"

    @mock.patch("pandas.read_parquet")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    @pytest.mark.parametrize("split", ["full training data", "selection training data", "test data"])
    def test_explicit_frequency_expansion_fails_before_fitting(
        self, predictor, ts_frame, read_parquet, mock_frequency_expansion, frequency_component_kwargs, split
    ):
        """Check the gaps in all splits before fitting any model with an explicit frequency."""

        def validate(data, freq, name):
            if name == split:
                raise ValueError(f"series 'sparse' in {name} exceeds the 1000x limit")

        mock_frequency_expansion.side_effect = validate
        with pytest.raises(ValueError, match=f"series 'sparse' in {split}.*1000x"):
            autogluon_timeseries_models_training.python_func(**frequency_component_kwargs, freq="s")
        predictor.assert_not_called()

    @mock.patch("pandas.read_parquet")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    @pytest.mark.parametrize("freq", ["D", ""])
    @pytest.mark.parametrize("test_cadence", ["IRREG", "h"])
    @pytest.mark.parametrize("periods", [1, 24, 25])
    def test_holdout_periods_are_checked_after_conversion(
        self,
        predictor,
        ts_frame,
        read_parquet,
        mock_frequency_grid,
        frequency_component_kwargs,
        freq,
        test_cadence,
        periods,
    ):
        """Reject an item shortened by aggregation before fitting any model."""
        train_ts, test_ts, converted = _mock_ts_df(), _mock_ts_df(), _mock_ts_df()
        ts_frame.from_data_frame.side_effect = [train_ts, test_ts, _mock_ts_df()]
        test_ts.infer_frequency.return_value = test_cadence
        test_ts.convert_frequency.return_value = converted
        converted.num_timesteps_per_item.return_value = {"long": 100, "short": periods}
        predictor.side_effect = RuntimeError("reached predictor construction")
        if periods < 25:
            with pytest.raises(ValueError, match=f"'short'.*{periods} periods.*'D'.*at least 25 periods"):
                autogluon_timeseries_models_training.python_func(
                    **frequency_component_kwargs, freq=freq, prediction_length=24
                )
            predictor.assert_not_called()
        else:
            with pytest.raises(RuntimeError, match="reached predictor construction"):
                autogluon_timeseries_models_training.python_func(
                    **frequency_component_kwargs, freq=freq, prediction_length=24
                )
        test_ts.convert_frequency.assert_called_once_with("D")
        mock_frequency_grid.assert_not_called()

    @mock.patch("pandas.read_parquet")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    @pytest.mark.parametrize(
        ("start", "freq"),
        [("2020-01-01 12:00", "D"), ("2020-01-01 12:00", "1D"), ("2020-01-01 00:15", "h")],
    )
    def test_regular_holdout_keeps_original_timestamps(
        self, predictor, ts_frame, read_parquet, frequency_component_kwargs, start, freq
    ):
        """Do not resample a matching holdout, which would shift noon/quarter-hour timestamps."""
        from kfp_components.components.training.automl.shared.timeseries_frequency import pd

        dates = pd.date_range(start, periods=30, freq=freq)
        test_ts = _mock_ts_df()
        test_ts.index = pd.MultiIndex.from_product([["a"], dates], names=["item_id", "timestamp"])
        original_index = test_ts.index.copy()
        test_ts.infer_frequency.return_value = pd.infer_freq(dates)
        test_ts.num_timesteps_per_item.return_value = {"a": len(dates)}
        ts_frame.from_data_frame.side_effect = [_mock_ts_df(), test_ts, _mock_ts_df()]
        predictor.side_effect = RuntimeError("reached predictor construction")

        with pytest.raises(RuntimeError, match="reached predictor construction"):
            autogluon_timeseries_models_training.python_func(**frequency_component_kwargs, freq=freq)

        test_ts.convert_frequency.assert_not_called()
        pd.testing.assert_index_equal(test_ts.index, original_index)

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    @mock.patch(
        "kfp_components.components.training.automl.shared.timeseries_frequency.infer_frequency_from_gaps",
        return_value="15min",
    )
    @mock.patch(
        "kfp_components.components.training.automl.shared.back_testing.build_back_testing_json",
        return_value={},
    )
    @pytest.mark.parametrize(
        ("freq", "inferred_freq", "full_freq"),
        [
            ("", "h", "h"),
            ("   ", "h", "h"),
            ("", None, None),
            ("", "h", None),
            ("", "h", "2h"),
            ("D", None, "D"),
            (" h ", None, "D"),
            ("2h", None, "D"),
        ],
    )
    def test_basic_flow_returns_expected_outputs(
        self,
        mock_backtest,
        mock_gap_inference,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
        mock_frequency_grid,
        mock_frequency_expansion,
        freq,
        inferred_freq,
        full_freq,
        caplog,
    ):
        """Happy path returns top models, config, and predictor path with full refit."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        # Mock selection predictor
        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR", "TFT", "AutoARIMA"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}, "TFT": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        # Mock refit predictor
        mock_refit_predictor = mock.MagicMock()
        # AutoGluon returns uppercase acronym keys from evaluate() regardless of the
        # metric names passed in; the component normalizes these via _acronym_to_snake.
        mock_refit_predictor.evaluate.return_value = {"MASE": 0.5, "MSE": 1.0}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)

        extra_ts, extra_keys, full_keys = _mock_ts_df(), _mock_ts_df(), _mock_ts_df()
        full_train_ts, resampled_train_ts = _mock_ts_df(), _mock_ts_df()
        full_train_ts.convert_frequency.return_value = resampled_train_ts
        train_ts, test_ts, reloaded_test_ts = _mock_ts_df(), _mock_ts_df(), _mock_ts_df()
        selection_has_gaps = not freq.strip() and inferred_freq is None
        reads_extra_keys = bool(freq.strip()) or selection_has_gaps
        expected_freq = freq.strip() or inferred_freq or "15min"
        expected_refit_freq = freq.strip() or full_freq or "15min"
        reads_test_again = expected_refit_freq != expected_freq
        frames = [train_ts, test_ts]
        if reads_extra_keys:
            frames.append(extra_keys)
        if reads_test_again:
            frames.append(reloaded_test_ts)
        mock_ts_df_cls.from_data_frame.side_effect = frames
        train_ts.infer_frequency.return_value = inferred_freq or "D"
        if selection_has_gaps:
            train_ts.infer_frequency.side_effect = ValueError("Irregular selection")
            full_keys.infer_frequency.side_effect = ValueError("Irregular timestamps")
        if full_freq is None:
            full_train_ts.infer_frequency.side_effect = ValueError("Irregular timestamps")
        else:
            full_train_ts.infer_frequency.return_value = full_freq
        mock_ts_df_cls.from_path.return_value = extra_ts
        mock_ts_df_cls.side_effect = [full_keys, full_train_ts] if reads_extra_keys else [full_train_ts]
        mock_concat.return_value = mock.MagicMock()

        def selection_fit(**kwargs):
            mock_ts_df_cls.from_path.assert_not_called()
            assert mock_ts_df_cls.call_count == int(reads_extra_keys)

        mock_predictor.fit.side_effect = selection_fit

        train_df, test_df = mock.MagicMock(), mock.MagicMock()
        mock_read_parquet.side_effect = [train_df, test_df, mock.MagicMock()]

        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        result = autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="item_id",
            timestamp_column="timestamp",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=2,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            train_data_secret_name="my-s3-secret",
            train_data_bucket_name="my-data-bucket",
            train_data_file_key="datasets/ts.csv",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            prediction_length=24,
            freq=freq,
            html_artifact=html_artifact,
            experiment_notebook=experiment_notebook,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        mock_read_parquet.assert_any_call("/tmp/train.parquet")
        mock_read_parquet.assert_any_call("/tmp/test.parquet")
        mock_ts_df_cls.from_data_frame.assert_any_call(train_df, id_column="item_id", timestamp_column="timestamp")
        mock_ts_df_cls.from_data_frame.assert_any_call(test_df, id_column="item_id", timestamp_column="timestamp")
        mock_ts_df_cls.from_path.assert_called_once_with(
            path=extra_train_path, id_column="item_id", timestamp_column="timestamp"
        )
        assert mock_concat.call_count == 1 + int(reads_extra_keys)
        if reads_extra_keys:
            mock_read_parquet.assert_any_call(extra_train_path, columns=["item_id", "timestamp"])
        assert mock_read_parquet.call_count == 2 + int(reads_extra_keys) + int(reads_test_again)
        concat_frames = mock_concat.call_args[0][0]
        assert len(concat_frames) == 2
        assert concat_frames[1] is extra_ts

        assert result.top_models == ["DeepAR", "TFT"]
        assert result.eval_metric == "mean_absolute_scaled_error"
        assert result.predictor_path == "/tmp/workspace/timeseries_predictor"
        assert result.model_config["prediction_length"] == 24
        assert [call.kwargs["freq"] for call in mock_predictor_cls.call_args_list] == [
            expected_freq,
            expected_refit_freq,
            expected_refit_freq,
        ]
        if expected_freq != "D":
            test_ts.convert_frequency.assert_called_once_with(expected_freq)
        else:
            test_ts.convert_frequency.assert_not_called()
        if reads_test_again and expected_refit_freq != "D":
            reloaded_test_ts.convert_frequency.assert_called_once_with(expected_refit_freq)
        else:
            reloaded_test_ts.convert_frequency.assert_not_called()
        assert result.model_config["freq"] == expected_refit_freq
        expected_source = "explicit" if freq.strip() else ("inferred" if inferred_freq else "gaps")
        expected_refit_source = "explicit" if freq.strip() else ("inferred" if full_freq else "gaps")
        assert result.model_config["frequency_source"] == expected_refit_source
        status = json.loads((Path(_DEFAULT_COMPONENT_STATUS.path) / "component_status.json").read_text())
        selection = next(stage for stage in status["stages"] if stage["id"] == "model_selection")
        assert selection["metrics"]["freq"] == expected_freq
        assert selection["metrics"]["frequency_source"] == expected_source
        resamples_full = expected_refit_source == "gaps" or (freq.strip() and full_freq != expected_refit_freq)
        if resamples_full:
            full_train_ts.convert_frequency.assert_called_once_with(expected_refit_freq)
            expansion_kwargs = {"max_expansion": 10} if expected_refit_source == "gaps" else {}
            mock_frequency_expansion.assert_any_call(
                full_train_ts, expected_refit_freq, name="full training data", **expansion_kwargs
            )
        else:
            full_train_ts.convert_frequency.assert_not_called()
        if expected_refit_source == "gaps":
            mock_gap_inference.assert_called_once_with(full_keys if reads_extra_keys else full_train_ts)
            assert "inferred freq='15min' from timestamp gaps" in caplog.text
        else:
            mock_gap_inference.assert_not_called()
            mock_frequency_grid.assert_not_called()
        assert result.model_config["presets"] == "speed"
        assert result.model_config["time_limit"] == 600
        assert mock_predictor.fit.call_args.kwargs["presets"] == "medium_quality"
        excluded_model_types = ["Chronos", "Toto", "Chronos2", "Toto2"]
        assert mock_predictor.fit.call_args.kwargs["excluded_model_types"] == excluded_model_types
        assert all(call.kwargs["enable_ensemble"] is False for call in mock_refit_predictor.fit.call_args_list)
        assert all(call.kwargs["skip_model_selection"] is True for call in mock_refit_predictor.fit.call_args_list)
        assert result.model_config["refit_time_limit_per_model"] == 300
        assert result.model_config["known_covariates_names"] == []
        assert result.model_config["num_models_trained"] == 3
        assert mock_refit_predictor.fit.call_count == 2
        expected_refit_train = resampled_train_ts if resamples_full else full_train_ts
        assert all(
            call.kwargs["train_data"] is expected_refit_train for call in mock_refit_predictor.fit.call_args_list
        )
        assert len(mock_backtest.call_args_list) == 2
        assert all(call.kwargs["train_data"] is expected_refit_train for call in mock_backtest.call_args_list)
        assert all(call.kwargs["time_limit"] == 300 for call in mock_refit_predictor.fit.call_args_list)
        assert [call.kwargs["model"] for call in mock_refit_predictor.evaluate.call_args_list] == ["DeepAR", "TFT"]
        evaluated_test = reloaded_test_ts if reads_test_again else test_ts
        assert all(call.args[0] is evaluated_test for call in mock_refit_predictor.evaluate.call_args_list)
        # Verify full refit happened
        assert "model_names" in models_artifact.metadata
        assert "context" in models_artifact.metadata
        experiment_nb_path = Path(experiment_notebook.path) / "automl_experiment_notebook.ipynb"
        assert experiment_nb_path.exists()
        experiment_nb = json.loads(experiment_nb_path.read_text(encoding="utf-8"))
        experiment_nb_source = "".join(
            line
            for cell in experiment_nb.get("cells", [])
            if cell.get("cell_type") == "code"
            for line in cell.get("source", [])
        )
        assert 'train_data_secret_name = "my-s3-secret"' in experiment_nb_source
        assert 'target = "sales"' in experiment_nb_source
        assert "test_data_bucket_name" not in experiment_nb_source
        assert "test_data_file_key" not in experiment_nb_source
        assert "kfp_components" not in experiment_nb_source
        assert "experiment_notebook" not in models_artifact.metadata["context"]

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_ensemble_and_standalone_share_fit_and_identify_exported_models(
        self, predictor_cls, ts_df_cls, concat, read_parquet, mock_artifacts, tmp_path
    ):
        """The reported top-N selection fits TFT once and labels evaluation and exports explicitly."""
        abstract = sys.modules["autogluon.timeseries.models.ensemble"].AbstractTimeSeriesEnsembleModel
        ensemble = mock.MagicMock(spec=abstract)
        ensemble.name = "WeightedEnsemble"
        ensemble.set_contexts = mock.MagicMock()
        ensemble.model_names = ["TemporalFusionTransformer"]
        ensemble.model_to_weight = {"TemporalFusionTransformer": 1.0}
        selection = mock.MagicMock()
        selection.leaderboard.return_value = _mock_leaderboard(["WeightedEnsemble", "TemporalFusionTransformer"])
        selection.fit_summary.return_value = {"model_hyperparams": {"TemporalFusionTransformer": {"hidden_dim": 32}}}
        refit = mock.MagicMock()
        refit.evaluate.return_value = {"MASE": -0.5}
        predictor_cls.side_effect = [selection, refit]
        _configure_predictor_api(predictor_cls, {"WeightedEnsemble": ensemble})
        predictor_cls.load.side_effect = None
        predictor_cls.load.return_value = refit
        ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        ts_df_cls.from_path.return_value = _mock_ts_df()
        ts_df_cls.return_value = _mock_ts_df()
        concat.return_value = mock.MagicMock()
        read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        models_artifact, extra_path, html_artifact, notebook = mock_artifacts
        result = autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="item_id",
            timestamp_column="timestamp",
            train_data_path="/tmp/train.parquet",
            test_data=mock.MagicMock(path="/tmp/test.parquet"),
            top_n=2,
            workspace_path=str(tmp_path / "workspace"),
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_path,
            html_artifact=html_artifact,
            experiment_notebook=notebook,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )
        refit.fit.assert_called_once()
        fit_args = refit.fit.call_args.kwargs
        assert list(fit_args["hyperparameters"].values()) == [
            {"hidden_dim": 32, "ag_args": {"name": "TemporalFusionTransformer"}}
        ]
        assert fit_args["time_limit"] == 600
        assert fit_args["enable_ensemble"] is False
        assert [call.kwargs["model"] for call in refit.evaluate.call_args_list] == [
            "WeightedEnsemble",
            "TemporalFusionTransformer",
        ]
        assert result.model_config["refit_base_models"] == ["TemporalFusionTransformer"]
        assert len(result.model_config["refit_records"]) == 1
        for name in result.top_models:
            root = Path(models_artifact.path) / f"{name}_FULL"
            metadata = json.loads((root / "predictor" / "predictor_metadata.json").read_text())
            assert metadata["prediction_model"] == name
            assert metadata["refit_base_models"] == ["TemporalFusionTransformer"]
            model_metadata = json.loads((root / "model.json").read_text())
            assert model_metadata["refit"]["prediction_model"] == name

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_balanced_preset_fit_args(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
    ):
        """Balanced preset uses high_quality and 60-minute time limit."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": 0.5}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]

        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        result = autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="item_id",
            timestamp_column="timestamp",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            preset="balanced",
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        fit_call = mock_predictor.fit.call_args
        assert fit_call[1]["presets"] == "high_quality"
        assert fit_call[1]["time_limit"] == 60 * 60
        assert result.model_config["presets"] == "balanced"
        assert result.model_config["time_limit"] == 60 * 60

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_quality_preset_fit_args(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_csv,
        mock_artifacts,  # noqa: F811
    ):
        """Quality uses best_quality with a two-hour selection budget."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock
        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": 0.5}
        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_csv.side_effect = [mock.MagicMock(), mock.MagicMock()]

        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.csv"
        result = autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="item_id",
            timestamp_column="timestamp",
            train_data_path="/tmp/train.csv",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            preset="quality",
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        fit_call = mock_predictor.fit.call_args
        assert fit_call[1]["presets"] == "best_quality"
        assert fit_call[1]["time_limit"] == 120 * 60
        assert result.model_config["presets"] == "quality"
        assert result.model_config["time_limit"] == 120 * 60

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_known_covariates_propagated_to_predictor_and_model_config(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
    ):
        """Known covariates are passed to predictor ctor and returned in model_config."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": 0.5}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)
        # from_data_frame is called for: train, test, and once per model for build_predict_sample_artifact (1 model)
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        covariates = ["is_holiday", "promo_flag"]
        result = autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="item_id",
            timestamp_column="timestamp",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            known_covariates_names=covariates,
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        # Check that first predictor call (selection) has known_covariates
        assert mock_predictor_cls.call_args_list[0][1]["known_covariates_names"] == covariates
        assert result.model_config["known_covariates_names"] == covariates
        mock_ts_df_cls.from_path.assert_called_once_with(
            path=extra_train_path, id_column="item_id", timestamp_column="timestamp"
        )
        mock_concat.assert_called_once()

    @mock.patch("pandas.read_parquet")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_top_n_greater_than_available_models_raises(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
    ):
        """top_n exceeding trained model count raises ValueError."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR", "AutoARIMA"])
        mock_predictor_cls.return_value = mock_predictor
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        with pytest.raises(
            ValueError,
            match=r"top_n must be less than or equal to number_of_models_trained \(2\); got 3\.",
        ):
            autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=3,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

    def test_invalid_top_n_zero_raises(self, mock_artifacts):  # noqa: F811
        """top_n must be in range (0, TOP_N_MAX] (see component TOP_N_MAX)."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"
        with pytest.raises(ValueError, match=r"top_n must be an integer in the range \(0, 7\]; got 0\."):
            autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=0,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

    def test_invalid_top_n_above_max_raises(self, mock_artifacts):  # noqa: F811
        """top_n above TOP_N_MAX is rejected before training."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"
        with pytest.raises(ValueError, match=r"top_n must be an integer in the range \(0, 7\]; got 8\."):
            autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=8,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

    def test_invalid_prediction_length_raises(self, mock_artifacts):  # noqa: F811
        """prediction_length must be a positive integer."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"
        with pytest.raises(ValueError, match="prediction_length must be greater than 0"):
            autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=1,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                prediction_length=0,
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

    def test_rejects_invalid_preset(self, mock_artifacts):
        """Preset must be one of the valid AutoGluon quality tiers."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"
        with pytest.raises(ValueError, match="preset must be one of"):
            autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=1,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                preset="best_quality",
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

    @mock.patch("pandas.read_parquet")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_training_failure_is_wrapped(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
    ):
        """Training errors are wrapped in ValueError with component-specific message."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.fit.side_effect = RuntimeError("boom")
        mock_predictor_cls.return_value = mock_predictor
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        with pytest.raises(ValueError, match=r"TimeSeriesPredictor training failed: boom"):
            autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=2,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

    @mock.patch("pandas.read_parquet")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_leaderboard_failure_is_wrapped(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
    ):
        """Leaderboard errors are wrapped in ValueError with component-specific message."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.side_effect = RuntimeError("no leaderboard")
        mock_predictor_cls.return_value = mock_predictor
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        with pytest.raises(ValueError, match=r"Failed to generate leaderboard: no leaderboard"):
            autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=2,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_nan_eval_metric_caught_and_logged(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
        caplog,
    ):
        """When eval metric is NaN/Inf, error is caught, logged, and RuntimeError raised if all models fail."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        # Mock selection predictor
        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        # Mock refit predictor with NaN eval metric
        mock_refit_predictor = mock.MagicMock()
        # MASE is NaN - should be caught by error isolation
        mock_refit_predictor.evaluate.return_value = {
            "MASE": float("nan"),
            "MSE": 1.0,
            "MAE": 0.5,
        }

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        # With error isolation, NaN eval metric error is caught and all models fail
        with caplog.at_level("ERROR"):
            with pytest.raises(RuntimeError, match="All models failed refit. No artifacts written."):
                autogluon_timeseries_models_training.python_func(
                    target="sales",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    train_data_path="/tmp/train.parquet",
                    test_data=test_data,
                    top_n=1,
                    workspace_path="/tmp/workspace",
                    pipeline_name="ts-pipeline-123",
                    run_id="run-123",
                    models_artifact=models_artifact,
                    extra_train_data_path=extra_train_path,
                    html_artifact=html_artifact,
                    experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                    component_status=_DEFAULT_COMPONENT_STATUS,
                )

        # Verify the specific error was logged
        error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert any("NaN" in r.message and "DeepAR_FULL" in r.message for r in error_records)
        assert any("Refit failed" in r.message and "DeepAR" in r.message for r in error_records)

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_partial_refit_failure_succeeds_with_warnings(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
        caplog,
    ):
        """When some models fail refit, component succeeds with partial results and warnings."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        # Mock selection predictor
        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR", "TFT", "AutoARIMA"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}, "TFT": {}, "AutoARIMA": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        # Mock refit predictors: first succeeds, second fails, third succeeds
        mock_refit_1 = mock.MagicMock()
        mock_refit_1.evaluate.return_value = {"MASE": 0.5, "MSE": 1.0}

        mock_refit_2 = mock.MagicMock()
        mock_refit_2.fit.side_effect = RuntimeError("OOM during refit")

        mock_refit_3 = mock.MagicMock()
        mock_refit_3.evaluate.return_value = {"MASE": 0.6, "MSE": 1.2}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_1, mock_refit_2, mock_refit_3]
        _configure_predictor_api(mock_predictor_cls)
        # from_data_frame: train, test, and successful refits (DeepAR, AutoARIMA) in build_predict_sample_artifact
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        with caplog.at_level("WARNING"):
            result = autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=3,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

        # Verify partial success: DeepAR and AutoARIMA succeeded, TFT failed
        # top_models: Original selection-phase ranking, returned unchanged for traceability
        assert result.top_models == ["DeepAR", "TFT", "AutoARIMA"]
        # model_names: Only models that successfully completed refit and were persisted
        # This is the authoritative list of what's actually in models_artifact.path
        assert "model_names" in models_artifact.metadata
        model_names = json.loads(models_artifact.metadata["model_names"])
        assert model_names == ["DeepAR_FULL", "AutoARIMA_FULL"]  # TFT omitted - refit failed
        assert len(models_artifact.metadata["context"]["models"]) == 2

        # Verify warning was logged
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any("TFT" in r.message and "failed refit" in r.message for r in warning_records)

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_all_models_fail_refit_raises(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
    ):
        """When all models fail refit, component raises RuntimeError."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        # Mock selection predictor
        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR", "TFT"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}, "TFT": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        # Mock refit predictors: all fail
        mock_refit_1 = mock.MagicMock()
        mock_refit_1.fit.side_effect = RuntimeError("OOM")

        mock_refit_2 = mock.MagicMock()
        mock_refit_2.fit.side_effect = RuntimeError("CUDA error")

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_1, mock_refit_2]
        _configure_predictor_api(mock_predictor_cls)
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        with pytest.raises(RuntimeError, match="All models failed refit. No artifacts written."):
            autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=2,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

    # ── eval_metric parameter ─────────────────────────────────────────────────

    def test_empty_eval_metric_raises(self, mock_artifacts):  # noqa: F811
        """eval_metric must be a non-empty string."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"
        with pytest.raises(TypeError, match="eval_metric must be a non-empty string"):
            autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=1,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                eval_metric="",
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

    def test_unsupported_eval_metric_raises(self, mock_artifacts):  # noqa: F811
        """eval_metric not in METRIC_ALIASES raises ValueError before training."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"
        with pytest.raises(ValueError, match="eval_metric must be one of"):
            autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=1,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                eval_metric="BADMETRIC",
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

    def test_sql_metric_not_in_metric_aliases_raises(self, mock_artifacts):  # noqa: F811
        """'sql' is in AVAILABLE_METRICS but not METRIC_ALIASES; passes through normalization and fails validation."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"
        with pytest.raises(ValueError, match="eval_metric must be one of"):
            autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=1,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                eval_metric="sql",
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_legacy_acronym_mase_normalized_to_snake_case(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
    ):
        """MASE (old default) is silently normalized to mean_absolute_scaled_error."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        mock_refit_predictor = mock.MagicMock()
        # AutoGluon returns uppercase acronym keys from evaluate() regardless of the
        # metric names passed in; the component normalizes these via _acronym_to_snake.
        mock_refit_predictor.evaluate.return_value = {"MASE": 0.5, "MSE": 1.0}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        result = autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="item_id",
            timestamp_column="timestamp",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            eval_metric="MASE",
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        assert result.eval_metric == "mean_absolute_scaled_error"
        assert result.model_config["eval_metric"] == "mean_absolute_scaled_error"
        assert models_artifact.metadata["context"]["model_config"]["eval_metric"] == "mean_absolute_scaled_error"
        for call in mock_predictor_cls.call_args_list:
            assert call.kwargs["eval_metric"] == "mean_absolute_scaled_error"

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_custom_eval_metric_passed_to_predictors_and_returned(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
    ):
        """Custom eval_metric is passed to both TimeSeriesPredictor constructors, stored in model_config, and returned."""  # noqa: E501
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        mock_refit_predictor = mock.MagicMock()
        # AutoGluon returns uppercase acronym keys from evaluate() regardless of the
        # metric names passed in; the component normalizes these via _acronym_to_snake.
        mock_refit_predictor.evaluate.return_value = {"WQL": 0.3, "MASE": 0.5}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)
        # from_data_frame: train, test, and once per model in build_predict_sample_artifact (1 model)
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        result = autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="item_id",
            timestamp_column="timestamp",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            eval_metric="WQL",
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        for call in mock_predictor_cls.call_args_list:
            assert call.kwargs["eval_metric"] == "weighted_quantile_loss"

        assert result.eval_metric == "weighted_quantile_loss"
        assert result.model_config["eval_metric"] == "weighted_quantile_loss"
        assert models_artifact.metadata["context"]["model_config"]["eval_metric"] == "weighted_quantile_loss"


class TestMetricsJsonSignConvention:
    """Natural exports and direction-aware ranking with real pandas."""

    @pytest.mark.parametrize("rank_failure", [None, "write", "replace"])
    @pytest.mark.parametrize(
        ("eval_metric", "best_model", "second_mase", "second_higher"),
        [
            ("mean_absolute_scaled_error", "TFT_FULL", 0.30, -0.8),
            ("higher_score", "DeepAR_FULL", 0.30, -0.8),
            ("mean_absolute_scaled_error", "TFT_FULL", 0.41999, -0.8),  # Same displayed score as DeepAR.
            ("mean_absolute_scaled_error", "DeepAR_FULL", 0.42, -0.8),
            ("higher_score", "DeepAR_FULL", 0.30, -0.1),
        ],
    )
    @mock.patch("kfp_components.components.training.automl.shared.mlflow_tracking.experiment_run_logger")
    @mock.patch("kfp_components.components.training.automl.shared.back_testing.build_back_testing_json")
    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_natural_exports_and_metric_ordering(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_build_back_testing_json,
        mock_run_logger,
        mock_artifacts,  # noqa: F811
        eval_metric,
        best_model,
        second_mase,
        second_higher,
        monkeypatch,
        rank_failure,
        caplog,
    ):
        """Exports normalize once; ranking respects direction and preserves internal selection."""
        # Training data stays mocked; use actual pandas for exported ranking and values.
        monkeypatch.setitem(sys.modules, "pandas", pd)
        monkeypatch.setattr(pd, "concat", mock_concat)
        monkeypatch.setattr(pd, "read_parquet", mock_read_parquet)
        run_logger = mock_run_logger.return_value.__enter__.return_value
        run_logger.result.return_value = (False, {})
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts
        mock_build_back_testing_json.return_value = {"schema_version": 1}

        model_path = Path(models_artifact.path) / "DeepAR_FULL" / "model.json"
        original_bytes = None
        original_dump = json.dump
        original_replace = Path.replace

        def dump_metadata(data, file, **kwargs):
            nonlocal original_bytes
            if rank_failure and isinstance(data, dict) and data.get("name") == "DeepAR_FULL" and "rank" in data:
                original_bytes = model_path.read_bytes()
                if rank_failure == "write":
                    file.write("{")
                    raise OSError("rank write failed")
            return original_dump(data, file, **kwargs)

        def replace_metadata(path, target):
            if rank_failure == "replace" and target == model_path:
                raise OSError("rank replace failed")
            return original_replace(path, target)

        monkeypatch.setattr(json, "dump", dump_metadata)
        monkeypatch.setattr(Path, "replace", replace_metadata)

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR", "TFT"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}, "TFT": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        mock_refit_predictor = mock.MagicMock()
        # AutoGluon returns uppercase acronym keys from evaluate() regardless of the
        # metric names passed in; the component normalizes these via _acronym_to_snake.
        mock_refit_predictor.evaluate.return_value = {"MASE": -0.42, "MSE": -1.0, "BIAS": -0.3, "HIGHER": -0.1}

        second_refit = mock.MagicMock()
        second_refit.evaluate.return_value = {"MASE": -second_mase, "MSE": -0.5, "BIAS": 0.2, "HIGHER": second_higher}
        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor, second_refit]
        _configure_predictor_api(mock_predictor_cls)
        # from_data_frame is called for: train, test, and once per model for build_predict_sample_artifact
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [
            pd.DataFrame({"timestamp": ["2025-01-01"], "sales": [1.0]}),
            pd.DataFrame({"timestamp": ["2025-01-02"], "sales": [2.0]}),
        ]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        result = autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="item_id",
            timestamp_column="timestamp",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=2,
            eval_metric=eval_metric,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        metrics_path = Path(models_artifact.path) / "DeepAR_FULL" / "metrics" / "metrics.json"
        with metrics_path.open(encoding="utf-8") as f:
            metrics = json.load(f)
        assert metrics == {
            "mean_absolute_scaled_error": 0.42,
            "mean_squared_error": 1.0,
            "BIAS": -0.3,
            "higher_score": -0.1,
        }
        model_dir = metrics_path.parent.parent
        model_metadata = json.loads((model_dir / "model.json").read_text())
        assert model_metadata["metrics"]["test_data"] == metrics
        context = models_artifact.metadata["context"]
        assert context["models"][0] == model_metadata
        predictor_metadata = json.loads((model_dir / "predictor" / "predictor_metadata.json").read_text())
        for metadata in (model_metadata, predictor_metadata, context, models_artifact.metadata, html_artifact.metadata):
            assert metadata["metrics_convention"] == "natural_v1"
            assert metadata["metric_directions"]["mean_absolute_scaled_error"] == "lower_is_better"
            assert metadata["metric_directions"]["higher_score"] == "higher_is_better"
            assert metadata["metric_directions"]["BIAS"] == "diagnostic"
        assert result.top_models == ["DeepAR", "TFT"]
        assert result.best_model_name == context["best_model_name"] == best_model
        rows = json.loads(html_artifact.metadata["data"])
        assert rows[0]["model"] == best_model
        assert float(rows[0][eval_metric]) == (
            round(second_mase, 4) if eval_metric == "mean_absolute_scaled_error" else -0.1
        )
        for expected_rank, row in enumerate(rows, start=1):
            exported_model = json.loads((Path(models_artifact.path) / row["model"] / "model.json").read_text())
            if rank_failure and row["model"] == "DeepAR_FULL":
                assert "rank" not in exported_model
                assert model_path.read_bytes() == original_bytes
                assert not model_path.with_suffix(".json.tmp").exists()
                assert "retaining its successful export" in caplog.text
            else:
                assert type(exported_model["rank"]) is int
                assert exported_model["rank"] == expected_rank
            assert exported_model == next(model for model in context["models"] if model["name"] == row["model"])
        assert len(context["models"]) == 2
        assert {call.kwargs["model_name"] for call in run_logger.log_model.call_args_list} == {
            "DeepAR_FULL",
            "TFT_FULL",
        }
        assert "-0.4200" not in Path(html_artifact.path).read_text()
        mock_run_logger.assert_called_once_with(
            task_type="time_series",
            eval_metric=eval_metric,
            run_name="ts-pipeline-123",
            metric_direction="lower_is_better" if eval_metric == "mean_absolute_scaled_error" else "higher_is_better",
            metrics_convention="natural_v1",
        )
        assert run_logger.log_model.call_args_list[0].kwargs["metrics"] == {"test_data": metrics}


class TestBackTestingArtifactFailure:
    """Tests for best-effort back_testing.json generation in the component."""

    @mock.patch("kfp_components.components.training.automl.shared.back_testing.build_back_testing_json")
    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_back_testing_failure_is_non_fatal(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_build_back_testing_json,
        mock_artifacts,  # noqa: F811
        caplog,
    ):
        """Component continues when back_testing.json generation fails."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts
        mock_build_back_testing_json.side_effect = RuntimeError("backtest unavailable")

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": 0.5, "MSE": 1.0}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)
        # from_data_frame is called for: train, test, and once per model for build_predict_sample_artifact (1 model)
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        with caplog.at_level("WARNING"):
            result = autogluon_timeseries_models_training.python_func(
                target="sales",
                id_column="item_id",
                timestamp_column="timestamp",
                train_data_path="/tmp/train.parquet",
                test_data=test_data,
                top_n=1,
                workspace_path="/tmp/workspace",
                pipeline_name="ts-pipeline-123",
                run_id="run-123",
                models_artifact=models_artifact,
                extra_train_data_path=extra_train_path,
                html_artifact=html_artifact,
                experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
                component_status=_DEFAULT_COMPONENT_STATUS,
            )

        metrics_dir = Path(models_artifact.path) / "DeepAR_FULL" / "metrics"
        assert result.top_models == ["DeepAR"]
        assert (metrics_dir / "metrics.json").is_file()
        assert not (metrics_dir / "back_testing.json").exists()
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any("back_testing.json" in r.message for r in warning_records)
        assert "Could not generate back_testing.json" in caplog.text


class TestLeaderboardPhase:
    """Tests for the Phase C leaderboard generation inlined into autogluon_timeseries_models_training."""

    def _configure_pd_mock_for_leaderboard(self, best_model: str, metrics: dict):
        """Set up sys.modules["pandas"].DataFrame so Phase C produces a deterministic leaderboard.

        Phase C calls pd.DataFrame(rows).sort_values(...) and then reads iloc[0]["model"].
        Since pandas is module-mocked, we wire the return-value chain explicitly.
        """
        mock_sorted_df = mock.MagicMock()
        mock_sorted_df.iloc = [{"model": best_model}]
        mock_sorted_df.to_json.return_value = json.dumps([{"model": best_model, **metrics}])
        import sys

        sys.modules["pandas"].DataFrame.return_value.sort_values.return_value = mock_sorted_df
        return mock_sorted_df

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_leaderboard_html_written_and_best_model_returned(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
        tmp_path,
    ):
        """Phase C writes the leaderboard HTML file and returns best_model_name in the result."""
        models_artifact, extra_train_path, _, experiment_notebook = mock_artifacts
        self._configure_pd_mock_for_leaderboard("DeepAR_FULL", {"MASE": -0.42})

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock
        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": -0.42}
        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)
        mock_ts_df_cls.from_data_frame.side_effect = [_mock_ts_df(), _mock_ts_df(), _mock_ts_df()]
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        html_artifact = mock.MagicMock()
        html_artifact.path = str(tmp_path / "leaderboard.html")
        html_artifact.metadata = {}

        result = autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="item_id",
            timestamp_column="timestamp",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        # HTML file written to disk
        assert Path(html_artifact.path).exists()
        html_text = Path(html_artifact.path).read_text(encoding="utf-8")
        assert "mean_absolute_scaled_error" in html_text
        assert "DeepAR_FULL" in html_text

        # best_model_name is the top-ranked model
        assert result.best_model_name == "DeepAR_FULL"

        # context["best_model_name"] matches the return value
        assert models_artifact.metadata["context"]["best_model_name"] == result.best_model_name

        # html_artifact metadata populated
        assert html_artifact.metadata["display_name"] == "automl_leaderboard"
        data_raw = html_artifact.metadata["data"]
        assert isinstance(data_raw, str), "html_artifact.metadata['data'] must be a JSON string"
        data_parsed = json.loads(data_raw)
        assert isinstance(data_parsed, list)

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_leaderboard_metrics_use_shared_fixed_decimal_formatter(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
        tmp_path,
    ):
        """Metric columns are formatted via the shared _format_metric_value helper, not round(4).

        pandas is fully module-mocked in this test file, so real formatting can't be observed
        end-to-end here (see shared/tests/test_leaderboard_utils.py for that). This test instead
        pins the wiring: the component must call ``.map(_format_metric_value)`` on the metric
        columns rather than ``.round(4)``, which silently drops trailing zeros
        (e.g. -4 -> "-4.0" instead of "-4.0000").
        """
        models_artifact, extra_train_path, _, experiment_notebook = mock_artifacts
        mock_sorted_df = self._configure_pd_mock_for_leaderboard("DeepAR_FULL", {"MASE": -0.42})

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock
        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": -0.42}
        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)
        mock_ts_df_cls.from_data_frame.side_effect = [_mock_ts_df(), _mock_ts_df(), _mock_ts_df()]
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        html_artifact = mock.MagicMock()
        html_artifact.path = str(tmp_path / "leaderboard3.html")
        html_artifact.metadata = {}

        autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="item_id",
            timestamp_column="timestamp",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        metric_cols_mock = mock_sorted_df.__getitem__.return_value
        metric_cols_mock.round.assert_not_called()
        metric_cols_mock.map.assert_called_once()
        formatter = metric_cols_mock.map.call_args.args[0]
        assert formatter(-4) == "-4.0000"
        assert formatter(-18.33214157590419) == "-18.3321"

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_leaderboard_best_model_name_consistent_across_return_and_context(
        self,
        mock_predictor_cls,
        mock_ts_df_cls,
        mock_concat,
        mock_read_parquet,
        mock_artifacts,  # noqa: F811
        tmp_path,
    ):
        """best_model_name in the return tuple and in models_artifact context are identical."""
        models_artifact, extra_train_path, _, experiment_notebook = mock_artifacts
        self._configure_pd_mock_for_leaderboard("TFT_FULL", {"MASE": -0.30})

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["TFT"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"TFT": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock
        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": -0.30}
        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)
        mock_ts_df_cls.from_data_frame.side_effect = [_mock_ts_df(), _mock_ts_df(), _mock_ts_df()]
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]
        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        html_artifact = mock.MagicMock()
        html_artifact.path = str(tmp_path / "leaderboard2.html")
        html_artifact.metadata = {}

        result = autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="item_id",
            timestamp_column="timestamp",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        assert result.best_model_name == "TFT_FULL"
        context = models_artifact.metadata["context"]
        assert "best_model_name" in context
        assert context["best_model_name"] == result.best_model_name


class TestPredictorMetadata:
    """Verify predictor_metadata.json is written for each refit model."""

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_predictor_metadata_json_written(
        self, mock_predictor_cls, mock_ts_df_cls, mock_concat, mock_read_parquet, mock_artifacts
    ):
        """predictor/predictor_metadata.json exists and captures selected-model config."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": 0.5}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]

        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="product_id",
            timestamp_column="date",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            prediction_length=7,
            eval_metric="MASE",
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        metadata_path = Path(models_artifact.path) / "DeepAR_FULL" / "predictor" / "predictor_metadata.json"
        assert metadata_path.exists()
        metadata = json.loads(metadata_path.read_text())
        assert metadata.pop("metrics_convention") == "natural_v1"
        assert metadata.pop("metric_directions")["mean_absolute_scaled_error"] == "lower_is_better"
        assert metadata == {
            "model_name": "DeepAR_FULL",
            "base_model": "DeepAR",
            "prediction_model": "DeepAR",
            "refit_base_models": ["DeepAR"],
            "ensemble_dependencies": {},
            "prediction_length": 7,
            "eval_metric": "mean_absolute_scaled_error",
            "target": "sales",
            "id_column": "product_id",
            "timestamp_column": "date",
            "known_covariates_names": [],
            "uses_synthetic_id": False,
        }

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_predictor_metadata_includes_known_covariates(
        self, mock_predictor_cls, mock_ts_df_cls, mock_concat, mock_read_parquet, mock_artifacts
    ):
        """predictor_metadata.json records the covariate columns the model was trained with."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": 0.5}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = _mock_ts_df()
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]

        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="product_id",
            timestamp_column="date",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            prediction_length=7,
            known_covariates_names=["promo", "temperature"],
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        metadata_path = Path(models_artifact.path) / "DeepAR_FULL" / "predictor" / "predictor_metadata.json"
        metadata = json.loads(metadata_path.read_text())
        assert metadata["known_covariates_names"] == ["promo", "temperature"]


class TestTimeseriesInferenceBlock:
    """Verify model.json includes inference.input_data_schema and sample_payload."""

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_model_json_includes_inference_block(
        self, mock_predictor_cls, mock_ts_df_cls, mock_concat, mock_read_parquet, mock_artifacts
    ):
        """model.json contains inference with instances fields for id, timestamp, target."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": 0.5}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)

        full_train_ts = _mock_ts_df()
        full_train_ts.columns = ["sales"]
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = full_train_ts
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]

        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="product_id",
            timestamp_column="date",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            prediction_length=7,
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        model_json_path = Path(models_artifact.path) / "DeepAR_FULL" / "model.json"
        assert model_json_path.exists()
        model_json = json.loads(model_json_path.read_text())

        assert "inference" in model_json
        schema = model_json["inference"]["input_data_schema"]
        assert schema["protocol"] == "v1_json"
        assert schema["prediction_length"] == 7
        assert schema["instances"]["required"] is True

        fields = schema["instances"]["fields"]
        assert len(fields) == 3
        assert fields[0] == {"name": "product_id", "datatype": "string", "role": "id", "required": True}
        assert fields[1] == {"name": "date", "datatype": "string", "role": "timestamp", "required": True}
        assert fields[2] == {"name": "sales", "datatype": "number", "role": "target", "required": True}

        assert "known_covariates" not in schema

        payload = model_json["inference"]["sample_payload"]
        assert payload == {"instances": [{"product_id": "<string>", "date": "<string>", "sales": "<number>"}]}
        assert "known_covariates" not in payload

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_inference_block_with_known_covariates(
        self, mock_predictor_cls, mock_ts_df_cls, mock_concat, mock_read_parquet, mock_artifacts
    ):
        """Inference block includes known_covariates when model has covariate columns."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": 0.5}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)

        full_train_ts = _mock_ts_df()
        full_train_ts.columns = ["sales", "promo", "temperature"]
        promo_col = mock.MagicMock()
        promo_col.dtype = "int64"
        temp_col = mock.MagicMock()
        temp_col.dtype = "float64"
        full_train_ts.__getitem__ = lambda self, key: promo_col if key == "promo" else temp_col
        full_train_ts.__contains__ = lambda self, key: key in ("promo", "temperature", "sales")
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = full_train_ts
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]

        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="product_id",
            timestamp_column="date",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            prediction_length=7,
            known_covariates_names=["promo", "temperature"],
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        model_json_path = Path(models_artifact.path) / "DeepAR_FULL" / "model.json"
        model_json = json.loads(model_json_path.read_text())

        schema = model_json["inference"]["input_data_schema"]

        # Covariate columns must also be present in the historical instances.
        instance_fields = schema["instances"]["fields"]
        assert len(instance_fields) == 5
        assert instance_fields[3] == {
            "name": "promo",
            "datatype": "integer",
            "role": "known_covariate",
            "required": True,
        }
        assert instance_fields[4] == {
            "name": "temperature",
            "datatype": "number",
            "role": "known_covariate",
            "required": True,
        }
        assert model_json["inference"]["sample_payload"]["instances"] == [
            {
                "product_id": "<string>",
                "date": "<string>",
                "sales": "<number>",
                "promo": "<integer>",
                "temperature": "<number>",
            }
        ]

        assert "known_covariates" in schema
        cov = schema["known_covariates"]
        assert cov["required"] is True
        cov_fields = cov["fields"]
        assert len(cov_fields) == 4
        assert cov_fields[0] == {"name": "product_id", "datatype": "string", "role": "id", "required": True}
        assert cov_fields[1] == {"name": "date", "datatype": "string", "role": "timestamp", "required": True}
        assert cov_fields[2] == {"name": "promo", "datatype": "integer", "role": "known_covariate", "required": True}
        assert cov_fields[3] == {
            "name": "temperature",
            "datatype": "number",
            "role": "known_covariate",
            "required": True,
        }

        payload = model_json["inference"]["sample_payload"]
        assert "known_covariates" in payload
        assert payload["known_covariates"] == [
            {"product_id": "<string>", "date": "<string>", "promo": "<integer>", "temperature": "<number>"}
        ]

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_inference_block_excludes_synthetic_item_id(
        self, mock_predictor_cls, mock_ts_df_cls, mock_concat, mock_read_parquet, mock_artifacts
    ):
        """model.json inference block excludes __synthetic_item_id from schema and payload."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": 0.5}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)

        full_train_ts = _mock_ts_df()
        full_train_ts.columns = ["sales"]
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = full_train_ts
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]

        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="__synthetic_item_id",
            timestamp_column="date",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            prediction_length=7,
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
            uses_synthetic_id=True,
        )

        model_json_path = Path(models_artifact.path) / "DeepAR_FULL" / "model.json"
        assert model_json_path.exists()
        model_json = json.loads(model_json_path.read_text())

        assert "inference" in model_json
        schema = model_json["inference"]["input_data_schema"]
        fields = schema["instances"]["fields"]
        assert len(fields) == 2
        assert fields[0] == {"name": "date", "datatype": "string", "role": "timestamp", "required": True}
        assert fields[1] == {"name": "sales", "datatype": "number", "role": "target", "required": True}

        field_names = [f["name"] for f in fields]
        assert "__synthetic_item_id" not in field_names

        payload = model_json["inference"]["sample_payload"]
        assert payload == {"instances": [{"date": "<string>", "sales": "<number>"}]}
        assert "__synthetic_item_id" not in payload["instances"][0]

        assert "known_covariates" not in schema
        assert "known_covariates" not in payload

        pred_metadata_path = Path(models_artifact.path) / "DeepAR_FULL" / "predictor" / "predictor_metadata.json"
        pred_metadata = json.loads(pred_metadata_path.read_text())
        assert pred_metadata["uses_synthetic_id"] is True

    @mock.patch("pandas.read_parquet")
    @mock.patch("pandas.concat")
    @mock.patch("autogluon.timeseries.TimeSeriesDataFrame")
    @mock.patch("autogluon.timeseries.TimeSeriesPredictor")
    def test_inference_block_skipped_on_metadata_failure(
        self, mock_predictor_cls, mock_ts_df_cls, mock_concat, mock_read_parquet, mock_artifacts
    ):
        """model.json omits inference when covariate dtype lookup fails during schema build."""
        models_artifact, extra_train_path, html_artifact, experiment_notebook = mock_artifacts

        mock_predictor = mock.MagicMock()
        mock_predictor.leaderboard.return_value = _mock_leaderboard(["DeepAR"])
        mock_predictor.fit_summary.return_value = {"model_hyperparams": {"DeepAR": {}}}
        mock_predictor._trainer.get_model_attribute.return_value = mock.MagicMock

        mock_refit_predictor = mock.MagicMock()
        mock_refit_predictor.evaluate.return_value = {"MASE": 0.5}

        mock_predictor_cls.side_effect = [mock_predictor, mock_refit_predictor]
        _configure_predictor_api(mock_predictor_cls)

        full_train_ts = _mock_ts_df()
        full_train_ts.columns = ["sales", "promo"]
        full_train_ts.__getitem__ = mock.MagicMock(side_effect=RuntimeError("dtype lookup failed"))
        mock_ts_df_cls.from_data_frame.return_value = _mock_ts_df()
        mock_ts_df_cls.from_path.return_value = _mock_ts_df()
        mock_ts_df_cls.return_value = full_train_ts
        mock_concat.return_value = mock.MagicMock()
        mock_read_parquet.side_effect = [mock.MagicMock(), mock.MagicMock()]

        test_data = mock.MagicMock()
        test_data.path = "/tmp/test.parquet"

        autogluon_timeseries_models_training.python_func(
            target="sales",
            id_column="product_id",
            timestamp_column="date",
            train_data_path="/tmp/train.parquet",
            test_data=test_data,
            top_n=1,
            workspace_path="/tmp/workspace",
            pipeline_name="ts-pipeline-123",
            run_id="run-123",
            models_artifact=models_artifact,
            extra_train_data_path=extra_train_path,
            prediction_length=7,
            known_covariates_names=["promo"],
            html_artifact=html_artifact,
            experiment_notebook=_DEFAULT_EXPERIMENT_NOTEBOOK_ARTIFACT,
            component_status=_DEFAULT_COMPONENT_STATUS,
        )

        model_json_path = Path(models_artifact.path) / "DeepAR_FULL" / "model.json"
        assert model_json_path.exists()
        model_json = json.loads(model_json_path.read_text())
        assert "inference" not in model_json
        assert model_json["name"] == "DeepAR_FULL"
