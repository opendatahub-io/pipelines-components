"""Verify the backbone sweep and artifacts with an isolated predictor double."""

import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from time import time
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from kfp import dsl
from kfp_components.components.training.automl.shared.experiment_notebook_utils import EXPERIMENT_NOTEBOOK_FILENAME
from kfp_components.components.training.automl.shared.run_status import shared_automl_dir

from ..component import autogluon_multimodal_models_training

CHECKPOINT_LICENSES = {
    "mobilenetv3_small_100.lamb_in1k": "Apache-2.0",
    "efficientnet_b0.ra_in1k": "Apache-2.0",
    "swin_tiny_patch4_window7_224.ms_in1k": "MIT",
}


class FakeTensor:
    """Expose the tensor type that SciPy checks when torch is loaded."""


def test_executor_loads_packaged_checkpoint_manifest(tmp_path):
    """The compiled trainer can read its manifest under the KFP executor."""
    component_path = tmp_path / "ephemeral_component.py"
    container = autogluon_multimodal_models_training.component_spec.implementation.container
    component_path.write_text(
        """
import sys
from types import ModuleType

sys.modules["autogluon"] = ModuleType("autogluon")
automm = sys.modules["autogluon.multimodal"] = ModuleType("autogluon.multimodal")
automm.MultiModalPredictor = object
torch = sys.modules["torch"] = ModuleType("torch")
torch.Tensor = type("FakeTensor", (), {})
"""
        + container.command[-1],
        encoding="utf-8",
    )
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    executor_input = {
        "inputs": {
            "parameterValues": {
                "split_manifest_path": "splits.json",
                "workspace_path": str(tmp_path),
                "use_gpu": False,
            }
        },
        "outputs": {
            "outputFile": str(tmp_path / "executor-output.json"),
            "artifacts": {
                name: {"artifacts": [{"uri": str(tmp_path / name)}]}
                for name in ("models_artifact", "leaderboard", "component_status", "experiment_notebook")
            },
        },
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "kfp.dsl.executor_main",
            "--component_module_path",
            str(component_path),
            "--function_to_execute",
            "autogluon_multimodal_models_training",
            "--executor_input",
            json.dumps(executor_input),
        ],
        env={**os.environ, "_KFP_RUNTIME": "true", "AUTOMM_CHECKPOINT_DIR": str(checkpoint_dir)},
        capture_output=True,
        text=True,
        check=False,
    )
    # An empty checkpoint directory stops after the manifest has been read.
    checkpoint_file = checkpoint_dir / "mobilenetv3_small_100.lamb_in1k" / "config.json"
    assert result.returncode != 0
    assert f"Missing AutoMM image checkpoint file: {checkpoint_file}" in result.stderr, result.stderr


@pytest.mark.parametrize(
    ("pipeline_server", "expected_host"),
    [
        ("http://pipelines.example.test", None),
        ("https:///pipelines", None),
        ("https://pipelines.example.test:invalid", None),
        ("https://bad host", None),
        ("https://[::1", None),
        ("https://pipelines.example.test", "https://pipelines.example.test"),
        ("HTTPS://pipelines.example.test:8443/pipelines", "https://pipelines.example.test:8443/pipelines"),
    ],
)
def test_experiment_notebook_validates_server_before_accessing_token(monkeypatch, pipeline_server, expected_host):
    """Validate the endpoint before reading credentials or starting a KFP client."""
    template = shared_automl_dir() / "notebook_templates" / "multimodal_experiment_notebook.ipynb"
    notebook = json.loads(template.read_text(encoding="utf-8"))
    source = "".join(next(cell["source"] for cell in notebook["cells"] if cell["id"] == "connect"))
    read_env = Mock(return_value=None)
    prompt = Mock(return_value="test-token")
    client = Mock()
    client.return_value.get_run.return_value.runtime_config.parameters = {}
    monkeypatch.setitem(sys.modules, "os", SimpleNamespace(environ=SimpleNamespace(get=read_env)))
    monkeypatch.setitem(sys.modules, "getpass", SimpleNamespace(getpass=prompt))
    monkeypatch.setitem(sys.modules, "kfp", SimpleNamespace(Client=client))
    settings = {"source_run_id": "test-run", "pipeline_server": pipeline_server, "namespace": "test-project"}

    if expected_host is None:
        with pytest.raises(ValueError, match="HTTPS endpoint with a hostname"):
            exec(source, settings)
        read_env.assert_not_called()
        prompt.assert_not_called()
        client.assert_not_called()
    else:
        exec(source, settings)
        read_env.assert_called_once_with("KFP_TOKEN")
        prompt.assert_called_once()
        client.assert_called_once_with(host=expected_host, namespace="test-project", existing_token="test-token")


def _run_predictor_notebook(notebook, model_dir, monkeypatch):
    """Run the generated cells in order from the packaged notebooks directory."""
    monkeypatch.chdir(model_dir / "notebooks")
    Path("example.jpg").touch()
    displayed = []
    monkeypatch.setitem(sys.modules, "IPython.display", SimpleNamespace(display=displayed.append))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and cell["id"] != "setup-dependencies":
            exec("".join(cell["source"]), namespace)
    assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert namespace["score_df"].to_dict("list") == {"image": [str(Path("example.jpg").resolve())]}
    return displayed


@pytest.mark.parametrize(
    ("fail_mobilenet", "fail_holdout", "checkpoint_mode"),
    [
        (False, "", ""),
        (True, "", ""),
        (False, "all", ""),
        (False, "top", ""),
        (False, "", "image"),
        (False, "", "missing"),
    ],
)
def test_curated_sweep_ranks_on_selection_and_preserves_completed_models(
    tmp_path, monkeypatch, fail_mobilenet, fail_holdout, checkpoint_mode
):
    """Rank on selection before scoring holdout, while retaining successful predictors."""
    import pandas as pd

    calls = []
    checkpoint_root = tmp_path / "checkpoints"
    if checkpoint_mode:
        monkeypatch.setenv("AUTOMM_CHECKPOINT_DIR", str(checkpoint_root))
    if checkpoint_mode == "image":
        for checkpoint in CHECKPOINT_LICENSES:
            directory = checkpoint_root / checkpoint
            directory.mkdir(parents=True)
            for filename in ("config.json", "pytorch_model.bin"):
                (directory / filename).touch()

    class Predictor:
        class_labels = ["bag", "shoe"]

        def __init__(self, **settings):
            assert settings["problem_type"] == "binary"
            assert settings["label"] == "label"

        def fit(self, *, train_data, tuning_data, standalone, hyperparameters, **kwargs):
            assert kwargs["column_types"] == {"image": "image_path"}
            assert [Path(image).name for image in train_data["image"]] == ["train.png"]
            assert [Path(image).name for image in tuning_data["image"]] == ["tune.png"]
            assert hyperparameters["model.names"] == ["timm_image"]
            assert hyperparameters["env.accelerator"] == "cpu"
            assert hyperparameters["env.num_gpus"] == 0
            assert standalone is True
            self.checkpoint = hyperparameters["model.timm_image.checkpoint_name"]
            checkpoint = Path(self.checkpoint).name
            assert checkpoint in CHECKPOINT_LICENSES
            assert self.checkpoint == (str(checkpoint_root / checkpoint) if checkpoint_mode == "image" else checkpoint)
            self.backbone = checkpoint.partition(".")[0]
            calls.append(("fit", self.backbone))
            if fail_mobilenet and self.backbone.startswith("mobile"):
                raise RuntimeError("private checkpoint error")

        def save(self, path, *, standalone):
            assert standalone is True
            Path(path).mkdir()
            (Path(path) / "mock").write_text(self.backbone)
            (Path(path) / "config.yaml").write_text(
                json.dumps({"model": {"timm_image": {"checkpoint_name": self.checkpoint}}}),
                encoding="utf-8",
            )

        @classmethod
        def load(cls, path, *, verbosity):
            instance = cls(problem_type="binary", label="label")
            instance.backbone = (Path(path) / "mock").read_text()
            return instance

        def set_num_gpus(self, count):
            assert count == 0

        def predict(self, data, *, as_pandas):
            assert list(data.columns) == ["image"]
            split = Path(data["image"].iloc[0]).stem.rsplit("-", 1)[0]
            if split == "example":
                return ["shoe"]
            assert split in {"selection", "holdout"}
            calls.append((split, self.backbone))
            if split == "holdout" and (
                fail_holdout == "all" or (fail_holdout == "top" and self.backbone.startswith("mobile"))
            ):
                raise RuntimeError("Private inference path")
            correct = (split == "selection") == self.backbone.startswith("mobile")
            return ["bag", "shoe"] if correct else ["bag", "bag"]

        def predict_proba(self, data, *, as_pandas, as_multiclass):
            assert as_pandas and as_multiclass
            if Path(data["image"].iloc[0]).name == "example.jpg":
                return pd.DataFrame({"shoe": [0.9], "bag": [0.1]})
            assert all(Path(image).name.startswith("holdout-") for image in data["image"])
            return pd.DataFrame({"shoe": [0.1, 0.3], "bag": [0.9, 0.7]})

    automm = ModuleType("autogluon.multimodal")
    automm.MultiModalPredictor = Predictor
    monkeypatch.setitem(sys.modules, "autogluon", ModuleType("autogluon"))
    monkeypatch.setitem(sys.modules, "autogluon.multimodal", automm)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="2.13.0a0", Tensor=FakeTensor))
    versions = {"autogluon.multimodal": "1.6.3", "torch": "2.13.0", "timm": "1.0.3"}
    monkeypatch.setattr(importlib.metadata, "version", versions.__getitem__)

    split_path = tmp_path / "splits.json"
    split_path.write_text(
        json.dumps(
            {
                "splits": {
                    "train": [{"image": "train.png", "label": "bag"}],
                    "tuning": [{"image": "tune.png", "label": "shoe"}],
                    "selection": [{"image": f"selection-{label}.png", "label": label} for label in ("bag", "shoe")],
                    "holdout": [{"image": f"holdout-{label}.png", "label": label} for label in ("bag", "shoe")],
                },
                "data_quality": {"seed": 42},
                "task_type": "binary",
            }
        ),
        encoding="utf-8",
    )
    model = dsl.Model(uri=str(tmp_path / "model"))
    leaderboard = dsl.HTML(uri=str(tmp_path / "leaderboard.html"))
    component_status = dsl.Artifact(uri=str(tmp_path / "status"))
    experiment = dsl.Artifact(uri=str(tmp_path / "experiment-notebook"))
    run_training = autogluon_multimodal_models_training.python_func
    arguments = (str(split_path), str(tmp_path), model, leaderboard, component_status, experiment)
    if checkpoint_mode == "missing":
        with pytest.raises(FileNotFoundError, match="Missing AutoMM image checkpoint file"):
            run_training(*arguments, use_gpu=False)
        assert not calls
        return
    if fail_holdout == "all":
        with pytest.raises(RuntimeError, match="No AutoMM backbone completed holdout evaluation"):
            run_training(*arguments, use_gpu=False)
        status = json.loads((Path(component_status.path) / "component_status.json").read_text())
        assert status["stages"][-1]["status"]["state"] == "failed"
        return

    ranking_metric = "f1_macro" if fail_mobilenet else ""
    positive_class = "bag" if fail_mobilenet else ""
    result = run_training(
        *arguments, use_gpu=False, eval_metric=ranking_metric, positive_class=positive_class, run_id="source-run-id"
    )
    html = Path(leaderboard.path).read_text()
    assert "Model performance summary" not in html
    assert "No tuning measurements were recorded." in html
    assert "Holdout scores use 2 unseen images" in html
    assert "Best model:" not in html
    if fail_holdout == "top":
        assert result == f"{model.uri}/mobilenetv3_small_100"
        assert "Top on selection: <b>MobileNetV3 Small</b> · Holdout unavailable" in html
        assert "<td>Holdout unavailable</td>" in html
        return

    mobile, efficientnet, swin = (checkpoint.partition(".")[0] for checkpoint in CHECKPOINT_LICENSES)
    winner = efficientnet if fail_mobilenet else mobile
    assert result == f"{model.uri}/{winner}"
    expected_calls = [("fit", mobile)]
    if fail_mobilenet:
        assert not (Path(model.path) / mobile).exists()
    else:
        expected_calls.append(("selection", mobile))
    expected_calls.extend((stage, backbone) for backbone in (efficientnet, swin) for stage in ("fit", "selection"))
    ranked = [efficientnet, swin] if fail_mobilenet else [mobile, efficientnet, swin]
    expected_calls.extend(("holdout", backbone) for backbone in ranked)
    assert calls == expected_calls

    metadata = json.loads((Path(result) / "model.json").read_text())
    assert metadata["torch_version"] == "2.13.0a0"
    assert metadata["torch_distribution_version"] == "2.13.0"
    assert metadata["eval_metric"]["split"] == "selection"
    assert metadata["eval_metric"]["name"] == (ranking_metric or "accuracy")
    assert metadata["class_order"] == ["bag", "shoe"]
    assert metadata["checkpoint"]["license"] == "Apache-2.0"
    assert metadata["rank"] == 1
    assert metadata["location"] == {
        "model_directory": winner,
        "predictor": f"{winner}/predictor",
        "notebook": f"{winner}/notebooks/automl_predictor_notebook.ipynb",
        "metrics": f"{winner}/metrics",
    }
    results = Path(result) / "metrics"
    holdout = json.loads((results / "metrics.json").read_text())
    selection = json.loads((results / "selection_metrics.json").read_text())
    assert set(holdout) == {"accuracy", "balanced_accuracy", "f1_macro"}
    assert holdout["accuracy"] == (1.0 if fail_mobilenet else 0.5)
    assert metadata["metrics"]["test_data"] == holdout
    assert selection["split"] == "selection"
    assert selection["accuracy"] == (0.5 if fail_mobilenet else 1.0)
    assert json.loads((results / "confusion_matrix.json").read_text()) == {
        "bag": {"bag": 1, "shoe": 0},
        "shoe": {"bag": 0 if fail_mobilenet else 1, "shoe": 1 if fail_mobilenet else 0},
    }
    report = json.loads((results / "classification_report.json").read_text())
    expected_recall = 1.0 if fail_mobilenet else 0.0
    assert report["per_class"]["shoe"] == {
        "precision": expected_recall,
        "recall": expected_recall,
        "f1_score": expected_recall,
        "support": 1,
    }
    curves = json.loads((results / "curves.json").read_text())
    assert curves["positive_class"] == (positive_class or "shoe")
    assert curves["num_samples"] == 2
    assert curves["roc_curve"]["auc"] == 1.0
    assert curves["precision_recall_curve"]["average_precision"] == 1.0

    assert "AutoML Multimodal Leaderboard" in html
    assert f"by <b>selection {'macro F1' if fail_mobilenet else 'accuracy'}</b>" in html
    ranking_label = "macro F1" if fail_mobilenet else "accuracy"
    assert f"<th>Selection {ranking_label} ↑</th><th>Holdout {ranking_label}</th>" in html
    assert "<th>Checkpoint</th>" not in html
    assert "<dt>Checkpoint</dt>" in html
    assert "<dt>Weight license</dt><dd>MIT</dd>" in html
    assert '<tr class="rank-1"><td>1</td>' in html
    assert html.count('class="rank-1"') == 1
    assert leaderboard.metadata["display_name"] == "automl_leaderboard"
    rows = json.loads(leaderboard.metadata["data"])
    completed_rows = rows[:-1] if fail_mobilenet else rows
    assert [row["model"] for row in completed_rows] == ranked
    for row in completed_rows:
        expected_license = CHECKPOINT_LICENSES[row["checkpoint"]]
        assert row["checkpoint_license"] == expected_license
        model_dir = Path(model.path) / row["model"]
        row_metadata = json.loads((model_dir / "model.json").read_text())
        assert row_metadata["checkpoint"]["license"] == expected_license
        if checkpoint_mode == "image":
            import yaml

            config = yaml.safe_load((model_dir / "predictor/config.yaml").read_text())
            assert config["model"]["timm_image"]["checkpoint_name"] == row["checkpoint"]
    first, second = rows[:2]
    assert first["model"] == winner
    assert first["rank"] == 1
    assert first["holdout_accuracy"] == holdout["accuracy"]
    assert first["holdout_f1_macro"] == holdout["f1_macro"]
    assert first["selection_accuracy"] == selection["accuracy"]
    assert first["predictor"] == f"{result}/predictor"
    assert first["checkpoint"] == metadata["checkpoint"]["id"]
    assert first["checkpoint_license"] == "Apache-2.0"
    if fail_mobilenet:
        assert rows[-1] == {"model": mobile, "status": "failed", "failure_type": "RuntimeError"}
        assert "<tr><td></td><td>MobileNetV3 Small</td>" in html
        assert "Training failed" in html
        assert 'data-uri=""' not in html
    else:
        assert second["rank"] == 2
        assert second["holdout_accuracy"] > first["holdout_accuracy"]
    assert html.count('class="uri-link"') == 2 * len(ranked)
    notebook = json.loads(Path(first["notebook"]).read_text())
    model_settings = next(cell for cell in notebook["cells"] if cell["id"] == "model-settings")
    assert f'model_uri = "{result}"\n' in model_settings["source"]
    load_cell = next(cell for cell in notebook["cells"] if cell["id"] == "load-model")
    assert "MultiModalPredictor.load" in "".join(load_cell["source"])
    holdout_cell = next(cell for cell in notebook["cells"] if cell["id"] == "holdout-results")
    assert "classification_report.json" in "".join(holdout_cell["source"])
    assert "bag.png" not in json.dumps(notebook)
    from matplotlib import pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: plt.close())
    displayed = _run_predictor_notebook(notebook, Path(result), monkeypatch)
    assert displayed[-2].index.name == "Actual"
    assert displayed[-2].columns.name == "Predicted"
    assert displayed[-1].to_dict("list") == {"shoe": [0.9], "bag": [0.1]}
    assert json.loads(model.metadata["model_names"])[0] == winner
    assert model.metadata["context"]["models"][0] == metadata
    experiment_doc = json.loads((Path(experiment.path) / EXPERIMENT_NOTEBOOK_FILENAME).read_text())
    source_run = next(cell for cell in experiment_doc["cells"] if cell["id"] == "source-run")
    assert source_run["source"][0] == 'source_run_id = "source-run-id"\n'
    assert experiment.metadata["display_name"] == "automl_experiment_notebook"

    status = json.loads((Path(component_status.path) / "component_status.json").read_text())
    assert [(stage["id"], stage["status"]["state"]) for stage in status["stages"]] == [
        ("prepare_training", "completed"),
        ("train_backbones", "completed"),
        ("rank_backbones", "completed"),
        ("evaluate_holdout", "completed"),
        ("publish_results", "completed"),
    ]
    assert status["stages"][1]["metrics"]["failed"] == int(fail_mobilenet)
    assert status["stages"][1]["metrics"]["completed"] == len(ranked)


@pytest.mark.parametrize(
    ("eval_metric", "winner", "ranking_label"),
    [("", "mobilenetv3_small_100", "RMSE"), ("mean_absolute_error", "efficientnet_b0", "MAE")],
)
def test_regression_ranks_by_lower_error_and_exports_numeric_scores(
    tmp_path, monkeypatch, eval_metric, winner, ranking_label
):
    """Train on numeric targets and publish regression scores, metadata, and a reusable notebook."""
    from matplotlib.axes import Axes
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    plotted = []
    plot = Axes.plot

    def record_plot(axis, positions, values, **kwargs):
        plotted.append((list(positions), list(values)))
        return plot(axis, positions, values, **kwargs)

    monkeypatch.setattr(Axes, "plot", record_plot)

    class Predictor:
        def __init__(self, **settings):
            assert settings["problem_type"] == "regression"
            assert settings["eval_metric"] == "root_mean_squared_error"
            self.fit_path = settings.get("path")

        def fit(self, *, train_data, tuning_data, hyperparameters, **kwargs):
            assert train_data["label"].dtype.kind == tuning_data["label"].dtype.kind == "f"
            assert kwargs["column_types"] == {"image": "image_path", "label": "numerical"}
            self.backbone = hyperparameters["model.timm_image.checkpoint_name"].split(".")[0]
            writer = EventFileWriter(self.fit_path)
            try:
                for step, score in ((1, 3.0), (1, 2.5), (2, float("nan")), (3, 1.5)):
                    summary = Summary(value=[Summary.Value(tag="val_root_mean_squared_error", simple_value=score)])
                    writer.add_event(Event(wall_time=time(), step=step, summary=summary))
            finally:
                writer.close()

        def save(self, path, *, standalone):
            Path(path).write_text(self.backbone)

        @classmethod
        def load(cls, path, *, verbosity):
            model = cls(problem_type="regression", eval_metric="root_mean_squared_error")
            model.backbone = Path(path).read_text()
            return model

        def set_num_gpus(self, count):
            assert count == 0

        def predict(self, data, *, as_pandas=False):
            assert list(data.columns) == ["image"]
            if self.backbone == "swin_tiny_patch4_window7_224":
                return [0.0] * len(data)
            if len(data) == 1:
                return 1.0 if self.backbone == "efficientnet_b0" else 3.2
            if self.backbone == "efficientnet_b0":
                return [1.0, 9.0]
            return [3.2, 7.2]

    automm = ModuleType("autogluon.multimodal")
    automm.MultiModalPredictor = Predictor
    monkeypatch.setitem(sys.modules, "autogluon", ModuleType("autogluon"))
    monkeypatch.setitem(sys.modules, "autogluon.multimodal", automm)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="2.10.0", Tensor=FakeTensor))
    versions = {"autogluon.multimodal": "1.6.3", "torch": "2.10.0", "timm": "1.0.3"}
    monkeypatch.setattr(importlib.metadata, "version", versions.__getitem__)

    split_path = tmp_path / "splits.json"
    split_path.write_text(
        json.dumps(
            {
                "splits": {
                    split: [{"image": f"{split}-{row}.png", "label": label} for row, label in enumerate(labels)]
                    for split, labels in {
                        "train": [2.0, 6.0] if eval_metric else [2.0, 2.0],
                        "tuning": [3.0],
                        "selection": [1.0, 5.0],
                        "holdout": [2.0],
                    }.items()
                },
                "data_quality": {"seed": 42},
                "task_type": "regression",
                "label_column": "wheat_head_count",
            }
        ),
        encoding="utf-8",
    )
    model = dsl.Model(uri=str(tmp_path / "model"))
    leaderboard = dsl.HTML(uri=str(tmp_path / "leaderboard.html"))
    result = autogluon_multimodal_models_training.python_func(
        split_path.name,
        str(tmp_path),
        model,
        leaderboard,
        dsl.Artifact(uri=str(tmp_path / "status")),
        dsl.Artifact(uri=str(tmp_path / "experiment")),
        use_gpu=False,
        eval_metric=eval_metric,
    )

    model_dir = Path(result)
    assert model_dir.name == winner
    metadata = json.loads((model_dir / "model.json").read_text())
    assert metadata["rank"] == 1
    assert metadata["task_type"] == "regression"
    assert metadata["eval_metric"] == {
        "name": eval_metric or "root_mean_squared_error",
        "higher_is_better": False,
        "split": "selection",
    }
    assert "class_order" not in metadata
    results = model_dir / "metrics"
    holdout = json.loads((results / "metrics.json").read_text())
    expected_error = 1.0 if winner == "efficientnet_b0" else 1.2
    expected_holdout = {"root_mean_squared_error": expected_error, "mean_absolute_error": expected_error}
    assert holdout == pytest.approx(expected_holdout)
    assert metadata["metrics"]["test_data"] == holdout
    assert {path.name for path in results.iterdir()} == {
        "metrics.json",
        "holdout_metrics.json",
        "selection_metrics.json",
        "training_progress.json",
        "training_summary.json",
    }
    history = json.loads((results / "training_progress.json").read_text())
    assert history["split"] == "tuning"
    assert history["metric"] == "root_mean_squared_error"
    assert [point["step"] for point in history["points"]] == [1, 1, 3]
    expected_values = [6.0, 5.0, 3.0] if eval_metric else [3.0, 2.5, 1.5]
    assert [point["value"] for point in history["points"]] == expected_values
    assert all(point["elapsed_seconds"] >= 0 for point in history["points"])
    assert plotted[:3] == [([1, 3], expected_values[1:])] * 3
    assert [values for _, values in plotted[3:]] == [expected_values] * 3
    rows = json.loads(leaderboard.metadata["data"])
    assert {row["checkpoint"]: row["checkpoint_license"] for row in rows} == CHECKPOINT_LICENSES
    assert all(row["holdout_status"] == "completed" for row in rows)
    first, second = rows[:2]
    assert first["model"] == winner
    assert (
        first[f"selection_{metadata['eval_metric']['name']}"] < second[f"selection_{metadata['eval_metric']['name']}"]
    )
    html = Path(leaderboard.path).read_text()
    assert f"by <b>selection {ranking_label}</b>" in html
    assert f"<th>Selection {ranking_label} ↓</th><th>Holdout {ranking_label}</th>" in html
    assert "<th>Holdout RMSE</th>" in html
    assert "<th>Holdout MAE</th>" in html
    assert "Model performance summary" not in html
    assert "Holdout scores use 1 unseen image" in html
    assert "Errors are in target units (wheat head count)" in html
    assert html.index("</table>") < html.index("<summary>Training progress</summary>")
    assert 'id="training-progress-step" type="radio" name="training-progress-view" checked' in html
    assert "Tuning RMSE by training step" in html
    assert "Tuning RMSE by elapsed fit time" in html
    assert html.count("data:image/png;base64,") == 2

    notebook = json.loads((Path(model.path) / metadata["location"]["notebook"]).read_text())
    displayed = _run_predictor_notebook(notebook, model_dir, monkeypatch)
    assert len(displayed) == 2
    assert displayed[0]["split"].item() == "selection"
    assert "Holdout score" in displayed[1]
