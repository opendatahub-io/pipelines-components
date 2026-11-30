"""Verify the backbone sweep and artifacts with an isolated predictor double."""

import importlib.metadata
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from kfp import dsl

from ..component import autogluon_multimodal_models_training


@pytest.mark.parametrize(("fail_mobilenet", "fail_holdout"), [(False, False), (True, False), (False, True)])
def test_curated_sweep_ranks_on_selection_and_preserves_completed_models(
    tmp_path, monkeypatch, fail_mobilenet, fail_holdout
):
    """Rank on selection before scoring holdout, while retaining successful predictors."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sklearn.metrics")
    calls = []

    class Predictor:
        class_labels = ["bag", "shoe"]

        def __init__(self, **settings):
            assert settings["problem_type"] == "binary"
            assert settings["label"] == "label"

        def fit(self, *, train_data, tuning_data, standalone, hyperparameters, **kwargs):
            assert [Path(image).name for image in train_data["image"]] == ["train.png"]
            assert [Path(image).name for image in tuning_data["image"]] == ["tune.png"]
            assert hyperparameters["model.names"] == ["timm_image"]
            assert hyperparameters["env.accelerator"] == "cpu"
            assert hyperparameters["env.num_gpus"] == 0
            assert standalone is True
            checkpoint = hyperparameters["model.timm_image.checkpoint_name"]
            assert checkpoint in {"resnet18.a1_in1k", "mobilenetv3_small_100.lamb_in1k"}
            self.backbone = checkpoint.partition(".")[0]
            calls.append(("fit", self.backbone))
            if fail_mobilenet and self.backbone.startswith("mobile"):
                raise RuntimeError("private checkpoint error")

        def save(self, path, *, standalone):
            assert standalone is True
            Path(path).mkdir()
            (Path(path) / "mock").write_text(self.backbone)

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
            assert split in {"selection", "holdout"}
            calls.append((split, self.backbone))
            if fail_holdout and split == "holdout":
                raise RuntimeError("Private inference path")
            correct = (split == "selection") == self.backbone.startswith("mobile")
            return ["bag", "shoe"] if correct else ["bag", "bag"]

        def predict_proba(self, data, *, as_pandas, as_multiclass):
            assert as_pandas and as_multiclass
            assert all(Path(image).name.startswith("holdout-") for image in data["image"])
            return pd.DataFrame({"shoe": [0.1, 0.3], "bag": [0.9, 0.7]})

    automm = ModuleType("autogluon.multimodal")
    automm.MultiModalPredictor = Predictor
    monkeypatch.setitem(sys.modules, "autogluon", ModuleType("autogluon"))
    monkeypatch.setitem(sys.modules, "autogluon.multimodal", automm)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="2.8.0"))
    monkeypatch.setattr(importlib.metadata, "version", {"autogluon.multimodal": "1.5.0", "timm": "1.0.3"}.__getitem__)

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
    metrics = dsl.Metrics(uri=str(tmp_path / "metrics"))
    leaderboard = dsl.HTML(uri=str(tmp_path / "leaderboard.html"))
    component_status = dsl.Artifact(uri=str(tmp_path / "status"))
    experiment = dsl.Artifact(uri=str(tmp_path / "experiment-notebook"))
    run_training = autogluon_multimodal_models_training.python_func
    arguments = (str(split_path), model, metrics, leaderboard, component_status, experiment)
    if fail_holdout:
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

    resnet = "resnet18"
    mobile = "mobilenetv3_small_100"
    winner = resnet if fail_mobilenet else mobile
    assert result == f"{model.uri}/{winner}"
    assert calls[:3] == [("fit", resnet), ("selection", resnet), ("fit", mobile)]
    if fail_mobilenet:
        assert calls[3:] == [("holdout", resnet)]
        assert not (Path(model.path) / mobile).exists()
    else:
        assert calls[3:] == [("selection", mobile), ("holdout", mobile), ("holdout", resnet)]

    metadata = json.loads((Path(result) / "model.json").read_text())
    assert metadata["eval_metric"]["split"] == "selection"
    assert metadata["eval_metric"]["name"] == (ranking_metric or "accuracy")
    assert metadata["class_order"] == ["bag", "shoe"]
    assert metadata["checkpoint"]["license"] == "Apache-2.0"
    assert metadata["rank"] == 1
    assert metadata["location"] == {
        "model_directory": winner,
        "predictor": f"{winner}/predictor",
        "notebook": f"{winner}/notebooks/automl_multimodal_predictor_notebook.ipynb",
        "metrics": f"{winner}/metrics",
    }
    assert metrics.metadata["holdout_accuracy"] == (1.0 if fail_mobilenet else 0.5)
    assert metrics.metadata["selection_accuracy"] == (0.5 if fail_mobilenet else 1.0)
    results = Path(result) / "metrics"
    holdout = json.loads((results / "metrics.json").read_text())
    selection = json.loads((results / "selection_metrics.json").read_text())
    assert set(holdout) == {"accuracy", "balanced_accuracy", "f1_macro"}
    assert holdout["accuracy"] == metrics.metadata["holdout_accuracy"]
    assert holdout["f1_macro"] == metrics.metadata["holdout_f1_macro"]
    assert metadata["metrics"]["test_data"] == holdout
    assert selection["split"] == "selection"
    assert selection["accuracy"] == metrics.metadata["selection_accuracy"]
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

    html = Path(leaderboard.path).read_text()
    assert "AutoML Multimodal Leaderboard" in html
    assert f"by <b>selection {'macro F1' if fail_mobilenet else 'accuracy'}</b>" in html
    assert "<th>Holdout accuracy</th>" in html
    assert '<tr class="rank-1"><td>1</td>' in html
    assert html.count('class="rank-1"') == 1
    assert leaderboard.metadata["display_name"] == "automl_leaderboard"
    first, second = json.loads(leaderboard.metadata["data"])
    assert first["model"] == winner
    assert first["rank"] == 1
    assert first["predictor"] == f"{result}/predictor"
    assert first["checkpoint"] == metadata["checkpoint"]["id"]
    assert first["checkpoint_license"] == "Apache-2.0"
    if fail_mobilenet:
        assert second == {"model": mobile, "status": "failed", "failure_type": "RuntimeError"}
        assert f"<tr><td></td><td>{mobile}</td>" in html
        assert html.count('class="uri-link"') == 2
        assert 'data-uri=""' not in html
    else:
        assert second["rank"] == 2
        assert second["holdout_accuracy"] > first["holdout_accuracy"]
        assert html.count('class="uri-link"') == 4
    notebook = json.loads(Path(first["notebook"]).read_text())
    assert "MultiModalPredictor.load" in "".join(notebook["cells"][-1]["source"])
    assert "classification_report.json" in "".join(notebook["cells"][2]["source"])
    assert "bag.png" not in json.dumps(notebook)
    assert json.loads(model.metadata["model_names"])[0] == winner
    assert model.metadata["context"]["models"][0] == metadata
    experiment_doc = json.loads((Path(experiment.path) / "automl_multimodal_experiment_notebook.ipynb").read_text())
    assert experiment_doc["cells"][1]["source"][0] == "source_run_id = 'source-run-id'\n"

    status = json.loads((Path(component_status.path) / "component_status.json").read_text())
    assert [(stage["id"], stage["status"]["state"]) for stage in status["stages"]] == [
        ("prepare_training", "completed"),
        ("train_backbones", "completed"),
        ("rank_backbones", "completed"),
        ("evaluate_holdout", "completed"),
        ("publish_results", "completed"),
    ]
    assert status["stages"][1]["metrics"]["failed"] == int(fail_mobilenet)
