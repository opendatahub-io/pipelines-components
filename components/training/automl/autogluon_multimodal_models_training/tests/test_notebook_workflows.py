"""Exercise the MultiModal notebook workflows without a cluster or S3 server."""

import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kfp_components.components.training.automl.shared.experiment_notebook_utils import write_experiment_notebook
from kfp_components.components.training.automl.shared.run_status import shared_automl_dir


def _template_cells(template):
    path = shared_automl_dir() / "notebook_templates" / template
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return notebook["cells"]


@pytest.mark.parametrize("experiment", [False, True])
def test_notebook_navigation_matches_other_automl_templates(experiment):
    """Keep the main sections and the contents links in execution order."""
    suffix = "_experiment_notebook.ipynb" if experiment else "_notebook.ipynb"
    references = ("tabular", "timeseries") if experiment else ("classification", "regression", "timeseries")

    def markdown(name):
        return "\n".join(
            "".join(cell["source"]) for cell in _template_cells(name + suffix) if cell["cell_type"] == "markdown"
        )

    source = markdown("multimodal")
    anchors = re.findall(r'<a id="([^"]+)"></a>', source)
    assert re.findall(r"\]\(#([^)]+)\)", source) == anchors
    pattern = r'<a id="([^"]+)"></a>\n## '
    for reference in references:
        assert re.findall(pattern, source) == re.findall(pattern, markdown(reference))
        if experiment:
            assert re.findall(r"^### .+$", source, re.MULTILINE) == re.findall(
                r"^### .+$", markdown(reference), re.MULTILINE
            )


@pytest.mark.parametrize("include_unsafe_key", [False, True])
def test_predictor_notebook_downloads_the_selected_model(tmp_path, monkeypatch, include_unsafe_key):
    """Download one complete backbone, and reject paths that escape its directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AWS_S3_ENDPOINT", "https://s3.example.test")
    monkeypatch.setenv("AWS_CA_BUNDLE", "/path/to/workbench-ca.crt")
    prefix = "pipeline/run/trainer/execution/models_artifact/efficientnet_b0/"
    files = {"model.json": '{"schema_version": 1}', "predictor/config.yaml": "some config"}
    keys = [prefix + key for key in files]
    if include_unsafe_key:
        keys.append(prefix + "../escape")
    s3 = Mock()
    paginator = s3.get_paginator.return_value
    paginator.paginate.return_value = [{"Contents": [{"Key": key} for key in keys]}]
    s3.download_file.side_effect = lambda _bucket, key, target: Path(target).write_text(files[key.removeprefix(prefix)])
    s3_client = Mock(return_value=s3)
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=s3_client))
    settings = {
        "json": json,
        "os": os,
        "Path": Path,
        "local_model_dir": None,
        "model_uri": f"s3://pipeline-artifacts/{prefix}",
        "run_id": "run",
        "model_name": "efficientnet_b0",
    }
    cells = _template_cells("multimodal_notebook.ipynb")
    download = "".join(next(cell["source"] for cell in cells if cell["id"] == "download-model"))

    if include_unsafe_key:
        with pytest.raises(ValueError, match="Unsafe model artifact key"):
            exec(download, settings)
        assert not (tmp_path / "downloaded-model/run/efficientnet_b0").exists()
    else:
        exec(download, settings)
        destination = tmp_path / "downloaded-model/run/efficientnet_b0"
        assert (destination / "predictor/config.yaml").is_file()
        assert settings["metadata"] == {"schema_version": 1}
        exec(download, settings)
        s3_client.assert_called_once()

    paginator.paginate.assert_called_once_with(Bucket="pipeline-artifacts", Prefix=prefix)
    assert s3_client.call_args.kwargs["verify"] == "/path/to/workbench-ca.crt"


@pytest.mark.parametrize("use_source_run", [False, True])
def test_experiment_version_outside_first_page(monkeypatch, use_source_run):
    """Accept an older version only when it belongs to the selected pipeline."""
    monkeypatch.setitem(sys.modules, "IPython.display", SimpleNamespace(display=Mock()))
    client = Mock()
    client.list_pipelines.return_value.pipelines = [SimpleNamespace(pipeline_id="pipeline")]
    client.list_pipeline_versions.return_value.pipeline_versions = [
        SimpleNamespace(pipeline_version_id=str(i), display_name=f"v{i}", created_at=None) for i in range(51, 1, -1)
    ]
    version = SimpleNamespace(pipeline_id="pipeline", pipeline_version_id="1")
    client.get_pipeline_version.return_value = version
    settings = {
        "client": client,
        "pipeline_name": "automl-mm",
        "pipeline_package": "",
        "pipeline_version_id": "1",
        "source_run": SimpleNamespace(pipeline_version_reference=version) if use_source_run else None,
    }
    cells = _template_cells("multimodal_experiment_notebook.ipynb")
    discover = "".join(next(cell["source"] for cell in cells if cell["id"] == "discover"))
    exec(discover, settings)
    assert settings["selected_version_id"] == "1"
    client.get_pipeline_version.assert_called_once_with(pipeline_id="pipeline", pipeline_version_id="1")

    client.get_pipeline_version.return_value = SimpleNamespace(pipeline_id="other", pipeline_version_id="1")
    with pytest.raises(ValueError, match="does not belong"):
        exec(discover, settings)


@pytest.mark.parametrize("use_local_package", [False, True])
@pytest.mark.parametrize("source_run_id", ["", "original"])
def test_experiment_notebook_submits_and_reads_leaderboard(tmp_path, monkeypatch, use_local_package, source_run_id):
    """Submit edited inputs through either KFP entry point and fetch the MultiModal leaderboard."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AWS_S3_ENDPOINT", "https://s3.example.test")
    display = Mock()
    monkeypatch.setitem(sys.modules, "IPython.display", SimpleNamespace(HTML=str, Markdown=str, display=display))
    client = Mock()
    client.list_pipelines.return_value.pipelines = [SimpleNamespace(pipeline_id="pipeline", display_name="automl-mm")]
    client.list_pipeline_versions.return_value.pipeline_versions = [
        SimpleNamespace(pipeline_version_id="version", display_name="v1", created_at="2026-12-22")
    ]
    client.run_pipeline.return_value.run_id = client.create_run_from_pipeline_package.return_value.run_id = "new-run"
    monkeypatch.setenv("KF_PIPELINES_ENDPOINT", "https://pipelines.example.test")
    monkeypatch.setenv("KFP_NAMESPACE", "project")
    monkeypatch.setenv("KFP_TOKEN", "test-token")
    monkeypatch.setitem(sys.modules, "kfp", SimpleNamespace(Client=Mock(return_value=client)))
    root = "s3://pipeline-artifacts/custom-prefix"
    data = {
        "train_data_secret_name": "data-connection",
        "train_data_bucket_name": "training-data",
        "train_data_file_key": "images/train.csv",
    }
    params = {"image_columns": ["image_path"], "label_column": "category", "task_type": "binary"}
    holdout = {"test_data_bucket_name": "test-data", "test_data_file_key": "images/test.csv"}
    reset_holdout = source_run_id and use_local_package
    source = SimpleNamespace(
        display_name="original",
        experiment_id="original-experiment",
        service_account="runner",
        pipeline_version_reference=SimpleNamespace(pipeline_id="pipeline", pipeline_version_id="original-version"),
        runtime_config=SimpleNamespace(
            parameters={**data, **params, **holdout, "eval_metric": "accuracy"}, pipeline_root=root
        ),
    )
    completed = SimpleNamespace(state="SUCCEEDED", runtime_config=None)
    client.get_run.side_effect = {"original": source, "new-run": completed}.__getitem__

    artifact_pipeline_name = "autogluon-multimodal-training-pipeline"
    prefix = f"custom-prefix/{artifact_pipeline_name}/new-run/"
    leaderboard_key = prefix + "autogluon-multimodal-models-training/execution/leaderboard"
    s3 = Mock()
    paginator = s3.get_paginator.return_value
    paginator.paginate.return_value = [
        {"Contents": [{"Key": leaderboard_key}, {"Key": prefix + "predictor/weights.bin"}]}
    ]
    s3.download_file.side_effect = lambda _bucket, _key, target: Path(target).write_text("<table>leaderboard</table>")
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=Mock(return_value=s3)))

    local_package = tmp_path / "pipeline.yaml"
    local_package.touch()
    path = write_experiment_notebook(
        output_dir=tmp_path, kind="multimodal", replacements={"<REPLACE_RUN_ID>": json.dumps(source_run_id)}
    )
    notebook = json.loads(path.read_text())
    settings = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code" or cell["id"] == "install-dependencies":
            continue
        exec("".join(cell["source"]), settings)
        if cell["id"] == "source-run":
            settings.update(pipeline_package=str(local_package) if use_local_package else "", experiment_name="")
            if not source_run_id:
                settings["artifact_root"] = root
        elif cell["id"] == "training-data-settings":
            if not source_run_id:
                settings["training_data"].update(data)
            elif reset_holdout:
                settings["training_data"].update(test_data_bucket_name="", test_data_file_key="")
        elif cell["id"] == "pipeline-settings":
            if not source_run_id:
                settings["pipeline_parameters"].update(params)
            settings["pipeline_parameters"].update(eval_metric="f1_macro", positive_class="circle")

    call = client.create_run_from_pipeline_package if use_local_package else client.run_pipeline
    call.assert_called_once()
    arguments = call.call_args.kwargs["arguments" if use_local_package else "params"]
    assert call.call_args.kwargs["pipeline_root"] == root
    if not use_local_package:
        assert call.call_args.kwargs["version_id"] == ("original-version" if source_run_id else "version")
    if source_run_id:
        assert call.call_args.kwargs["experiment_id"] == "original-experiment"
        assert call.call_args.kwargs["service_account"] == "runner"
    for key, value in holdout.items():
        if source_run_id and not reset_holdout:
            assert arguments[key] == value
        else:
            assert key not in arguments
    assert arguments["image_columns"] == ["image_path"]
    assert arguments["positive_class"] == "circle"
    assert arguments["eval_metric"] == "f1_macro"
    paginator.paginate.assert_called_once_with(Bucket="pipeline-artifacts", Prefix=prefix)
    assert s3.download_file.call_args.args[:2] == ("pipeline-artifacts", leaderboard_key)
    display.assert_called_with("<table>leaderboard</table>")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"test_data_bucket_name": "test-data"}, "both optional holdout fields"),
        ({"train_data_file_key": "images/../train.csv"}, "relative CSV manifest"),
        ({"eval_metric": "accuracy"}, "root_mean_squared_error"),
        ({"positive_class": "circle"}, "only for binary"),
        ({"image_columns": ["target"]}, "distinct from label_column"),
    ],
)
def test_preflight_rejects_incompatible_run_settings(monkeypatch, overrides, message):
    """Validate edited settings against the image loader and trainer before accessing S3."""
    cells = _template_cells("multimodal_experiment_notebook.ipynb")
    settings = {
        "source_run_id": "original",
        "source_arguments": {
            "train_data_secret_name": "data-connection",
            "train_data_bucket_name": "training-data",
            "train_data_file_key": "images/train.csv",
            "image_columns": ["image_path"],
            "label_column": "target",
            "task_type": "regression",
            **overrides,
        },
    }
    boto3 = Mock()
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    with pytest.raises(ValueError, match=message):
        for cell in cells:
            if cell["id"] in {"training-data-settings", "pipeline-settings", "preflight-checks"}:
                exec("".join(cell["source"]), settings)
    boto3.client.assert_not_called()
