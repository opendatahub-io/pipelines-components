"""Exercise the MultiModal notebook workflows without a cluster or S3 server."""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kfp_components.components.training.automl.shared.run_status import shared_automl_dir


def _code_cells(template):
    path = shared_automl_dir() / "notebook_templates" / template
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"}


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
    download = _code_cells("multimodal_notebook.ipynb")["download-model"]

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


@pytest.mark.parametrize("use_local_package", [False, True])
def test_experiment_notebook_submits_and_reads_leaderboard(tmp_path, monkeypatch, use_local_package):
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
    client.get_run.return_value = SimpleNamespace(state="SUCCEEDED", runtime_config=None)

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
    settings = {
        "os": os,
        "Path": Path,
        "datetime": datetime,
        "timezone": timezone,
        "client": client,
        "pipeline_server": "https://pipelines.example.test",
        "source_run": None,
        "source_config": None,
    }
    cells = _code_cells("multimodal_experiment_notebook.ipynb")
    exec(cells["source-run"].replace("<REPLACE_RUN_ID>", '""'), settings)
    settings.update(
        pipeline_name="automl-mm",
        pipeline_package=str(local_package) if use_local_package else "",
        namespace="project",
        kfp_ui_base_url="https://pipelines.example.test",
        artifact_root="s3://pipeline-artifacts/custom-prefix",
        source_arguments={
            "train_data_secret_name": "data-connection",
            "train_data_bucket_name": "training-data",
            "train_data_file_key": "images/train.csv",
            "image_columns": ["image_path"],
            "label_column": "category",
            "task_type": "binary",
        },
    )
    for cell_id in ("training-data-settings", "pipeline-settings", "discover"):
        exec(cells[cell_id], settings)
    settings.update(eval_metric="f1_macro", positive_class="circle")
    for cell_id in ("preflight-checks", "submit-run", "poll-run-status", "download-artifacts", "show-leaderboard"):
        exec(cells[cell_id], settings)

    call = client.create_run_from_pipeline_package if use_local_package else client.run_pipeline
    call.assert_called_once()
    arguments = call.call_args.kwargs["arguments" if use_local_package else "params"]
    assert arguments["image_columns"] == ["image_path"]
    assert arguments["positive_class"] == "circle"
    assert arguments["eval_metric"] == "f1_macro"
    paginator.paginate.assert_called_once_with(Bucket="pipeline-artifacts", Prefix=prefix)
    assert s3.download_file.call_args.args[:2] == ("pipeline-artifacts", leaderboard_key)
    display.assert_called_with("<table>leaderboard</table>")
