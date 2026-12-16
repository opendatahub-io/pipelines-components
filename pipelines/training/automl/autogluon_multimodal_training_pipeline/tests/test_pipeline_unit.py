"""Check the GPU, Secret, and artifact bindings in compiled AutoMM specs."""

import subprocess
import sys

import pytest
from kfp.compiler import Compiler
from kfp.dsl import WORKSPACE_PATH_PLACEHOLDER

from .. import autogluon_multimodal_training_pipeline, create_autogluon_multimodal_training_pipeline


@pytest.mark.parametrize("use_gpu", [True, False])
@pytest.mark.parametrize("image_mode", ["default", "mirror", "prebuilt"])
def test_compiled_prototype(tmp_path, use_gpu, image_mode):
    """Keep credentials on the loader and request a GPU only for the GPU profile."""
    import yaml

    image = "quay.io/example/automm:prototype"
    output = tmp_path / "pipeline.yaml"
    options = {
        "default": {},
        "mirror": {"trainer_image": image},
        "prebuilt": {"runtime_image": image},
    }[image_mode]
    pipeline = (
        autogluon_multimodal_training_pipeline
        if use_gpu and image_mode == "default"
        else create_autogluon_multimodal_training_pipeline(use_gpu=use_gpu, **options)
    )
    Compiler().compile(pipeline, str(output))
    spec, platforms = yaml.safe_load_all(output.read_text())
    root = spec["root"]
    assert root["inputDefinitions"]["parameters"]["image_columns"]["parameterType"] == "LIST"
    for name in ("eval_metric", "positive_class", "test_data_bucket_name", "test_data_file_key"):
        assert root["inputDefinitions"]["parameters"][name]["defaultValue"] == ""
    assert set(root["outputDefinitions"]["artifacts"]) == {
        "model",
        "data_quality",
        "leaderboard",
        "experiment_notebook",
        "component_stage_map",
        "loader_status",
        "training_status",
    }
    assert root["outputDefinitions"]["artifacts"]["leaderboard"]["artifactType"]["schemaTitle"] == "system.HTML"
    assert "model_uri" in root["outputDefinitions"]["parameters"]
    tasks = root["dag"]["tasks"]
    trainer_task = tasks["autogluon-multimodal-models-training"]
    trainer_component = spec["components"][trainer_task["componentRef"]["name"]]
    assert "metrics" not in trainer_component["outputDefinitions"]["artifacts"]
    workspace_input = trainer_task["inputs"]["parameters"]["workspace_path"]
    assert workspace_input["runtimeValue"]["constant"] == WORKSPACE_PATH_PLACEHOLDER
    assert tasks["multimodal-image-data-loader"]["dependentTasks"] == ["publish-component-stage-map"]
    assert (
        root["dag"]["outputs"]["artifacts"]["model"]["artifactSelectors"][0]["outputArtifactKey"] == "models_artifact"
    )
    stage_map_inputs = tasks["publish-component-stage-map"]["inputs"]["parameters"]
    assert stage_map_inputs["run_id"]["runtimeValue"]["constant"] == "{{$.pipeline_job_uuid}}"
    assert stage_map_inputs["pipeline_id"]["runtimeValue"]["constant"] == "autogluon-multimodal-training-pipeline"

    executors = spec["deploymentSpec"]["executors"]
    loader = executors["exec-multimodal-image-data-loader"]["container"]
    loader_setup = tmp_path / "loader_setup.py"
    loader_setup.write_text(
        loader["command"][-1]
        + """
from pathlib import Path
import component_status

asset_file = Path(__KFP_EMBEDDED_ASSET_FILE)
assert asset_file == Path(__KFP_EMBEDDED_ASSET_DIR) / "component_status.py"
assert Path(component_status.__file__) == asset_file
assert callable(component_status.ComponentStatusTracker)
""",
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(loader_setup)], check=True)
    trainer = executors["exec-autogluon-multimodal-models-training"]["container"]
    assert all(part.isascii() for part in trainer["command"])
    publisher = executors["exec-publish-component-stage-map"]["container"]
    assert "__KFP_EMBEDDED_ASSET_DIR" in trainer["command"][-1]
    assert "__KFP_EMBEDDED_ASSET_FILE" in publisher["command"][-1]
    if image_mode == "prebuilt":
        assert loader["image"] == trainer["image"] == publisher["image"] == image
        assert all("pip install" not in container["command"][2] for container in (loader, trainer, publisher))
        assert {env["name"]: env["value"] for env in trainer["env"]} == {
            "AUTOMM_CHECKPOINT_DIR": "/opt/automm/checkpoints",
            "HF_HUB_OFFLINE": "1",
        }
    else:
        assert loader["image"] == "registry.access.redhat.com/ubi9/python-312:latest"
        assert publisher["image"] == loader["image"]
        assert "kfp==2.16.1" in publisher["command"][2]
        assert "boto3" in loader["command"][2]
        assert "autogluon.multimodal" not in loader["command"][2]
        expected_image = (
            "docker.io/pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime" if image_mode == "default" else image
        )
        assert trainer["image"] == expected_image
        assert "autogluon.multimodal==1.6.3" in trainer["command"][2]
        assert "torch==2.10.0" in trainer["command"][2]
        assert "torchvision==0.25.0" in trainer["command"][2]
        assert {env["name"]: env["value"] for env in trainer["env"]} == {
            "HOME": "/tmp",
            "PIP_USER": "1",
            "PIP_BREAK_SYSTEM_PACKAGES": "1",
        }

    accelerator = trainer["resources"].get("accelerator")
    if use_gpu:
        assert accelerator["resourceType"] == "nvidia.com/gpu"
        assert accelerator["resourceCount"] == "1"
    else:
        assert accelerator is None

    kubernetes = platforms["platforms"]["kubernetes"]
    assert kubernetes["pipelineConfig"]["workspace"]["size"] == "8Gi"
    assert set(kubernetes["deploymentSpec"]["executors"]) == {"exec-multimodal-image-data-loader"}
    assert kubernetes["deploymentSpec"]["executors"]["exec-multimodal-image-data-loader"]["secretAsEnv"][0][
        "secretNameParameter"
    ] == {"componentInputParameter": "train_data_secret_name"}
