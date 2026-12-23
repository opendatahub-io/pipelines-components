"""Check the GPU, Secret, and artifact bindings in compiled AutoMM specs."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from kfp.compiler import Compiler
from kfp.dsl import WORKSPACE_PATH_PLACEHOLDER
from kfp_components.utils.consts import AUTOML_MULTIMODAL_IMAGE

from .. import autogluon_multimodal_training_pipeline, create_autogluon_multimodal_training_pipeline


@pytest.mark.parametrize("use_gpu", [True, False])
@pytest.mark.parametrize("runtime_image", [None, "quay.io/example/automm:dev"])
def test_compiled_pipeline(tmp_path, use_gpu, runtime_image):
    """Keep credentials on the loader and request a GPU only for the GPU profile."""
    import yaml

    output = tmp_path / "pipeline.yaml"
    pipeline = (
        autogluon_multimodal_training_pipeline
        if use_gpu and runtime_image is None
        else create_autogluon_multimodal_training_pipeline(runtime_image, use_gpu=use_gpu)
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
    assert len(executors) == 3
    for executor in executors.values():
        container = executor["container"]
        assert container["image"] == (runtime_image or AUTOML_MULTIMODAL_IMAGE)
        assert "pip install" not in "".join(container["command"])
        assert "__KFP_EMBEDDED_ASSET" not in "".join(container["command"])
        assert "from kfp_components." in "".join(container["command"])
    trainer = executors["exec-autogluon-multimodal-models-training"]["container"]
    assert all(part.isascii() for part in trainer["command"])
    assert {env["name"]: env["value"] for env in trainer["env"]} == {
        "AUTOMM_CHECKPOINT_DIR": "/opt/automm/checkpoints",
        "HF_HUB_OFFLINE": "1",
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


def test_managed_compilation_uses_configured_image(tmp_path):
    """Use the operator's image when the managed compiler imports the pipeline."""
    import yaml

    image = "quay.io/example/automm:managed"
    test_path = Path(__file__).resolve()
    pipeline_path = test_path.parents[1] / "pipeline.py"
    repo_root = test_path.parents[5]
    output_path = tmp_path / "managed-pipeline.yaml"
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path

from scripts.generate_managed_pipelines.generate_managed_pipelines import compile_managed_pipeline

compile_managed_pipeline(pipeline_py=Path(sys.argv[1]), output_path=Path(sys.argv[2]), repo_root=Path.cwd())
""",
            str(pipeline_path),
            str(output_path),
        ],
        cwd=repo_root,
        env={**os.environ, "RELATED_IMAGE_ODH_AUTOML_MULTIMODAL_IMAGE": image},
        check=True,
    )
    spec, _ = yaml.safe_load_all(output_path.read_text())
    executors = spec["deploymentSpec"]["executors"]
    assert {executor["container"]["image"] for executor in executors.values()} == {image}
