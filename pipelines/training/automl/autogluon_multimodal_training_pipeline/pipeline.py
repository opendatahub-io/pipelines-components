"""Build the prototype image classification and regression pipeline."""

from typing import NamedTuple

from kfp import dsl
from kfp.dsl import graph_component
from kfp.kubernetes import use_secret_as_env
from kfp_components.components.data_processing.automl.multimodal_image_data_loader import multimodal_image_data_loader
from kfp_components.components.data_processing.automl.multimodal_image_data_loader.component import LOADER_BASE_IMAGE
from kfp_components.components.training.automl.autogluon_multimodal_models_training import (
    autogluon_multimodal_models_training,
)
from kfp_components.components.training.automl.autogluon_multimodal_models_training.component import (
    PREBUILT_CHECKPOINT_DIR,
    create_prebuilt_multimodal_training_component,
)
from kfp_components.components.training.automl.component_stage_map_publisher import publish_component_stage_map
from kfp_components.components.training.automl.shared import component_status as status_module
from kfp_components.components.training.automl.shared.run_status import resolve_templates_dir
from kfp_components.components.training.automl.shared.user_test_data import (
    resolve_s3_env_credentials,
    validate_s3_env_credentials,
)

PIPELINE_NAME = "autogluon-multimodal-training-pipeline"


class MultimodalOutputs(NamedTuple):
    """Artifacts and model location published by the pipeline."""

    model: dsl.Model
    data_quality: dsl.Artifact
    leaderboard: dsl.HTML
    experiment_notebook: dsl.Artifact
    component_stage_map: dsl.Artifact
    loader_status: dsl.Artifact
    training_status: dsl.Artifact
    model_uri: str


def create_autogluon_multimodal_training_pipeline(
    runtime_image: str | None = None, *, use_gpu: bool = True, trainer_image: str | None = None
) -> graph_component.GraphComponent:
    """Build the prototype graph with runtime installs or a prebuilt image."""
    if any(image is not None and not image.strip() for image in (runtime_image, trainer_image)):
        raise ValueError("Provide a nonempty image reference.")
    if runtime_image is not None and trainer_image is not None:
        raise ValueError("Choose either a prebuilt runtime or a trainer base image.")

    loader_component = multimodal_image_data_loader
    trainer_component = autogluon_multimodal_models_training
    stage_map_template = resolve_templates_dir() / "pipelines" / f"{PIPELINE_NAME}.json"
    stage_map_component = dsl.component(
        publish_component_stage_map.python_func,
        base_image=runtime_image or LOADER_BASE_IMAGE,
        packages_to_install=None if runtime_image is not None else ["kfp==2.16.1"],
        install_kfp_package=False,
        embedded_artifact_path=str(stage_map_template),
    )
    if runtime_image is not None:
        loader_component = dsl.component(
            loader_component.python_func,
            base_image=runtime_image,
            install_kfp_package=False,
            additional_funcs=[resolve_s3_env_credentials, validate_s3_env_credentials],
            embedded_artifact_path=status_module.__file__,
        )
        trainer_component = create_prebuilt_multimodal_training_component(runtime_image)

    @dsl.pipeline(
        name=PIPELINE_NAME,
        pipeline_config=dsl.PipelineConfig(
            workspace=dsl.WorkspaceConfig(
                size="8Gi",
                kubernetes=dsl.KubernetesWorkspaceConfig(pvcSpecPatch={"accessModes": ["ReadWriteOnce"]}),
            )
        ),
    )
    def pipeline(
        train_data_secret_name: str,
        train_data_bucket_name: str,
        train_data_file_key: str,
        label_column: str,
        image_columns: list[str],
        task_type: str,
        task_family: str = "image_prediction",
        eval_metric: str = "",
        positive_class: str = "",
        test_data_bucket_name: str = "",
        test_data_file_key: str = "",
    ) -> MultimodalOutputs:
        """Train AutoMM image classifiers or regressors and publish standalone predictors.

        Args:
            train_data_secret_name: Name of the S3 Connection Secret in the run namespace.
            train_data_bucket_name: Bucket containing the manifest and images.
            train_data_file_key: S3 key of the CSV manifest. Image keys are relative to its directory.
            label_column: Class label or numeric regression target in the manifest.
            image_columns: Exactly one column containing relative JPEG or PNG image keys.
            task_type: binary, multiclass, or regression.
            task_family: image_prediction, the only task family supported by this prototype.
            eval_metric: Rank classifiers by accuracy (default), balanced_accuracy, or f1_macro.
                Rank regressors by root_mean_squared_error (default) or mean_absolute_error.
            positive_class: Optional binary positive label for holdout ROC and precision-recall curves.
            test_data_bucket_name: Optional bucket for an independent test manifest, using the same S3 Connection.
            test_data_file_key: Optional test CSV object key, paired with test_data_bucket_name.

        Returns:
            Models, leaderboard, notebooks, data quality, and stage map and status artifacts.
        """
        stage_map = stage_map_component(pipeline_id=PIPELINE_NAME, run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER)
        stage_map.set_caching_options(False)
        stage_map.set_cpu_request("0.5").set_memory_request("512Mi").set_cpu_limit("1").set_memory_limit("1Gi")

        loader = loader_component(
            bucket_name=train_data_bucket_name,
            file_key=train_data_file_key,
            image_columns=image_columns,
            label_column=label_column,
            task_type=task_type,
            task_family=task_family,
            workspace_path=dsl.WORKSPACE_PATH_PLACEHOLDER,
            test_data_bucket_name=test_data_bucket_name,
            test_data_file_key=test_data_file_key,
        )
        loader.after(stage_map)
        loader.set_caching_options(False)
        loader.set_cpu_request("1").set_memory_request("1Gi").set_memory_limit("2Gi")
        use_secret_as_env(
            loader,
            secret_name=train_data_secret_name,
            secret_key_to_env={
                "AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY",
                "AWS_S3_ENDPOINT": "AWS_S3_ENDPOINT",
            },
        )
        use_secret_as_env(
            loader,
            secret_name=train_data_secret_name,
            secret_key_to_env={"AWS_DEFAULT_REGION": "AWS_DEFAULT_REGION"},
            optional=True,
        )
        trainer = trainer_component(
            split_manifest_path=loader.outputs["Output"],
            workspace_path=dsl.WORKSPACE_PATH_PLACEHOLDER,
            use_gpu=use_gpu,
            eval_metric=eval_metric,
            positive_class=positive_class,
            run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER,
        )
        trainer.set_caching_options(False)
        if runtime_image is None:
            trainer.set_env_variable("HOME", "/tmp")
            # The PyTorch image marks Python as externally managed, even for user installs.
            trainer.set_env_variable("PIP_USER", "1")
            trainer.set_env_variable("PIP_BREAK_SYSTEM_PACKAGES", "1")
        else:
            trainer.set_env_variable("AUTOMM_CHECKPOINT_DIR", PREBUILT_CHECKPOINT_DIR)
            trainer.set_env_variable("HF_HUB_OFFLINE", "1")
        if trainer_image is not None:
            trainer.set_container_image(trainer_image)
        trainer.set_cpu_request("2").set_memory_request("4Gi").set_memory_limit("8Gi")
        if use_gpu:
            trainer.set_accelerator_type("nvidia.com/gpu").set_accelerator_limit(1)
        return MultimodalOutputs(
            model=trainer.outputs["models_artifact"],
            data_quality=loader.outputs["data_quality"],
            leaderboard=trainer.outputs["leaderboard"],
            experiment_notebook=trainer.outputs["experiment_notebook"],
            component_stage_map=stage_map.outputs["component_stage_map"],
            loader_status=loader.outputs["component_status"],
            training_status=trainer.outputs["component_status"],
            model_uri=trainer.outputs["Output"],
        )

    return pipeline


autogluon_multimodal_training_pipeline = create_autogluon_multimodal_training_pipeline()


if __name__ == "__main__":
    import argparse
    import os
    from pathlib import Path

    from kfp.compiler import Compiler

    image_env = "RELATED_IMAGE_ODH_AUTOML_MULTIMODAL_IMAGE"
    parser = argparse.ArgumentParser(description=__doc__)
    images = parser.add_mutually_exclusive_group()
    images.add_argument("--image", help=f"Use a prebuilt image for all tasks. Defaults to {image_env} if set.")
    images.add_argument("--trainer-image", help="Override the trainer's PyTorch base image, for example with a mirror.")
    parser.add_argument(
        "--output",
        default=str(Path(__file__).with_suffix(".yaml")),
        help="Write to pipeline.yaml beside this script by default.",
    )
    parser.add_argument("--cpu", action="store_true", help="Compile without a GPU request for development.")
    args = parser.parse_args()
    runtime_image = args.image
    if runtime_image is None and args.trainer_image is None:
        runtime_image = os.getenv(image_env, "").strip() or None
    Compiler().compile(
        create_autogluon_multimodal_training_pipeline(
            runtime_image, use_gpu=not args.cpu, trainer_image=args.trainer_image
        ),
        package_path=args.output,
    )
