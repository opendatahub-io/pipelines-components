# Autogluon Multimodal Training Pipeline ✨

> ⚠️ **Stability: alpha** — This asset is not yet stable and may change.

## Overview 🧾

Train AutoMM image classifiers or regressors and publish standalone predictors.

## Inputs 📥

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `train_data_secret_name` | `str` | `None` | Name of the S3 Connection Secret in the run namespace. |
| `train_data_bucket_name` | `str` | `None` | Bucket containing the manifest and images. |
| `train_data_file_key` | `str` | `None` | S3 key of the CSV manifest. Image keys are relative to its directory. |
| `label_column` | `str` | `None` | Class label or numeric regression target in the manifest. |
| `image_columns` | `list[str]` | `None` | Exactly one column containing relative JPEG or PNG image keys. |
| `task_type` | `str` | `None` | binary, multiclass, or regression. |
| `task_family` | `str` | `image_prediction` | image_prediction, the only task family supported by this prototype. |
| `eval_metric` | `str` | `""` | Rank classifiers by accuracy (default), balanced_accuracy, or f1_macro. Rank regressors by root_mean_squared_error (default) or mean_absolute_error. |
| `positive_class` | `str` | `""` | Optional binary positive label for holdout ROC and precision-recall curves. |
| `test_data_bucket_name` | `str` | `""` | Optional bucket for an independent test manifest, using the same S3 Connection. |
| `test_data_file_key` | `str` | `""` | Optional test CSV object key, paired with test_data_bucket_name. |

## Outputs 📤

| Name | Type | Description |
| ---- | ---- | ----------- |
| Output | `MultimodalOutputs` | Models, leaderboard, notebooks, data quality, and stage map and status artifacts. |

## Metadata 🗂️

- **Name**: autogluon-multimodal-training-pipeline
- **Description**: Prototype AutoMM image classification and regression from S3 to an offline-loadable predictor.
- **Stability**: alpha
- **Dependencies**:
  - Kubeflow:
    - Name: Pipelines, Version: >=2.16.1
- **Tags**:
  - training
  - automl
  - multimodal
- **Last Verified**: 2026-12-10 00:00:00+00:00
- **Owners**:
  - No Parent Owners: Yes
  - Approvers:
    - mateusz-szewczyk-dev
    - LukaszCmielowski
    - Mateusz-Switala
    - jakub-walaszczyk
  - Reviewers:
    - mateusz-szewczyk-dev
    - Mateusz-Switala

<!-- custom-content -->

## Prototype workflow

This pipeline trains three curated image backbones sequentially on one GPU and
packages each completed predictor for offline notebook use.
It supports image-only binary and multiclass classification and regression. Compile and submit
it through the Kubeflow Pipelines SDK or upload the compiled YAML manually.

### Prepare the data and Connection

Upload a UTF-8 CSV manifest and JPEG or PNG images to the same S3-compatible
bucket. Image keys are relative to the manifest directory. For a manifest at
`products/train.csv`, the first example below resolves to
`products/images/shoe-01.jpg`.

```csv
image_key,category
images/shoe-01.jpg,shoe
images/bag-01.png,bag
```

Classification requires two classes for binary or at least three for multiclass, with
at least four distinct images per class for stratified splits.

For regression, set `task_type=regression` and point `label_column` to a finite
numeric target such as `price`. Use at least five distinct images for the
deterministic random splits, with at least two images reserved for training.

```csv
image_key,price
images/shoe-01.jpg,49.95
images/bag-01.png,25.50
```

Use a larger dataset for a meaningful quality check. The loader deduplicates
byte-identical images before splitting, rejects conflicting labels or targets for
duplicates, and fails on unreadable images.

Create or select an S3 Connection Secret in the run namespace. Use the existing
AutoML keys `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_S3_ENDPOINT`.
`AWS_DEFAULT_REGION` is optional. The task uses TLS trust configured for the
pipeline server. The loader stages images in an 8 GiB run workspace and limits
the manifest to 16 MiB and 10,000 rows, each image to 8 MiB and 16 million pixels,
and the total staged image data to 4 GiB.

For independent holdout evaluation, provide both `test_data_bucket_name` and
`test_data_file_key`. The test manifest uses the same S3 Connection and
columns, and resolves image keys relative to its own directory. For classification,
it must cover the same classes as training. Regression holdout targets can differ
from the training targets. The loader rejects byte-identical images shared with the
training manifest. The external test set replaces only the holdout set.

### Compile and run

Build the [MultiModal runtime image](Containerfile) from the repository root and
publish it to a registry the cluster can access. Set `AUTOMM_IMAGE` to the image
reference you want to publish.

```sh
docker build --platform linux/amd64 \
  -f pipelines/training/automl/autogluon_multimodal_training_pipeline/Containerfile \
  -t "$AUTOMM_IMAGE" .
docker push "$AUTOMM_IMAGE"
export RELATED_IMAGE_ODH_AUTOML_MULTIMODAL_IMAGE="$AUTOMM_IMAGE"
uv run --with 'kfp==2.17.0' --with 'kfp-kubernetes==2.17.0' \
  python pipelines/training/automl/autogluon_multimodal_training_pipeline/pipeline.py
```

The compiler writes `pipeline.yaml` alongside `pipeline.py`. Pass `--output` to
choose a different path or `--image` to specify the prebuilt image on the command
line.

The image uses the AIPCC CUDA 13.0 / PyTorch 2.13 base and installs the hashed
[requirements](requirements.txt) at build time. To regenerate the lockfile after
editing [requirements.in](requirements.in), run this from the pipeline directory:

```sh
uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_34 \
  --only-binary :all: --generate-hashes --emit-index-url --no-header \
  --output-file requirements.txt requirements.in
```

The image build downloads the [pinned Hugging Face files](../../../../components/training/automl/autogluon_multimodal_models_training/checkpoints.json),
verifies their SHA-256 digests, and packages each backbone as `config.json` and
`pytorch_model.bin` under `/opt/automm/checkpoints`. That directory also contains
`manifest.json` with the source revisions and file digests. All tasks use the
configured prebuilt image and the trainer loads the packaged weights with
`HF_HUB_OFFLINE=1`. Training requests one NVIDIA GPU by default. Compile with
`--cpu` to run a small development test without requesting a GPU.

The default image is `quay.io/opendatahub/odh-automl-multimodal:odh-stable`. Set
`RELATED_IMAGE_ODH_AUTOML_MULTIMODAL_IMAGE` to use a published test image while
the default image is being set up. The override applies when the pipeline is
compiled from the command line or imported by the managed pipeline compiler.
Use an image built from the same code revision so its installed package provides
the templates and helpers required by the pipeline.

Upload `pipeline.yaml` from the MultiModal pipeline directory and supply the Secret name,
bucket, manifest key, and the column names. For the example manifest, set
`image_columns=["image_key"]`, `label_column=category`, and `task_type=binary`.
The tasks disable caching so a fresh run reads the current objects.

To submit through the SDK, use an authenticated KFP client for your pipeline server.

```python
run = client.create_run_from_pipeline_package(
    "pipelines/training/automl/autogluon_multimodal_training_pipeline/pipeline.yaml",
    arguments={
        "train_data_secret_name": "my-s3-connection",
        "train_data_bucket_name": "training",
        "train_data_file_key": "products/train.csv",
        "label_column": "category",
        "image_columns": ["image_key"],
        "task_type": "binary",
    },
    experiment_name="automm-prototype",
)
```

### Models, leaderboard, and stage status

The sweep uses these exact TIMM pretrained checkpoints:

| Backbone | Checkpoint | Weight license |
| --- | --- | --- |
| MobileNetV3 Small | [`mobilenetv3_small_100.lamb_in1k`](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k) | Apache-2.0 |
| EfficientNet-B0 | [`efficientnet_b0.ra_in1k`](https://huggingface.co/timm/efficientnet_b0.ra_in1k) | Apache-2.0 |
| Swin-Tiny | [`swin_tiny_patch4_window7_224.ms_in1k`](https://huggingface.co/timm/swin_tiny_patch4_window7_224.ms_in1k) | MIT |

Each fit has a 600-second budget and uses the same training and tuning splits.
The HTML leaderboard ranks classifiers by selection accuracy, balanced accuracy,
or macro F1. It ranks regressors by lowest selection RMSE (default) or MAE.
AutoMM uses tuning accuracy or tuning RMSE for checkpoint selection, depending on
the task. The leaderboard table compares selection and holdout scores, shows fit
times and artifact locations, and reports the holdout sample size. Expand a row's
details for checkpoint information and secondary metrics. The Training progress
chart shows tuning accuracy or RMSE by training step. Switch to elapsed fit time
to compare how quickly each model reaches a score.
For binary curves, set `positive_class` to the desired training label
or use the second predictor class by default. A successful run requires at least
one completed holdout evaluation.

Each completed backbone has its own directory in the trainer's `models_artifact`
output. The pipeline exposes that artifact as `model`. The `model_uri` points to
the top-ranked predictor.

The first task publishes `component_stage_map.json` with the expected loader and
trainer stages for the run. The loader and trainer log stage transitions and publish their own
`component_status.json` artifacts. The loader tracks manifest validation, image
staging, and splitting. The trainer tracks preparation, fitting and selection
evaluation, ranking, holdout evaluation, and publishing.

### Score an image in a notebook

Open `notebooks/automl_predictor_notebook.ipynb` for a backbone from a trusted
pipeline run and provide a local JPEG or PNG. The notebook can download the model
through the workbench's S3 connection and install AutoMM and its dependencies from
the RHAI CPU index in a Linux Python 3.12 kernel. For models trained with other
package versions, prepare a kernel using the versions in `model.json` and skip
the installation cell. For offline inference, also set `local_model_dir` to your
downloaded model directory.
The notebook displays selection and holdout scores. For classification, it also
shows per-class diagnostics, available ROC and precision–recall curves, and
prediction probabilities.

The model contains the standalone predictor under `predictor/`, its input schema
in `model.json`, and the selection and holdout evaluation
results under `metrics/`. The run also publishes a shared data-quality summary.
See the [evaluation file layouts](../../../../components/training/automl/autogluon_multimodal_models_training/README.md#evaluation-files)
for confusion matrices, per-class metrics, and ROC and precision–recall curves.

### Reproduce a run

Open `automl_experiment_notebook.ipynb` from the
`experiment_notebook` artifact. Configure the pipeline-server URL and project.
Use the source run to prefill the editable training settings, or clear its ID
to configure a fresh run. Choose an uploaded pipeline version or set the path
to a compiled YAML. Attach the artifact S3 connection to run the preflight
checks, submit and monitor the run, and download the HTML leaderboard.
