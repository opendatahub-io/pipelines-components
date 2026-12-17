# Autogluon Multimodal Models Training ✨

> ⚠️ **Stability: alpha** — This asset is not yet stable and may change.

## Overview 🧾

Train curated AutoMM backbones sequentially, rank on selection, and report holdout scores.

## Inputs 📥

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `split_manifest_path` | `str` | `None` | Absolute or workspace-relative path to the staged dataset split manifest. |
| `workspace_path` | `str` | `None` | Run-scoped workspace shared with the image loader. |
| `models_artifact` | `dsl.Output[dsl.Model]` | `None` | Standalone predictors, notebooks, model metadata, and evaluation JSON files. |
| `leaderboard` | `dsl.Output[dsl.HTML]` | `None` | HTML table and artifact metadata for the backbone sweep. |
| `component_status` | `dsl.Output[dsl.Artifact]` | `None` | Stage status for training, ranking, holdout evaluation, and publishing. |
| `experiment_notebook` | `dsl.Output[dsl.Artifact]` | `None` | Run-level notebook for reproducing the experiment. |
| `use_gpu` | `bool` | `True` | Require one GPU. Disable only for development smoke tests. |
| `eval_metric` | `str` | `""` | Classification supports accuracy (default), balanced_accuracy, or f1_macro. Regression supports root_mean_squared_error (default) or mean_absolute_error. |
| `positive_class` | `str` | `""` | Optional binary positive label for holdout curves. |
| `run_id` | `str` | `""` | Source KFP run ID for the experiment notebook. |

## Outputs 📤

| Name | Type | Description |
| ---- | ---- | ----------- |
| Output | `str` | URI of the top-ranked standalone model directory. |

## Metadata 🗂️

- **Name**: autogluon_multimodal_models_training
- **Description**: Train, rank, and export curated AutoMM image classifiers and regressors.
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

## Use in a pipeline

The prebuilt trainer image includes AutoMM 1.6.3 and the pretrained weights for
MobileNetV3 Small, EfficientNet-B0, and Swin-Tiny. Set `AUTOMM_CHECKPOINT_DIR` to
the directory containing the packaged checkpoints to train from local weights.
Pass the split manifest returned by the image loader and use the same run-scoped
workspace. Training compares the three backbones sequentially with a 600-second
fit budget per candidate. The component freezes the ranking on the selection
split and reports holdout scores separately.
Classification reports accuracy, balanced accuracy, and macro F1. Regression
reports RMSE and MAE, with smaller errors ranking first.

Each completed backbone directory contains `predictor/`, `model.json`, `metrics/`,
and the generated predictor notebook under `notebooks/`. The HTML leaderboard
contains the model ranking, holdout scores, tuning curves, and artifact URIs. The status artifact
records the training stages and candidate counts.

### Evaluation files

| File under `metrics/` | Contents |
| --- | --- |
| `metrics.json` | Flat holdout metrics for the task. |
| `selection_metrics.json` | Task metrics on the selection split, with the split name and row count. |
| `holdout_metrics.json` | Holdout metrics with the split name and row count. |
| `confusion_matrix.json` | Holdout counts keyed by actual class, then by predicted class. |
| `selection_confusion_matrix.json` | The same label-keyed counts for the selection split. |
| `classification_report.json` | Holdout precision, recall, F1, and support per class and macro averages. |
| `curves.json` | Holdout ROC and precision–recall curves using the tabular AutoML schema. Binary runs record the configured positive class or the second predictor class by default. Multiclass runs report one-vs-rest curves. The file is present when curve generation succeeds. |
| `training_summary.json` | Fit duration and training device. |
| `training_progress.json` | Tuning accuracy or RMSE in target units, with elapsed fit time and optimizer step for each recorded validation check. Present when AutoMM emits tuning metrics. |

The confusion matrices, classification report, and curves are generated for classification tasks.

`model.json` includes the leaderboard rank, holdout scores in `metrics.test_data`,
and predictor, notebook, and metrics paths relative to the model artifact root.
The model artifact attaches `model_names` and `context.models` for consumers.

See the [AutoMM prototype pipeline](../../../../pipelines/training/automl/autogluon_multimodal_training_pipeline/README.md)
for runtime requirements and the local prediction notebook.
