"""Train and package the curated AutoMM image predictors."""

from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from kfp import dsl
from kfp_components.components.training.automl.shared import classification_curves, leaderboard_utils
from kfp_components.components.training.automl.shared import component_status as status_module

PYTORCH_RUNTIME_IMAGE = "docker.io/pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime"
PREBUILT_CHECKPOINT_DIR = "/opt/automm/checkpoints"
CHECKPOINT_MANIFEST = Path(__file__).with_name("checkpoints.json")
PREDICTOR_NOTEBOOK_TEMPLATE = Path(__file__).with_name("predict_local_image.ipynb")
EXPERIMENT_NOTEBOOK_TEMPLATE = Path(__file__).with_name("experiment_notebook.ipynb")
LEADERBOARD_TEMPLATE = "leaderboard_html_template.html"


_runtime_assets = TemporaryDirectory(prefix="automm-runtime-")
copy2(CHECKPOINT_MANIFEST, _runtime_assets.name)
copy2(PREDICTOR_NOTEBOOK_TEMPLATE, _runtime_assets.name)
copy2(EXPERIMENT_NOTEBOOK_TEMPLATE, _runtime_assets.name)
copy2(status_module.__file__, _runtime_assets.name)
copy2(leaderboard_utils.__file__, _runtime_assets.name)
copy2(classification_curves.__file__, _runtime_assets.name)
copy2(Path(leaderboard_utils.__file__).with_name(LEADERBOARD_TEMPLATE), _runtime_assets.name)


@dsl.component(
    base_image=PYTORCH_RUNTIME_IMAGE,
    packages_to_install=[
        "torch==2.10.0",
        "torchvision==0.25.0",
        "autogluon.multimodal==1.6.3",
        "timm==1.0.3",
        "kfp==2.16.1",
        "setuptools==80.10.2",
    ],
    install_kfp_package=False,
    embedded_artifact_path=_runtime_assets.name,
)
def autogluon_multimodal_models_training(
    split_manifest_path: str,
    workspace_path: str,
    models_artifact: dsl.Output[dsl.Model],
    leaderboard: dsl.Output[dsl.HTML],
    component_status: dsl.Output[dsl.Artifact],
    experiment_notebook: dsl.Output[dsl.Artifact],
    use_gpu: bool = True,
    eval_metric: str = "",
    positive_class: str = "",
    run_id: str = "",
) -> str:
    """Train curated AutoMM backbones sequentially, rank on selection, and report holdout scores.

    Args:
        split_manifest_path: Absolute or workspace-relative path to the staged dataset split manifest.
        workspace_path: Run-scoped workspace shared with the image loader.
        models_artifact: Standalone predictors, notebooks, model metadata, and evaluation JSON files.
        leaderboard: HTML table and artifact metadata for the backbone sweep.
        component_status: Stage status for training, ranking, holdout evaluation, and publishing.
        experiment_notebook: Run-level notebook for reproducing the experiment.
        use_gpu: Require one GPU. Disable only for development smoke tests.
        eval_metric: Classification supports accuracy (default), balanced_accuracy, or f1_macro.
            Regression supports root_mean_squared_error (default) or mean_absolute_error.
        positive_class: Optional binary positive label for holdout curves.
        run_id: Source KFP run ID for the experiment notebook.

    Returns:
        URI of the top-ranked standalone model directory.
    """
    import json
    import logging
    import os
    from importlib.metadata import version
    from math import isfinite, sqrt
    from pathlib import Path
    from statistics import mean
    from tempfile import TemporaryDirectory
    from time import monotonic, time

    import numpy as np
    import pandas as pd
    import torch
    from autogluon.multimodal import MultiModalPredictor
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.preprocessing import StandardScaler

    if "__KFP_EMBEDDED_ASSET_DIR" in globals():
        import leaderboard_utils
        from classification_curves import build_curves_json
        from component_status import ComponentStatusTracker
    else:
        from kfp_components.components.training.automl.shared import leaderboard_utils
        from kfp_components.components.training.automl.shared.classification_curves import build_curves_json
        from kfp_components.components.training.automl.shared.component_status import ComponentStatusTracker

    logging.basicConfig()
    logging.getLogger(ComponentStatusTracker.__module__).setLevel(logging.INFO)
    logger = logging.getLogger(__name__)
    budget = 600
    notebook_relpath = "notebooks/automl_multimodal_predictor_notebook.ipynb"

    def write_json(path, data):
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def evaluate(candidate_dir, data, *, include_curves=False):
        predictor = MultiModalPredictor.load(str(candidate_dir / "predictor"), verbosity=0)
        predictor.set_num_gpus(int(use_gpu))
        features = data[["image"]]
        predictions = predictor.predict(features, as_pandas=False)
        if is_regression:
            # AutoMM squeezes a single regression prediction into a scalar.
            predictions = np.atleast_1d(predictions)
            scores = {
                "root_mean_squared_error": sqrt(mean_squared_error(data["label"], predictions)),
                "mean_absolute_error": float(mean_absolute_error(data["label"], predictions)),
            }
            if not all(map(isfinite, scores.values())):
                raise ValueError("Regression evaluation produced a non-finite score.")
            return scores, None, None, None

        labels = [str(label) for label in predictor.class_labels]
        index = {label: pos for pos, label in enumerate(labels)}
        matrix = [[0] * len(labels) for _ in labels]
        for actual, predicted in zip(data["label"], predictions, strict=True):
            matrix[index[str(actual)]][index[str(predicted)]] += 1
        correct = [row[i] for i, row in enumerate(matrix)]
        scores = {
            "accuracy": sum(correct) / len(data),
            "balanced_accuracy": sum(count / sum(row) for count, row in zip(correct, matrix, strict=True))
            / len(labels),
        }
        confusion = {label: dict(zip(labels, row, strict=True)) for label, row in zip(labels, matrix, strict=True)}
        report = classification_report(confusion)
        scores["f1_macro"] = report["macro_avg"]["f1_score"]
        curves = None
        if include_curves:
            try:
                proba = predictor.predict_proba(features, as_pandas=True, as_multiclass=True)
                if len(proba) != len(data) or set(proba.columns) != set(labels):
                    raise ValueError("Holdout probabilities do not match the evaluated rows and predictor classes.")
                task_type = staged["task_type"]
                positive_label = (positive_class or labels[1]) if task_type == "binary" else None
                curves = build_curves_json(data["label"], proba[labels], task_type, positive_class=positive_label)
            except (RuntimeError, ValueError) as error:
                logger.warning(
                    "Could not generate holdout curves for %s (%s).", candidate_dir.name, type(error).__name__
                )
        return scores, confusion, report, curves

    def classification_report(confusion):
        per_class = {}
        for label, actual_row in confusion.items():
            correct = actual_row[label]
            support = sum(actual_row.values())
            predictions = sum(row[label] for row in confusion.values())
            per_class[label] = {
                "precision": correct / predictions if predictions else 0.0,
                "recall": correct / support if support else 0.0,
                "f1_score": 2 * correct / (support + predictions) if support + predictions else 0.0,
                "support": support,
            }
        return {
            "per_class": per_class,
            "macro_avg": {
                **{key: mean(row[key] for row in per_class.values()) for key in ("precision", "recall", "f1_score")},
                "support": sum(row["support"] for row in per_class.values()),
            },
        }

    def read_tuning_history(fit_dir, started_at):
        if not any(fit_dir.glob("events.out.tfevents.*")):
            return []
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        events = EventAccumulator(str(fit_dir), size_guidance={"scalars": 0}).Reload()
        tag = f"val_{checkpoint_metric}"
        if tag not in events.Tags()["scalars"]:
            return []
        return [
            {"elapsed_seconds": round(max(0.0, event.wall_time - started_at), 3), "step": event.step, "value": value}
            for event in sorted(events.Scalars(tag), key=lambda event: event.wall_time)
            if isfinite(event.wall_time) and isfinite(value := event.value * tuning_metric_scale)
        ]

    def fit_backbone(checkpoint, candidate_dir, scratch):
        column_types = {"image": "image_path"}
        if is_regression:
            # AutoMM treats a constant training label as null during type inference.
            column_types["label"] = "numerical"
        fit_dir = scratch / "fit"
        predictor = MultiModalPredictor(
            label="label",
            problem_type=staged["task_type"],
            eval_metric=checkpoint_metric,
            path=str(fit_dir),
            verbosity=0,
        )
        started = monotonic()
        started_at = time()
        predictor.fit(
            train_data=frames["train"],
            tuning_data=frames["tuning"],
            time_limit=budget,
            seed=seed,
            column_types=column_types,
            hyperparameters={
                "model.names": ["timm_image"],
                "model.timm_image.checkpoint_name": checkpoint_paths[checkpoint],
                "env.accelerator": "auto" if use_gpu else "cpu",
                "env.num_gpus": int(use_gpu),
                "env.num_workers": 0,
                "env.num_workers_inference": 0,
            },
            standalone=True,
        )
        fit_seconds = round(monotonic() - started, 3)
        predictor_dir = candidate_dir / "predictor"
        predictor.save(str(predictor_dir), standalone=True)
        if checkpoint_root:
            import yaml

            # AutoMM 1.6.3 preserves the training path in config.yaml. At load time,
            # the TIMM ID reconstructs the architecture with pretrained=False.
            config_file = predictor_dir / "config.yaml"
            config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
            config["model"]["timm_image"]["checkpoint_name"] = checkpoint
            config_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        try:
            history = read_tuning_history(fit_dir, started_at)
        except Exception as error:
            logger.warning("Could not read training progress for %s (%s).", checkpoint, type(error).__name__)
            history = []
        return fit_seconds, history

    def frame(rows):
        return pd.DataFrame([{"image": str(split_path.parent / row["image"]), "label": row["label"]} for row in rows])

    with ComponentStatusTracker(component_status.path, "autogluon_multimodal_models_training") as status:
        status.set_metadata(display_name="Train multimodal models")
        with status.stage("prepare_training"):
            if use_gpu and not torch.cuda.is_available():
                raise RuntimeError("The prototype requires a CUDA GPU unless compiled for CPU development.")
            assets_dir = Path(globals().get("__KFP_EMBEDDED_ASSET_DIR", Path(__file__).parent))
            checkpoints = json.loads((assets_dir / "checkpoints.json").read_text(encoding="utf-8"))
            model_labels = {checkpoint.partition(".")[0]: info["label"] for checkpoint, info in checkpoints.items()}
            checkpoint_root = os.environ.get("AUTOMM_CHECKPOINT_DIR")
            checkpoint_paths = {checkpoint: checkpoint for checkpoint in checkpoints}
            if checkpoint_root:
                root = Path(checkpoint_root).resolve()
                for checkpoint in checkpoints:
                    local_path = root / checkpoint
                    for filename in ("config.json", "pytorch_model.bin"):
                        if not (local_path / filename).is_file():
                            raise FileNotFoundError(f"Missing AutoMM image checkpoint file: {local_path / filename}")
                    checkpoint_paths[checkpoint] = str(local_path)
            split_path = Path(workspace_path) / split_manifest_path
            staged = json.loads(split_path.read_text(encoding="utf-8"))
            frames = {split: frame(staged["splits"][split]) for split in ("train", "tuning", "selection", "holdout")}
            is_regression = staged["task_type"] == "regression"
            tuning_metric_scale = 1.0
            if is_regression:
                metric_labels = {"root_mean_squared_error": "RMSE", "mean_absolute_error": "MAE"}
                checkpoint_metric = "root_mean_squared_error"
                # AutoMM 1.6.3 fits StandardScaler to the training labels. Convert its logged RMSE back to target units.
                tuning_metric_scale = float(StandardScaler().fit(frames["train"][["label"]]).scale_[0])
            else:
                metric_labels = {
                    "accuracy": "accuracy",
                    "balanced_accuracy": "balanced accuracy",
                    "f1_macro": "macro F1",
                }
                checkpoint_metric = "accuracy"
            ranking_metric = eval_metric.strip() or checkpoint_metric
            if ranking_metric not in metric_labels:
                raise ValueError(f"eval_metric for {staged['task_type']} must be one of: {', '.join(metric_labels)}.")
            positive_class = positive_class.strip()
            if positive_class and (
                staged["task_type"] != "binary" or positive_class not in set(frames["train"]["label"])
            ):
                raise ValueError("positive_class must be a known training label for a binary task.")
            seed = staged["data_quality"]["seed"]
            model_dir = Path(models_artifact.path)
            model_dir.mkdir(parents=True, exist_ok=True)
            root_uri = models_artifact.uri.rstrip("/")
            notebook_bytes = (assets_dir / "predict_local_image.ipynb").read_bytes()

        candidates = []
        failed = []
        tuning_history = {}
        with status.stage("train_backbones"):
            for checkpoint, checkpoint_info in checkpoints.items():
                backbone = checkpoint.partition(".")[0]
                checkpoint_license = checkpoint_info["license"]
                status.record("train_backbones", "running", message={"level": "info", "text": f"Training {backbone}."})
                try:
                    with TemporaryDirectory(dir=model_dir) as candidate_work:
                        scratch = Path(candidate_work)
                        candidate_dir = scratch / backbone
                        candidate_dir.mkdir()
                        fit_seconds, history = fit_backbone(checkpoint, candidate_dir, scratch)
                        selection, confusion, _, _ = evaluate(candidate_dir, frames["selection"])

                        results_dir = candidate_dir / "metrics"
                        results_dir.mkdir()
                        write_json(
                            results_dir / "selection_metrics.json",
                            {"split": "selection", "row_count": len(frames["selection"]), **selection},
                        )
                        if confusion is not None:
                            write_json(results_dir / "selection_confusion_matrix.json", confusion)
                        write_json(
                            results_dir / "training_summary.json",
                            {"fit_seconds": fit_seconds, "device": "gpu" if use_gpu else "cpu"},
                        )
                        if history:
                            write_json(
                                results_dir / "training_progress.json",
                                {"split": "tuning", "metric": checkpoint_metric, "points": history},
                            )
                        notebook = candidate_dir / notebook_relpath
                        notebook.parent.mkdir()
                        notebook.write_bytes(notebook_bytes)
                        write_json(
                            candidate_dir / "model.json",
                            {
                                "schema_version": 1,
                                "predictor_type": "autogluon.multimodal.MultiModalPredictor",
                                "predictor_path": "predictor",
                                "name": backbone,
                                "location": {
                                    "model_directory": backbone,
                                    "predictor": f"{backbone}/predictor",
                                    "notebook": f"{backbone}/{notebook_relpath}",
                                    "metrics": f"{backbone}/metrics",
                                },
                                "autogluon_version": version("autogluon.multimodal"),
                                "torch_version": torch.__version__,
                                "timm_version": version("timm"),
                                "backbone_id": backbone,
                                "checkpoint": {
                                    "id": checkpoint,
                                    "license": checkpoint_license,
                                    "model_card": f"https://huggingface.co/timm/{checkpoint}",
                                },
                                "task_family": "image_prediction",
                                "task_type": staged["task_type"],
                                **({"class_order": list(confusion)} if confusion is not None else {}),
                                "input_schema": {
                                    "image": {"type": "image", "column": "image", "formats": ["jpeg", "png"]}
                                },
                                "eval_metric": {
                                    "name": ranking_metric,
                                    "higher_is_better": not is_regression,
                                    "split": "selection",
                                },
                                "metrics": {"selection": selection, "test_data": {}},
                                "data": staged["data_quality"],
                                "training": {"seed": seed, "time_limit_seconds": budget},
                            },
                        )
                        candidate_dir.rename(model_dir / backbone)
                except Exception as error:
                    failure_type = type(error).__name__
                    logger.warning("Backbone %s failed (%s).", backbone, failure_type)
                    failed.append({"model": backbone, "status": "failed", "failure_type": failure_type})
                    continue

                uri = f"{root_uri}/{backbone}"
                if history:
                    tuning_history[model_labels[backbone]] = history
                candidates.append(
                    {
                        "model": backbone,
                        "checkpoint": checkpoint,
                        "checkpoint_license": checkpoint_license,
                        "status": "completed",
                        **{f"selection_{name}": value for name, value in selection.items()},
                        "fit_seconds": fit_seconds,
                        "model_uri": uri,
                        "predictor": f"{uri}/predictor",
                        "notebook": f"{uri}/{notebook_relpath}",
                    }
                )
            if not candidates:
                details = ", ".join(f"{row['model']} ({row['failure_type']})" for row in failed)
                raise RuntimeError(f"No AutoMM backbone completed training and selection evaluation: {details}.")
            status.record("train_backbones", "completed", metrics={"completed": len(candidates), "failed": len(failed)})

        with status.stage("rank_backbones"):
            candidates.sort(key=lambda candidate: candidate[f"selection_{ranking_metric}"], reverse=not is_regression)
            for rank, candidate in enumerate(candidates, start=1):
                candidate["rank"] = rank
                metadata_path = model_dir / candidate["model"] / "model.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata["rank"] = rank
                write_json(metadata_path, metadata)

        with status.stage("evaluate_holdout"):
            for candidate in candidates:
                candidate_dir = model_dir / candidate["model"]
                try:
                    scores, confusion, report, curves = evaluate(candidate_dir, frames["holdout"], include_curves=True)
                except Exception as error:
                    logger.warning("Holdout evaluation failed for %s (%s).", candidate["model"], type(error).__name__)
                    candidate["holdout_status"] = "failed"
                    continue
                results_dir = candidate_dir / "metrics"
                write_json(results_dir / "metrics.json", scores)
                write_json(
                    results_dir / "holdout_metrics.json",
                    {"split": "holdout", "row_count": len(frames["holdout"]), **scores},
                )
                if report is not None:
                    write_json(results_dir / "confusion_matrix.json", confusion)
                    write_json(results_dir / "classification_report.json", {"split": "holdout", **report})
                if curves is not None:
                    write_json(results_dir / "curves.json", curves)
                candidate["holdout_status"] = "completed"
                candidate.update({f"holdout_{name}": value for name, value in scores.items()})
                metadata_path = candidate_dir / "model.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata["metrics"]["test_data"] = scores
                write_json(metadata_path, metadata)
            evaluated = sum(row["holdout_status"] == "completed" for row in candidates)
            if not evaluated:
                raise RuntimeError("No AutoMM backbone completed holdout evaluation.")
            status.record(
                "evaluate_holdout",
                "completed",
                metrics={"evaluated": evaluated},
            )

        with status.stage("publish_results"):
            winner = candidates[0]
            rows = candidates + failed
            metric_name = metric_labels[ranking_metric]
            selection_key = f"selection_{ranking_metric}"
            holdout_key = f"holdout_{ranking_metric}"
            # Build arrows at runtime so the embedded trainer source stays ASCII for KFP manifest storage.
            direction = chr(0x2193 if is_regression else 0x2191)
            main_metrics = {
                selection_key: f"Selection {metric_name} {direction}",
                holdout_key: f"Holdout {metric_name}",
            }
            if is_regression:
                main_metrics.update(
                    (f"holdout_{metric}", f"Holdout {label}")
                    for metric, label in metric_labels.items()
                    if metric != ranking_metric
                )
            detail_fields = {
                "checkpoint": "Checkpoint",
                "checkpoint_license": "Weight license",
                "failure_type": "Failure",
                **{
                    f"{split.lower()}_{metric}": f"{split} {label}"
                    for split in ("Selection", "Holdout")
                    for metric, label in metric_labels.items()
                },
            }
            display_rows = []
            for row in rows:
                missing = "Training failed" if row["status"] == "failed" else "Holdout unavailable"
                scores = {
                    label: leaderboard_utils._format_metric_value(row.get(key, missing if key == holdout_key else ""))
                    for key, label in main_metrics.items()
                }
                details = {
                    label: leaderboard_utils._format_metric_value(row[key])
                    for key, label in detail_fields.items()
                    if key in row and key not in main_metrics
                }
                display_rows.append(
                    {
                        "Model": model_labels[row["model"]],
                        **scores,
                        "Fit time (s)": f"{row['fit_seconds']:.1f}" if "fit_seconds" in row else "",
                        "details": details,
                        "notebook": row.get("notebook", ""),
                        "predictor": row.get("predictor", ""),
                    }
                )
            ranks = pd.Index([row.get("rank", "") for row in rows], name="Rank")
            table = leaderboard_utils._build_leaderboard_table(
                pd.DataFrame(display_rows, index=ranks), highlight_winner=True, include_details=True
            )
            training_progress = leaderboard_utils._build_training_progress(
                tuning_history,
                metric=metric_labels[checkpoint_metric],
                lower_is_better=is_regression,
            )
            holdout_count = len(frames["holdout"])
            image_label = "image" if holdout_count == 1 else "images"
            description = f"Holdout scores use {holdout_count:,} unseen {image_label} and do not affect rank."
            if is_regression:
                target = staged.get("label_column", "label").replace("_", " ")
                description += f" Errors are in target units ({target})."
            html = leaderboard_utils._build_leaderboard_html(
                template_path=Path(leaderboard_utils.__file__).with_name("leaderboard_html_template.html"),
                table_html=table,
                eval_metric=f"selection {metric_name}",
                best_model_name=model_labels[winner["model"]],
                num_models=len(candidates),
                heading="AutoML Multimodal Leaderboard",
                description=description,
                winner_label="Top on selection",
                winner_note="Holdout unavailable" if winner["holdout_status"] == "failed" else "",
                training_progress_html=training_progress,
            )
            Path(leaderboard.path).write_text(html, encoding="utf-8")
            leaderboard.metadata["data"] = json.dumps(rows, allow_nan=False)
            leaderboard.metadata["display_name"] = "automl_leaderboard"
            model_names = [candidate["model"] for candidate in candidates]
            models_artifact.metadata["model_names"] = json.dumps(model_names)
            models_artifact.metadata["context"] = {
                "best_model_name": winner["model"],
                "task_type": staged["task_type"],
                "task_family": "image_prediction",
                "label_column": staged.get("label_column", "label"),
                "data_config": {
                    "split_config": {
                        "seed": seed,
                        "split_sizes": {name: len(rows) for name, rows in frames.items()},
                        "holdout_source": "external" if "external_test" in staged["data_quality"] else "internal",
                    },
                    "data_quality": staged["data_quality"],
                },
                "model_config": {"eval_metric": ranking_metric, "time_limit_seconds": budget, "use_gpu": use_gpu},
                "models": [
                    json.loads((model_dir / name / "model.json").read_text(encoding="utf-8")) for name in model_names
                ],
            }
            notebook = json.loads((assets_dir / "experiment_notebook.ipynb").read_text(encoding="utf-8"))
            notebook["cells"][1]["source"][0] = f"source_run_id = {run_id!r}\n"
            experiment_dir = Path(experiment_notebook.path)
            experiment_dir.mkdir(parents=True, exist_ok=True)
            write_json(experiment_dir / "automl_multimodal_experiment_notebook.ipynb", notebook)
            return winner["model_uri"]


def create_prebuilt_multimodal_training_component(base_image: str):
    """Compile the trainer for an image that already has the runtime dependencies."""
    return dsl.component(
        autogluon_multimodal_models_training.python_func,
        base_image=base_image,
        install_kfp_package=False,
        embedded_artifact_path=_runtime_assets.name,
    )
