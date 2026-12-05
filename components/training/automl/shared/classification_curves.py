"""Build the classification curve payloads shared by AutoML predictors."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


def _serialize_curve_array(values: Any) -> list[float]:
    import numpy as np

    return [float(v) for v in np.asarray(values).tolist()]


def _serialize_curve_thresholds(values: Any) -> list[float | str]:
    import numpy as np

    serialized: list[float | str] = []
    for value in np.asarray(values).tolist():
        if isinstance(value, (float, np.floating)) and np.isposinf(value):
            serialized.append("inf")
        elif isinstance(value, (float, np.floating)) and np.isneginf(value):
            serialized.append("-inf")
        else:
            serialized.append(float(value))
    return serialized


def _binarize_labels(y_true, positive_label: Any) -> np.ndarray:
    import pandas as pd

    labels = y_true if isinstance(y_true, pd.Series) else pd.Series(y_true)
    return (labels == positive_label).astype(int).to_numpy()


def _resolve_positive_column(classes: list[Any], positive_class: Any | None) -> Any:
    if positive_class is not None and positive_class in classes:
        return positive_class
    if len(classes) == 2:
        logger.warning(
            "positive_class not specified for binary classification; defaulting to %r as positive class "
            "(available classes: %r). Set positive_class explicitly for clarity.",
            classes[1],
            classes,
        )
        return classes[1]
    raise ValueError(
        f"Cannot resolve positive class from proba columns {classes!r}; "
        f"pass positive_class explicitly (got {positive_class!r})."
    )


def _roc_curve_block(y_true_binary: np.ndarray, y_score: np.ndarray) -> dict[str, Any]:
    import math

    from sklearn.metrics import roc_auc_score, roc_curve

    fpr, tpr, thresholds = roc_curve(y_true_binary, y_score)
    auc = float(roc_auc_score(y_true_binary, y_score))

    if math.isnan(auc):
        raise ValueError(
            "Cannot compute ROC AUC: only one class present in test data. "
            "ROC curves require both positive and negative examples."
        )

    return {
        "auc": auc,
        "fpr": _serialize_curve_array(fpr),
        "tpr": _serialize_curve_array(tpr),
        "thresholds": _serialize_curve_thresholds(thresholds),
    }


def _pr_curve_block(y_true_binary: np.ndarray, y_score: np.ndarray, baseline_precision: float) -> dict[str, Any]:
    import math

    from sklearn.metrics import average_precision_score, precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true_binary, y_score)
    average_precision = float(average_precision_score(y_true_binary, y_score))

    if math.isnan(average_precision):
        raise ValueError(
            "Cannot compute precision-recall curve: only one class present in test data. "
            "Precision-recall curves require both positive and negative examples."
        )

    return {
        "average_precision": average_precision,
        "precision": _serialize_curve_array(precision),
        "recall": _serialize_curve_array(recall),
        "thresholds": _serialize_curve_array(thresholds),
        "baseline_precision": baseline_precision,
    }


def _macro_weighted_curve_metric(values: list[float], weights: list[int]) -> float:
    import numpy as np

    if not values:
        return 0.0
    if sum(weights) == 0:
        return float(np.mean(values))
    return float(np.average(values, weights=weights))


def _build_binary_curves_json(y_true, proba_df, positive_class: Any | None) -> dict[str, Any]:
    classes = list(proba_df.columns)
    positive_label = _resolve_positive_column(classes, positive_class)
    y_true_binary = _binarize_labels(y_true, positive_label)
    y_score = proba_df[positive_label].to_numpy()
    num_positive = int(y_true_binary.sum())
    num_samples = len(y_true_binary)
    roc_block = _roc_curve_block(y_true_binary, y_score)
    roc_block["support"] = num_positive
    pr_block = _pr_curve_block(
        y_true_binary,
        y_score,
        baseline_precision=num_positive / num_samples if num_samples else 0.0,
    )
    pr_block["support"] = num_positive
    return {
        "task_type": "binary",
        "positive_class": positive_label.item() if hasattr(positive_label, "item") else positive_label,
        "num_samples": num_samples,
        "num_positive": num_positive,
        "num_negative": num_samples - num_positive,
        "roc_curve": roc_block,
        "precision_recall_curve": pr_block,
    }


def _build_multiclass_curves_json(y_true, proba_df) -> dict[str, Any]:
    import numpy as np

    classes = list(proba_df.columns)
    num_samples = len(y_true)
    per_class_roc: dict[str, dict[str, Any]] = {}
    per_class_pr: dict[str, dict[str, Any]] = {}
    roc_aucs: list[float] = []
    ap_scores: list[float] = []
    weights: list[int] = []
    skipped_classes: list[str] = []

    for label in classes:
        key = str(label.item() if hasattr(label, "item") else label)
        y_true_binary = _binarize_labels(y_true, label)
        support = int(y_true_binary.sum())
        y_score = proba_df[label].to_numpy()
        try:
            roc = _roc_curve_block(y_true_binary, y_score)
            roc["support"] = support
            per_class_roc[key] = roc
            roc_aucs.append(roc["auc"])
            pr = _pr_curve_block(
                y_true_binary,
                y_score,
                baseline_precision=support / num_samples if num_samples else 0.0,
            )
            per_class_pr[key] = pr
            ap_scores.append(pr["average_precision"])
            weights.append(support)
        except ValueError as e:
            logger.warning(
                "Skipping ROC/PR curves for class %r: %s",
                key,
                e,
            )
            skipped_classes.append(key)

    if not per_class_roc:
        raise ValueError(
            "Cannot compute multiclass curves: no class had both positive and negative "
            f"examples in test data (skipped: {skipped_classes})."
        )

    serializable_classes = [c.item() if hasattr(c, "item") else c for c in classes]

    payload: dict[str, Any] = {
        "task_type": "multiclass",
        "strategy": "ovr",
        "num_classes": len(classes),
        "classes": serializable_classes,
        "num_samples": num_samples,
        "roc_curve": {
            "auc_macro": float(np.mean(roc_aucs)),
            "auc_weighted": _macro_weighted_curve_metric(roc_aucs, weights),
            "per_class": per_class_roc,
        },
        "precision_recall_curve": {
            "average_precision_macro": float(np.mean(ap_scores)),
            "average_precision_weighted": _macro_weighted_curve_metric(ap_scores, weights),
            "per_class": per_class_pr,
        },
    }
    if skipped_classes:
        payload["skipped_classes"] = skipped_classes
    return payload


def build_curves_json(
    y_true,
    y_proba,
    curves_task_type: str,
    positive_class: Any | None = None,
) -> dict[str, Any]:
    """Build curves.json for binary or multiclass classification."""
    import pandas as pd

    if curves_task_type not in {"binary", "multiclass"}:
        raise ValueError(f"task_type must be 'binary' or 'multiclass'; got {curves_task_type!r}.")

    y_true_series = pd.Series(y_true)
    proba_df = y_proba if hasattr(y_proba, "columns") else pd.DataFrame(y_proba)

    if curves_task_type == "binary":
        return _build_binary_curves_json(y_true_series, proba_df, positive_class)
    return _build_multiclass_curves_json(y_true_series, proba_df)
