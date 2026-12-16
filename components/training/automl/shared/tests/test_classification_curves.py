"""Unit tests for the AutoML classification curve payloads."""

import json

import pytest
from kfp_components.components.training.automl.shared.classification_curves import (
    _serialize_curve_thresholds,
    build_curves_json,
)

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn.metrics")


@pytest.mark.parametrize(
    ("positive_class", "expected_label", "expected_support"),
    [("cat", "cat", 1), (None, "dog", 2)],
)
def test_binary_curves(positive_class, expected_label, expected_support):
    """Use the requested positive label or default to the second probability column."""
    probabilities = pd.DataFrame({"cat": [0.9, 0.3, 0.1], "dog": [0.1, 0.7, 0.9]})

    curves = build_curves_json(["cat", "dog", "dog"], probabilities, "binary", positive_class=positive_class)

    assert curves["task_type"] == "binary"
    assert curves["positive_class"] == expected_label
    assert curves["num_samples"] == 3
    assert curves["num_positive"] == expected_support
    assert curves["num_negative"] == 3 - expected_support

    roc = curves["roc_curve"]
    assert roc["auc"] == 1.0
    assert roc["support"] == expected_support
    assert (roc["fpr"][0], roc["tpr"][0]) == (0.0, 0.0)
    assert (roc["fpr"][-1], roc["tpr"][-1]) == (1.0, 1.0)
    assert len(roc["fpr"]) == len(roc["tpr"]) == len(roc["thresholds"])
    assert roc["thresholds"][0] == "inf"

    pr = curves["precision_recall_curve"]
    assert pr["average_precision"] == 1.0
    assert pr["support"] == expected_support
    assert pr["baseline_precision"] == pytest.approx(expected_support / 3)
    assert len(pr["precision"]) == len(pr["recall"]) == len(pr["thresholds"]) + 1
    assert (pr["precision"][-1], pr["recall"][-1]) == (1.0, 0.0)


def test_multiclass_curves():
    """Build one-vs-rest curves and weight aggregate metrics by class support."""
    probabilities = pd.DataFrame(
        {"cat": [0.8, 0.3, 0.4, 0.1], "dog": [0.1, 0.5, 0.55, 0.2], "bird": [0.1, 0.2, 0.05, 0.7]}
    )

    curves = build_curves_json(["cat", "cat", "dog", "bird"], probabilities, "multiclass")

    assert curves["task_type"] == "multiclass"
    assert curves["strategy"] == "ovr"
    assert curves["classes"] == ["cat", "dog", "bird"]
    assert curves["num_classes"] == 3
    assert curves["num_samples"] == 4

    roc = curves["roc_curve"]
    assert {label: block["support"] for label, block in roc["per_class"].items()} == {"cat": 2, "dog": 1, "bird": 1}
    assert {label: block["auc"] for label, block in roc["per_class"].items()} == {"cat": 0.75, "dog": 1.0, "bird": 1.0}
    assert roc["auc_macro"] == pytest.approx(11 / 12)
    assert roc["auc_weighted"] == pytest.approx(7 / 8)

    pr = curves["precision_recall_curve"]
    assert {label: block["baseline_precision"] for label, block in pr["per_class"].items()} == {
        "cat": 0.5,
        "dog": 0.25,
        "bird": 0.25,
    }
    assert {label: block["average_precision"] for label, block in pr["per_class"].items()} == pytest.approx(
        {"cat": 5 / 6, "dog": 1.0, "bird": 1.0}
    )
    assert pr["average_precision_macro"] == pytest.approx(17 / 18)
    assert pr["average_precision_weighted"] == pytest.approx(11 / 12)


def test_unresolvable_positive_class():
    """Reject binary probabilities without a resolvable positive column."""
    with pytest.raises(ValueError, match="Cannot resolve positive class"):
        build_curves_json(["cat"], pd.DataFrame({"cat": [1.0]}), "binary", positive_class="dog")


def test_infinite_thresholds_serialize_as_json_strings():
    """Serialize both infinities while keeping finite thresholds numeric."""
    thresholds = _serialize_curve_thresholds([float("inf"), 0.5, float("-inf")])

    assert json.dumps(thresholds, allow_nan=False) == '["inf", 0.5, "-inf"]'


@pytest.mark.parametrize(
    ("task_type", "error"),
    [("binary", "only one class present"), ("multiclass", "no class had both positive and negative examples")],
)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
def test_single_class_holdout_raises(task_type, error):
    """Require positive and negative examples for ROC and PR curves."""
    probabilities = pd.DataFrame({"cat": [0.9, 0.6], "dog": [0.1, 0.4]})

    with pytest.raises(ValueError, match=error):
        build_curves_json(["cat", "cat"], probabilities, task_type, positive_class="cat")
