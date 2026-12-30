"""test_evaluation.py.

Coverage: 100%
Last Updated: 12 December 2026

Tests for embeddings training evaluation helpers.
"""

import numpy as np
import pytest

from lexos.embeddings.training import (
    build_classification_report,
    build_confusion_matrix,
    build_per_label_metrics,
    confusion_matrix_to_dataframe,
    per_label_metrics_to_dataframe,
)


def test_build_confusion_matrix_counts():
    """Build confusion matrix with expected class counts."""
    y_true = [0, 0, 1, 1, 1, 2]
    y_pred = [0, 1, 1, 1, 2, 2]
    matrix = build_confusion_matrix(y_true=y_true, y_pred=y_pred, num_labels=3)
    expected = np.array([[1, 1, 0], [0, 2, 1], [0, 0, 1]], dtype=np.int64)
    assert np.array_equal(matrix, expected)


def test_build_per_label_metrics_values():
    """Compute per-label metrics from a confusion matrix."""
    matrix = np.array([[3, 1], [1, 1]], dtype=np.int64)
    per_label = build_per_label_metrics(matrix, ["A", "B"])
    assert per_label["A"]["support"] == 4
    assert per_label["B"]["support"] == 2
    assert per_label["A"]["precision"] == 0.75
    assert per_label["B"]["recall"] == 0.5


def test_build_classification_report_contains_summary_and_details():
    """Return summary, per-label metrics, and confusion matrix payload."""
    report = build_classification_report(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 1, 1],
        label_names=["A", "B"],
    )
    assert report["summary"]["accuracy"] == 0.75
    assert "macro_f1" in report["summary"]
    assert set(report["per_label"].keys()) == {"A", "B"}
    assert report["confusion_matrix"] == [[1, 1], [0, 2]]


def test_confusion_matrix_dataframe_adapter():
    """Convert confusion matrix payload to labeled DataFrame."""
    df = confusion_matrix_to_dataframe([[2, 1], [0, 3]], ["A", "B"])
    assert list(df.index) == ["A", "B"]
    assert list(df.columns) == ["A", "B"]
    assert int(df.loc["B", "B"]) == 3


def test_per_label_dataframe_adapter():
    """Convert per-label metrics payload to tidy DataFrame."""
    per_label = {
        "A": {"precision": 0.5, "recall": 1.0, "f1": 2 / 3, "support": 2},
        "B": {"precision": 1.0, "recall": 0.5, "f1": 2 / 3, "support": 2},
    }
    df = per_label_metrics_to_dataframe(per_label)
    assert list(df.index) == ["A", "B"]
    assert "precision" in df.columns
    assert int(df.loc["A", "support"]) == 2


def test_classification_report_handles_empty_and_zero_support_labels():
    """Handle reports with zero observations and unsupported labels."""
    report = build_classification_report(
        y_true=[0],
        y_pred=[0],
        label_names=["A", "B"],
    )
    assert report["summary"]["accuracy"] == 1.0
    assert report["per_label"]["B"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "support": 0,
    }


def test_evaluation_helpers_reject_misaligned_predictions():
    """Reject true/predicted sequences with different lengths."""
    with pytest.raises(ValueError, match="same length"):
        build_confusion_matrix([0, 1], [0], num_labels=2)


def test_evaluation_helpers_reject_nonpositive_label_count():
    """Reject an invalid zero-label confusion matrix."""
    with pytest.raises(ValueError, match="greater than zero"):
        build_confusion_matrix([], [], num_labels=0)


def test_evaluation_helpers_reject_invalid_label_ids():
    """Reject labels outside the declared label range."""
    with pytest.raises(IndexError, match="outside"):
        build_confusion_matrix([0, 2], [0, 1], num_labels=2)


def test_per_label_metrics_validate_matrix_dimensions():
    """Reject confusion matrices that cannot map to label names."""
    with pytest.raises(ValueError, match="one row and column"):
        build_per_label_metrics(np.ones((2, 3)), ["A", "B"])


def test_dataframe_adapters_validate_dimensions():
    """Reject confusion matrices that do not match label count."""
    with pytest.raises(ValueError, match="shape"):
        confusion_matrix_to_dataframe([[1, 0]], ["A", "B"])
