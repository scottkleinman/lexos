"""evaluation.py.

Evaluation helpers for training workflows.

Last Updated: 12 December 2026
Last Tested: 12 December 2026
"""

from typing import Any

import numpy as np
import pandas as pd


def _safe_div(numerator: float, denominator: float) -> float:
    """Return safe float division with zero-denominator guard.

    Args:
        numerator (float): The numerator for division.
        denominator (float): The denominator for division.

    Returns:
        float: Result of division, or 0.0 if denominator is zero.
    """
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def build_confusion_matrix(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    num_labels: int,
) -> np.ndarray:
    """Build an integer confusion matrix from encoded label IDs.

    Args:
        y_true (list[int] | np.ndarray): True label IDs.
        y_pred (list[int] | np.ndarray): Predicted label IDs.
        num_labels (int): Number of distinct labels.

    Returns:
        np.ndarray: Confusion matrix of shape (num_labels, num_labels).
    """
    if num_labels <= 0:
        raise ValueError("`num_labels` must be greater than zero.")
    if len(y_true) != len(y_pred):
        raise ValueError("`y_true` and `y_pred` must have the same length.")

    matrix = np.zeros((num_labels, num_labels), dtype=np.int64)
    for true_id, pred_id in zip(y_true, y_pred):
        true_index = int(true_id)
        pred_index = int(pred_id)
        if not 0 <= true_index < num_labels or not 0 <= pred_index < num_labels:
            raise IndexError(
                f"Label ID pair ({true_index}, {pred_index}) is outside the "
                f"declared range 0..{num_labels - 1}."
            )
        matrix[true_index, pred_index] += 1
    return matrix


def build_per_label_metrics(
    confusion_matrix: np.ndarray,
    label_names: list[str],
) -> dict[str, dict[str, float | int]]:
    """Compute precision/recall/F1/support from a confusion matrix.

    Args:
        confusion_matrix (np.ndarray): Confusion matrix of shape (num_labels, num_labels).
        label_names (list[str]): List of label names corresponding to matrix indices.

    Returns:
        dict[str, dict[str, float | int]]: Per-label metrics including precision, recall, F1, and support.
    """
    if confusion_matrix.shape != (len(label_names), len(label_names)):
        raise ValueError(
            "`confusion_matrix` must have one row and column per label name."
        )

    per_label: dict[str, dict[str, float | int]] = {}
    for idx, label in enumerate(label_names):
        tp = float(confusion_matrix[idx, idx])
        fp = float(confusion_matrix[:, idx].sum() - tp)
        fn = float(confusion_matrix[idx, :].sum() - tp)
        support = int(confusion_matrix[idx, :].sum())
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return per_label


def build_classification_report(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    label_names: list[str],
) -> dict[str, Any]:
    """Build a structured classification report and confusion matrix payload.

    Args:
        y_true (list[int] | np.ndarray): True label IDs.
        y_pred (list[int] | np.ndarray): Predicted label IDs.
        label_names (list[str]): List of label names corresponding to label IDs.

    Returns:
        dict[str, Any]: Structured classification report including per-label metrics and confusion matrix.
    """
    confusion = build_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        num_labels=len(label_names),
    )
    per_label = build_per_label_metrics(confusion, label_names)
    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    accuracy = _safe_div(correct, total)

    f1_values = [float(v["f1"]) for v in per_label.values()]
    precision_values = [float(v["precision"]) for v in per_label.values()]
    recall_values = [float(v["recall"]) for v in per_label.values()]

    supports = [int(v["support"]) for v in per_label.values()]
    weighted_f1 = _safe_div(
        sum(float(v["f1"]) * s for v, s in zip(per_label.values(), supports)),
        sum(supports),
    )
    weighted_precision = _safe_div(
        sum(float(v["precision"]) * s for v, s in zip(per_label.values(), supports)),
        sum(supports),
    )
    weighted_recall = _safe_div(
        sum(float(v["recall"]) * s for v, s in zip(per_label.values(), supports)),
        sum(supports),
    )

    return {
        "labels": list(label_names),
        "summary": {
            "accuracy": accuracy,
            "macro_precision": float(np.mean(precision_values))
            if precision_values
            else 0.0,
            "macro_recall": float(np.mean(recall_values)) if recall_values else 0.0,
            "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
            "weighted_precision": weighted_precision,
            "weighted_recall": weighted_recall,
            "weighted_f1": weighted_f1,
            "total_support": total,
        },
        "per_label": per_label,
        "confusion_matrix": confusion.tolist(),
    }


def confusion_matrix_to_dataframe(
    confusion_matrix: list[list[int]] | np.ndarray,
    label_names: list[str],
) -> pd.DataFrame:
    """Adapt confusion-matrix payload into a labeled pandas DataFrame.

    Args:
        confusion_matrix (list[list[int]] | np.ndarray): Confusion matrix to convert.
        label_names (list[str]): List of label names corresponding to matrix indices.

    Returns:
        pd.DataFrame: Labeled pandas DataFrame representing the confusion matrix.
    """
    matrix = np.asarray(confusion_matrix, dtype=np.int64)
    expected_shape = (len(label_names), len(label_names))
    if matrix.shape != expected_shape:
        raise ValueError(
            f"`confusion_matrix` shape {matrix.shape} does not match labels "
            f"shape {expected_shape}."
        )
    return pd.DataFrame(matrix, index=label_names, columns=label_names)


def per_label_metrics_to_dataframe(
    per_label_metrics: dict[str, dict[str, float | int]],
) -> pd.DataFrame:
    """Adapt per-label metrics payload into a tidy pandas DataFrame.

    Args:
        per_label_metrics (dict[str, dict[str, float | int]]): Per-label metrics including precision, recall, F1, and support.

    Returns:
        pd.DataFrame: Tidy pandas DataFrame representing per-label metrics.
    """
    rows = []
    for label, metrics in per_label_metrics.items():
        rows.append(
            {
                "label": label,
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1": float(metrics["f1"]),
                "support": int(metrics["support"]),
            }
        )
    return pd.DataFrame(rows).set_index("label")
