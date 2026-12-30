"""test_mlp_pipeline.py.

Coverage target: core MLP pipeline compatibility paths.

Coverage: 100%

Last Updated: December 30, 2026
"""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.neural_network import MLPClassifier

from lexos.classification import MLPClassifierPipeline, MLPPipeline
from lexos.classification import mlp_pipeline as mlp_module


def test_mlp_pipeline_uses_mlp_estimator_by_default() -> None:
    """Default estimator should be sklearn MLPClassifier."""
    pipeline = MLPClassifierPipeline(max_iter=200)
    assert isinstance(pipeline.estimator, MLPClassifier)
    assert pipeline.model is pipeline.estimator


def test_mlp_pipeline_alias_and_fit_predict_round_trip() -> None:
    """Legacy MLPPipeline alias should fit and predict through current backend API."""
    pipeline = MLPPipeline(max_iter=200)
    texts = [
        "history literature",
        "history archive",
        "finance markets",
        "finance report",
    ]
    labels = ["history", "history", "finance", "finance"]

    pipeline.fit(texts, labels)
    predictions = pipeline.predict(texts)
    scores = pipeline.predict_scores(texts)

    assert len(predictions) == len(texts)
    assert all(isinstance(value, str) for value in predictions)
    assert len(scores) == len(texts)
    assert all(isinstance(row, dict) for row in scores)


def test_mlp_pipeline_execute_training_with_holdout_and_cv() -> None:
    """execute_training should return final, holdout, and CV metrics when enabled."""
    pipeline = MLPClassifierPipeline(
        max_iter=200,
        run_holdout=True,
        run_cv=True,
        cv_splits=2,
        test_size=0.5,
    )
    texts = [
        "history literature",
        "history archive",
        "finance market",
        "finance report",
    ]
    labels = ["history", "history", "finance", "finance"]

    result = pipeline.execute_training(texts, labels)

    assert "final_model" in result
    assert result["holdout_metrics"] is not None
    assert not result["cv_fold_metrics"].empty
    assert result["cv_mean_metrics"] is not None
    assert "accuracy" in result["final_metrics"]


def test_mlp_pipeline_execute_training_with_dataframe_and_active_features() -> None:
    """execute_training should support DataFrame inputs and active feature filtering."""
    pipeline = MLPClassifierPipeline(max_iter=200, run_holdout=False, run_cv=False)
    data = pd.DataFrame(
        {
            "feature_1": [1.0, 0.9, 0.1, 0.2],
            "feature_2": [0.0, 0.1, 1.0, 0.8],
            "feature_3": [0.2, 0.3, 0.7, 0.6],
        }
    )
    labels = ["A", "A", "B", "B"]

    result = pipeline.execute_training(data, labels, active_features=["feature_1"])

    assert result["holdout_metrics"] is None
    assert result["cv_mean_metrics"] is None
    assert "macro_f1" in result["final_metrics"]


def test_mlp_pipeline_reports_missing_sklearn(monkeypatch) -> None:
    """Raise a clear error when scikit-learn is unavailable."""
    monkeypatch.setattr(mlp_module, "MLPClassifier", None)
    with pytest.raises(ImportError, match="scikit-learn is required"):
        MLPClassifierPipeline()


def test_tokenize_items_supports_iterables_and_shaped_values() -> None:
    """Tokenize iterable and shaped values through non-string branches."""

    class ShapedToken:
        """Represent a shaped scalar whose string value is alphabetic."""

        shape = ()

        def __str__(self) -> str:
            """Return an alphabetic token."""
            return "delta"

    pipeline = MLPClassifierPipeline(include_bigrams=False)
    tokens = pipeline._tokenize_items(
        [["Alpha", "BETA", "123"], ("gamma", 3), ShapedToken()]
    )
    assert tokens == [["alpha", "beta"], ["gamma"], ["delta"]]


def test_tokenize_items_rejects_empty_documents() -> None:
    """Reject documents that produce no usable alphabetical tokens."""
    pipeline = MLPClassifierPipeline(include_bigrams=False)
    with pytest.raises(ValueError, match="zero tokens"):
        pipeline._tokenize_items(["123 !!!"])


def test_normalize_active_features_supports_selector_types() -> None:
    """Normalize DataFrame, Index, string, and iterable feature selectors."""
    pipeline = MLPClassifierPipeline()
    frame = pd.DataFrame(columns=["a", "b"])
    assert pipeline._normalize_active_features(None) is None
    assert pipeline._normalize_active_features(frame) == ["a", "b"]
    assert pipeline._normalize_active_features(pd.Index(["a", "b"])) == ["a", "b"]
    assert pipeline._normalize_active_features("a") == ["a"]
    assert pipeline._normalize_active_features(("a", "b")) == ["a", "b"]


def test_filter_active_features_supports_dataframe_array_and_sparse() -> None:
    """Filter supported matrix representations by named feature positions."""
    pipeline = MLPClassifierPipeline()
    frame = pd.DataFrame({"a": [1], "b": [2]})
    array = np.array([[1, 2]])
    csr = sparse.csr_matrix(array)

    pd.testing.assert_frame_equal(
        pipeline._filter_active_features(["a", "b"], frame, ["b"]),
        frame[["b"]],
    )
    np.testing.assert_array_equal(
        pipeline._filter_active_features(["a", "b"], array, ["b"]),
        np.array([[2]]),
    )
    np.testing.assert_array_equal(
        pipeline._filter_active_features(["a", "b"], csr, ["b"]).toarray(),
        np.array([[2]]),
    )
    assert pipeline._filter_active_features(["a"], array, None) is array


def test_filter_active_features_rejects_missing_dataframe_columns() -> None:
    """Reject selected feature names absent from a DataFrame."""
    pipeline = MLPClassifierPipeline()
    with pytest.raises(ValueError, match="not present"):
        pipeline._filter_active_features(["a"], pd.DataFrame({"a": [1]}), ["missing"])


def test_apply_smote_branches(monkeypatch) -> None:
    """Exercise disabled, unavailable, and available SMOTE branches."""
    pipeline = MLPClassifierPipeline(use_smote=False)
    matrix = np.array([[1], [2]])
    labels = np.array(["A", "B"])
    unchanged_matrix, unchanged_labels = pipeline._apply_smote(matrix, labels)
    assert unchanged_matrix is matrix
    assert unchanged_labels is labels

    pipeline = MLPClassifierPipeline(use_smote=True)
    monkeypatch.setattr(mlp_module, "SMOTE", None)
    with pytest.raises(ImportError, match="imbalanced-learn"):
        pipeline._apply_smote(matrix, labels)

    class FakeSMOTE:
        """Return deterministic dense resampling output."""

        def __init__(self, random_state):
            """Record the requested random state."""
            self.random_state = random_state

        def fit_resample(self, feature_matrix, target):
            """Return repeated rows to simulate resampling."""
            return np.vstack([feature_matrix, feature_matrix]), np.tile(target, 2)

    monkeypatch.setattr(mlp_module, "SMOTE", FakeSMOTE)
    resampled_matrix, resampled_labels = pipeline._apply_smote(matrix, labels)
    assert resampled_matrix.shape == (4, 1)
    assert resampled_labels.tolist() == ["A", "B", "A", "B"]


def test_execute_training_reports_missing_dependencies(monkeypatch) -> None:
    """Raise a clear error when an evaluation dependency is unavailable."""
    pipeline = MLPClassifierPipeline()
    monkeypatch.setattr(mlp_module, "confusion_matrix", None)
    with pytest.raises(ImportError, match="execute_training"):
        pipeline.execute_training(pd.DataFrame({"x": [1]}), ["A"])


def test_execute_training_dataframe_holdout_branch() -> None:
    """Exercise DataFrame holdout splitting and reporting."""
    pipeline = MLPClassifierPipeline(
        max_iter=200,
        run_holdout=True,
        test_size=0.5,
    )
    data = pd.DataFrame(
        {
            "feature_1": [1.0, 0.9, 0.1, 0.2],
            "feature_2": [0.0, 0.1, 1.0, 0.8],
        }
    )
    result = pipeline.execute_training(data, ["A", "A", "B", "B"])
    assert result["holdout_metrics"] is not None
    assert not result["holdout_confusion_matrix"].empty


def test_execute_training_dataframe_cv_branch() -> None:
    """Exercise DataFrame cross-validation splitting and aggregation."""
    pipeline = MLPClassifierPipeline(max_iter=200, run_cv=True, cv_splits=2)
    data = pd.DataFrame(
        {
            "feature_1": [1.0, 0.9, 0.1, 0.2],
            "feature_2": [0.0, 0.1, 1.0, 0.8],
        }
    )
    result = pipeline.execute_training(data, ["A", "A", "B", "B"])
    assert len(result["cv_fold_metrics"]) == 2
    assert set(result["cv_mean_metrics"]) == {
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    }
