"""Tests for the PyRMallet backend.

Coverage: 100%
Last Updated: December 31, 2026
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from lexos.exceptions import LexosException
from lexos.topic_modeling.mallet import Mallet, PyRMallet


class FakeLDA:
    """Minimal stand-in for the pyrmallet LatentDirichletAllocation API."""

    def __init__(self, *args, **kwargs):
        """Initialize the fake LDA model with predefined components and distributions."""
        self.components_ = np.array(
            [
                [0.9, 0.1, 0.0],
                [0.2, 0.7, 0.1],
            ],
            dtype=float,
        )
        self.doc_topic_distributions_ = np.array(
            [
                [0.8, 0.2],
                [0.3, 0.7],
            ],
            dtype=float,
        )
        self.feature_names_in_ = np.array(["alpha", "beta", "gamma"], dtype=object)
        self.n_features_in_ = 3

    def fit(self, docs):
        """Fit the fake LDA model to the given documents."""
        self.docs_ = docs
        return self

    def transform(self, docs):
        """Transform the given documents into topic distributions."""
        return np.array(
            [
                [0.9, 0.1],
                [0.4, 0.6],
            ],
            dtype=float,
        )


@pytest.fixture
def tmp_model_dir(tmp_path):
    """Create and return a temporary model directory for tests."""
    d = tmp_path / "pyrmallet_model"
    d.mkdir()
    return d


def test_pyrmallet_train_sets_canonical_metadata(tmp_model_dir, monkeypatch):
    """PyRMallet should persist the same canonical metadata keys as Mallet."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    monkeypatch.setattr(
        pyrmallet_mod,
        "LatentDirichletAllocation",
        FakeLDA,
    )

    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(["alpha beta gamma", "beta gamma"])
    model.train(num_topics=2, num_iterations=5, verbose=False)

    assert model.CANONICAL_DOC_TOPIC_KEY in model.metadata
    assert model.CANONICAL_TOPIC_KEYS_KEY in model.metadata
    assert model.CANONICAL_TERM_WEIGHTS_KEY in model.metadata
    assert model.CANONICAL_INFERENCER_KEY in model.metadata
    assert Path(model.metadata[model.CANONICAL_DOC_TOPIC_KEY]).exists()
    assert Path(model.metadata[model.CANONICAL_TOPIC_KEYS_KEY]).exists()
    assert Path(model.metadata[model.CANONICAL_TERM_WEIGHTS_KEY]).exists()


def test_pyrmallet_infer_returns_distributions(tmp_model_dir, monkeypatch):
    """Inference should return the same list-of-lists distribution contract as Mallet."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    monkeypatch.setattr(
        pyrmallet_mod,
        "LatentDirichletAllocation",
        FakeLDA,
    )

    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(["alpha beta gamma", "beta gamma"])
    model.train(num_topics=2, num_iterations=5, verbose=False)

    distributions = model.infer(docs=["alpha beta", "gamma"], show=False)

    assert isinstance(distributions, list)
    assert len(distributions) == 2
    assert all(len(doc) == 2 for doc in distributions)
    assert all(isinstance(value, float) for doc in distributions for value in doc)


def test_pyrmallet_maps_compatibility_defaults(tmp_model_dir, monkeypatch):
    """The adapter should preserve the meaningful PyRMallet defaults used for compatibility."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    captured = {}

    class RecordingLDA(FakeLDA):
        def __init__(self, **kwargs):
            captured.update(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(
        pyrmallet_mod,
        "LatentDirichletAllocation",
        RecordingLDA,
    )

    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(["alpha beta gamma", "beta gamma"], remove_stopwords=True)
    model.train(num_topics=2, num_iterations=5, optimize_interval=10, verbose=False)

    assert "stopwords" in captured
    assert captured["stopwords"] is not None
    assert captured["min_doc_freq"] == 1
    assert captured["max_doc_fraction"] == 1.0
    assert captured["optimize_interval"] == 10

    model.infer(docs=["alpha beta", "gamma"], show=False)
    assert captured["n_inference_iter"] == 50


def test_pyrmallet_doc_topic_file_matches_model_topic_count(tmp_model_dir, monkeypatch):
    """Doc-topic output must remain one dense vector per document to satisfy MALLET consumers."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    monkeypatch.setattr(
        pyrmallet_mod,
        "LatentDirichletAllocation",
        FakeLDA,
    )

    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(["alpha beta gamma", "beta gamma", "gamma alpha", "beta alpha"])
    model.train(num_topics=2, num_iterations=5, verbose=False)

    assert len(model.distributions) == 2
    assert all(len(dist) == 2 for dist in model.distributions)
    assert model.get_top_docs(topic=0, n=2).shape[0] == 2


def test_mallet_backend_factory_selects_pyrmallet(tmp_model_dir, monkeypatch):
    """The factory should route to the PyRMallet backend when requested."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    monkeypatch.setattr(
        pyrmallet_mod,
        "LatentDirichletAllocation",
        FakeLDA,
    )

    model = Mallet(model_dir=str(tmp_model_dir), backend="pyrmallet")

    assert isinstance(model, PyRMallet)
    assert model.backend == "pyrmallet"

    default_model = Mallet(model_dir=str(tmp_model_dir), backend="java")
    assert isinstance(default_model, Mallet)
    assert default_model.backend == "java"


def test_pyrmallet_validation_and_empty_file_output(tmp_model_dir, monkeypatch):
    """Exercise backend validation and the empty doc-topic output path."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    monkeypatch.setattr(pyrmallet_mod, "LatentDirichletAllocation", None)
    with pytest.raises(Exception):
        PyRMallet(model_dir=str(tmp_model_dir))

    monkeypatch.setattr(pyrmallet_mod, "LatentDirichletAllocation", FakeLDA)
    model = PyRMallet(model_dir=str(tmp_model_dir))
    empty_path = tmp_model_dir / "empty_doc_topic.txt"
    model._write_doc_topic_file(str(empty_path), [])
    assert empty_path.read_text() == "#doc\tlabel\n"


def test_pyrmallet_build_lda_rejects_missing_dependency(tmp_model_dir, monkeypatch):
    """Raise a clear error when the PyRMallet runtime is unavailable."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    monkeypatch.setattr(pyrmallet_mod, "LatentDirichletAllocation", FakeLDA)
    model = PyRMallet(model_dir=str(tmp_model_dir))
    monkeypatch.setattr(pyrmallet_mod, "LatentDirichletAllocation", None)
    with pytest.raises(LexosException, match="not installed"):
        model._build_lda(2, 5, False, True, 10)


def test_pyrmallet_stopword_and_fit_fallback_branches(tmp_model_dir, monkeypatch):
    """Exercise the stopword fallback and verbose training helper branches."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    monkeypatch.setattr(pyrmallet_mod, "LatentDirichletAllocation", FakeLDA)
    model = PyRMallet(model_dir=str(tmp_model_dir))

    assert model._compatibility_stopwords(False) is None
    with patch.dict(
        sys.modules,
        {
            "sklearn": None,
            "sklearn.feature_extraction": None,
            "sklearn.feature_extraction.text": None,
        },
    ):
        assert model._compatibility_stopwords(True) == []

    class FakeTqdm:
        def __init__(self, *args, **kwargs):
            self.n = 0

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def set_description(self, value):
            self.description = value

        def refresh(self):
            pass

    monkeypatch.setattr(pyrmallet_mod, "tqdm", FakeTqdm)
    fitted = model._fit_lda(FakeLDA(), ["alpha beta", "gamma delta"], 5, True)
    assert fitted is not None


def test_pyrmallet_custom_stoplists_and_deletion_preprocessing(
    tmp_model_dir, monkeypatch
):
    """Apply custom stopwords and phrase deletion in the Python backend."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    captured = {}

    class RecordingLDA(FakeLDA):
        def __init__(self, **kwargs):
            captured.update(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(pyrmallet_mod, "LatentDirichletAllocation", RecordingLDA)
    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(
        ["United Kingdom history"],
        remove_stopwords=False,
        stoplist=["the", "of"],
        deletion_phrases=["United Kingdom"],
    )
    model.train(num_topics=2, num_iterations=5, verbose=False)

    assert captured["stopwords"] == ["of", "the"]
    assert model._remove_deletion_phrases(
        ["United Kingdom and history"], ["United Kingdom"]
    ) == ["and history"]


def test_pyrmallet_infer_reuses_preprocessing_metadata(tmp_model_dir, monkeypatch):
    """Reuse imported stoplist and phrase deletion settings for inference."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    created = []

    class RecordingLDA(FakeLDA):
        def __init__(self, **kwargs):
            created.append((kwargs, self))
            super().__init__(**kwargs)

        def transform(self, docs):
            self.inference_docs = docs
            return super().transform(docs)

    monkeypatch.setattr(pyrmallet_mod, "LatentDirichletAllocation", RecordingLDA)
    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(
        ["United Kingdom history"],
        remove_stopwords=False,
        stoplist=["the"],
        deletion_phrases=["United Kingdom"],
    )
    model.train(num_topics=2, num_iterations=5, verbose=False)
    model.infer(["United Kingdom history"])

    inference_kwargs, inference_model = created[-1]
    assert inference_kwargs["stopwords"] == ["the"]
    assert inference_model.inference_docs == ["history"]


def test_pyrmallet_replaces_phrases_during_training_and_inference(
    tmp_model_dir, monkeypatch
):
    """Apply replacement pairs to PyRMallet training and inference texts."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    created = []

    class RecordingLDA(FakeLDA):
        def __init__(self, **kwargs):
            self.inference_docs = []
            created.append(self)
            super().__init__(**kwargs)

        def fit(self, docs):
            self.training_docs = docs
            return super().fit(docs)

        def transform(self, docs):
            self.inference_docs = docs
            return super().transform(docs)

    monkeypatch.setattr(pyrmallet_mod, "LatentDirichletAllocation", RecordingLDA)
    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(
        ["United Kingdom history"],
        replacement_phrases={"United Kingdom": "uk"},
    )
    model.train(num_topics=2, num_iterations=5, verbose=False)
    model.infer(["United Kingdom poetry"])

    assert created[0].training_docs == ["uk history"]
    assert created[-1].inference_docs == ["uk poetry"]


def test_pyrmallet_prune_rewrites_corpus_and_activates_vocabulary(
    tmp_model_dir, monkeypatch
):
    """Prune PyRMallet text and retain the active vocabulary for training."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    created = []

    class RecordingLDA(FakeLDA):
        def __init__(self, **kwargs):
            created.append(self)
            super().__init__(**kwargs)

        def fit(self, docs):
            self.training_docs = docs
            return super().fit(docs)

    monkeypatch.setattr(pyrmallet_mod, "LatentDirichletAllocation", RecordingLDA)
    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(
        [
            "common rare history",
            "common history",
            "common poetry",
        ],
        remove_stopwords=False,
    )
    result = model.prune(prune_count=1, prune_document_freq=2)

    assert result["retained_vocabulary"] == ["common"]
    assert result["removed_vocabulary"] == ["history", "poetry", "rare"]
    assert result["vocab_size_before"] == 4
    assert result["vocab_size_after"] == 1
    pruned = Path(result["output_path"])
    assert pruned.read_text().splitlines() == [
        "0\tno_label\tcommon",
        "1\tno_label\tcommon",
        "2\tno_label\tcommon",
    ]
    assert model.metadata["path_to_training_data"] == str(pruned)

    model.train(num_topics=2, num_iterations=5, verbose=False)
    assert created[0].training_docs == ["common", "common", "common"]


def test_pyrmallet_prune_applies_combined_idf_filters(tmp_model_dir):
    """Retain only terms satisfying both corpus-frequency and IDF bounds."""
    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(
        ["common middle rare", "common middle", "common"],
        remove_stopwords=False,
    )
    result = model.prune(min_idf=0.2, max_idf=1.0)
    assert result["retained_vocabulary"] == ["middle"]


def test_pyrmallet_prune_preserves_empty_documents(tmp_model_dir):
    """Preserve row IDs and labels when pruning removes every token."""
    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(["rare"], remove_stopwords=False)
    result = model.prune(prune_count=1)
    assert Path(result["output_path"]).read_text() == "0\tno_label\t\n"


def test_pyrmallet_prune_supports_non_tab_inputs_and_relative_output(
    tmp_model_dir,
):
    """Normalize one/two-column rows and resolve a simple output filename."""
    source = tmp_model_dir / "loose.txt"
    source.write_text(
        "\nalpha beta\ncustom-label\tgamma delta\n",
        encoding="utf-8",
    )
    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.metadata["path_to_training_data"] = str(source)
    result = model.prune(output_path="pruned.txt")
    assert result["output_path"] == str(tmp_model_dir / "pruned.txt")
    assert Path(result["output_path"]).read_text().splitlines() == [
        "0\tno_label\talpha beta",
        "1\tcustom-label\tgamma delta",
    ]


def test_pyrmallet_prune_requires_imported_data(tmp_model_dir):
    """Require an imported raw training file before pruning."""
    model = PyRMallet(model_dir=str(tmp_model_dir))
    with pytest.raises(LexosException, match="import_data"):
        model.prune()


def test_pyrmallet_prune_reuses_original_for_repeated_calls(tmp_model_dir):
    """Recompute repeated pruning from the original imported corpus."""
    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(
        ["alpha beta", "alpha gamma"],
        remove_stopwords=False,
    )
    first = model.prune(prune_count=1)
    second = model.prune(prune_count=0)
    assert first["retained_vocabulary"] == ["alpha"]
    assert second["retained_vocabulary"] == ["alpha", "beta", "gamma"]


def test_pyrmallet_inference_filters_to_pruned_vocabulary(tmp_model_dir, monkeypatch):
    """Filter inference text through the stored pruned vocabulary allowlist."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    created = []

    class RecordingLDA(FakeLDA):
        def __init__(self, **kwargs):
            created.append(self)
            super().__init__(**kwargs)

        def transform(self, docs):
            self.inference_docs = docs
            return super().transform(docs)

    monkeypatch.setattr(pyrmallet_mod, "LatentDirichletAllocation", RecordingLDA)
    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(["alpha alpha", "beta"], remove_stopwords=False)
    model.prune(prune_count=1)
    model.train(num_topics=2, num_iterations=5, verbose=False)
    model.infer(["alpha beta oov"])
    assert created[-1].inference_docs == ["alpha"]


def test_pyrmallet_model_array_normalization_and_padding(tmp_model_dir):
    """Exercise the feature-name fallback and array resizing/padding branches."""
    model = PyRMallet(model_dir=str(tmp_model_dir))

    class SparseArrayLDA:
        def __init__(self):
            self.components_ = np.ones((1, 2), dtype=float)

    doc_topic, topic_word, feature_names = model._normalize_model_arrays(
        SparseArrayLDA(),
        ["alpha beta", "gamma delta"],
        2,
    )

    assert len(doc_topic) == 2
    assert topic_word.shape == (2, 4)
    assert feature_names == ["alpha", "beta", "delta", "gamma"]

    class EmptyFeatureLDA:
        components_ = np.ones((1, 2), dtype=float)
        feature_names_in_ = np.array([], dtype=object)

    _, empty_components, fallback_names = model._normalize_model_arrays(
        EmptyFeatureLDA(),
        [],
        1,
    )
    assert empty_components.shape == (1, 2)
    assert fallback_names == ["token_0", "token_1"]


def test_pyrmallet_training_inference_and_metadata_validation_branches(
    tmp_model_dir, monkeypatch
):
    """Cover train/infer validation, invalid input handling, and metadata persistence."""
    import lexos.topic_modeling.mallet.pyrmallet as pyrmallet_mod

    monkeypatch.setattr(pyrmallet_mod, "LatentDirichletAllocation", FakeLDA)
    monkeypatch.setattr(pyrmallet_mod.msg, "good", MagicMock())

    model = PyRMallet(model_dir=str(tmp_model_dir))
    model.import_data(["alpha beta gamma", "beta gamma"])
    model.train(num_topics=2, num_iterations=5, verbose=True)
    assert pyrmallet_mod.msg.good.called

    assert model.infer(docs=["alpha beta"], show=True) is None

    training_file = tmp_model_dir / "docs.txt"
    training_file.write_text("alpha beta\n\ngamma\n", encoding="utf-8")
    assert model._convert_docs_to_training_list(str(training_file)) == [
        "alpha beta",
        "gamma",
    ]

    with pytest.raises(LexosException):
        model._convert_docs_to_training_list(True)
    with pytest.raises(LexosException):
        model.import_data(True)
    with pytest.raises(LexosException):
        model.import_data(["alpha", 1])
    with pytest.raises(LexosException):
        model._convert_docs_to_training_list(["alpha", 1])

    bare = PyRMallet()
    with pytest.raises(LexosException):
        bare.train()

    untrained = PyRMallet(model_dir=str(tmp_model_dir))
    untrained.metadata.pop("path_to_training_data", None)
    with pytest.raises(LexosException):
        untrained.train()

    fresh_inference_model = PyRMallet(model_dir=str(tmp_model_dir))
    fresh_inference_model.metadata.clear()
    with pytest.raises(LexosException):
        fresh_inference_model.infer(["alpha beta"])

    model.set_metadata("flag", "value")
    meta_path = tmp_model_dir / "meta.json"
    assert meta_path.exists()
    assert json.loads(meta_path.read_text())["flag"] == "value"
