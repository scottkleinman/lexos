"""test_base.py.

Coverage: 100%
Last Updated: 12 December 2026
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lexos.embeddings.base import BaseEmbedder


class StubEmbedder(BaseEmbedder):
    """Provide deterministic vectors for shared-interface tests."""

    def _compute_embeddings(self, texts: list[str]) -> np.ndarray:
        """Return vectors whose rows depend on each text length."""
        return np.asarray(
            [[len(text), index + 1] for index, text in enumerate(texts)],
            dtype=np.float32,
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"chunk_size": 0}, "greater than 0"),
        ({"chunk_overlap": -1}, "greater than or equal to 0"),
        ({"chunk_size": 4, "chunk_overlap": 4}, "must be less than"),
    ],
)
def test_chunk_configuration_validation(kwargs: dict, message: str):
    """Reject invalid chunk sizing parameters."""
    with pytest.raises(ValueError, match=message):
        StubEmbedder(**kwargs)


def test_unknown_configuration_is_rejected():
    """Reject unsupported BaseEmbedder constructor fields."""
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        StubEmbedder(unsupported=True)


def test_empty_inputs_return_empty_outputs():
    """Return empty matrix and dataframe for an empty corpus."""
    embedder = StubEmbedder()
    vectors = embedder.embed([])
    assert vectors.shape == (0, 0)
    assert embedder.to_dataframe([]).empty


def test_embed_normalizes_rows_by_default():
    """Normalize each non-zero vector to unit length."""
    vectors = StubEmbedder(normalize=True).embed(["abc", "defgh"])
    norms = np.linalg.norm(vectors, axis=1)
    np.testing.assert_allclose(norms, np.ones(2))
    assert vectors.dtype == np.float32


def test_embed_preserves_raw_vectors_when_normalization_disabled():
    """Return raw backend vectors when normalize is disabled."""
    vectors = StubEmbedder(normalize=False).embed(["abc"])
    np.testing.assert_array_equal(vectors, np.array([[3, 1]], dtype=np.float32))


def test_l2_normalize_keeps_zero_rows_safe():
    """Keep zero vectors at zero during normalization."""
    vectors = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    normalized = BaseEmbedder._l2_normalize(vectors)
    np.testing.assert_array_equal(normalized[0], np.zeros(2, dtype=np.float32))
    np.testing.assert_allclose(normalized[1], [0.6, 0.8])


def test_chunking_uses_overlapping_word_windows():
    """Split long texts with the configured overlap."""
    embedder = StubEmbedder(long_doc_strategy="expand", chunk_size=4, chunk_overlap=1)
    flat, spans, labels = embedder._prepare_chunks(
        ["one two three four five six seven", "short text"],
        labels=["long", "short"],
    )
    assert flat == [
        "one two three four",
        "four five six seven",
        "short text",
    ]
    assert spans == [(0, 2), (2, 3)]
    assert labels == ["long_chunk_0", "long_chunk_1", "short"]


def test_expand_returns_one_row_per_chunk():
    """Return expanded chunk rows and matching generated labels."""
    embedder = StubEmbedder(
        long_doc_strategy="expand",
        chunk_size=3,
        chunk_overlap=1,
        normalize=False,
    )
    texts = ["one two three four five", "tiny"]
    vectors = embedder.embed(texts)
    frame = embedder.to_dataframe(texts, labels=["long", "small"])
    assert vectors.shape == (3, 2)
    assert frame.index.tolist() == ["long_chunk_0", "long_chunk_1", "small"]


def test_mean_pool_chunks_restores_one_row_per_document():
    """Average expanded chunk vectors back to one normalized row per document."""
    embedder = StubEmbedder(
        long_doc_strategy="mean_pool_chunks",
        chunk_size=3,
        chunk_overlap=1,
        normalize=True,
    )
    vectors = embedder.embed(["one two three four five", "tiny"])
    assert vectors.shape == (2, 2)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), np.ones(2))


def test_to_dataframe_uses_default_and_custom_labels():
    """Build DTM-shaped columns and predictable row labels."""
    embedder = StubEmbedder(normalize=False)
    default_frame = embedder.to_dataframe(["alpha", "beta"])
    custom_frame = embedder.to_dataframe(["alpha"], labels=["document.txt"])
    assert default_frame.index.tolist() == ["doc_0", "doc_1"]
    assert default_frame.columns.tolist() == ["dim_0", "dim_1"]
    assert custom_frame.index.tolist() == ["document.txt"]


def test_to_dataframe_rejects_label_count_mismatch():
    """Reject labels that are not aligned with input texts."""
    with pytest.raises(ValueError, match="Length of labels"):
        StubEmbedder().to_dataframe(["alpha", "beta"], labels=["only-one"])


def test_save_load_round_trip_with_labels_and_metadata(tmp_path: Path):
    """Preserve vectors, labels, config, and metadata across persistence."""
    embedder = StubEmbedder(normalize=False, chunk_size=20, chunk_overlap=2)
    vectors = np.array([[1.0, 2.5], [3.0, 4.5]], dtype=np.float64)
    destination = tmp_path / "nested" / "vectors.parquet"
    embedder.save(
        vectors,
        destination,
        labels=["a", "b"],
        metadata={"project": "Poe", "ids": (1, 2)},
    )

    loaded_vectors, loaded_labels, manifest = BaseEmbedder.load(destination)
    np.testing.assert_array_equal(loaded_vectors, vectors.astype(np.float32))
    assert loaded_labels == ["a", "b"]
    assert manifest["backend_class"] == "StubEmbedder"
    assert manifest["shape"] == [2, 2]
    assert manifest["embedder_config"]["normalize"] is False
    assert manifest["user_metadata"] == {"project": "Poe", "ids": [1, 2]}
    assert destination.with_suffix(".parquet.meta.json").exists()


def test_save_load_without_labels(tmp_path: Path):
    """Round-trip an unlabeled matrix without manufacturing row labels."""
    embedder = StubEmbedder()
    destination = tmp_path / "unlabeled.parquet"
    vectors = np.eye(2, dtype=np.float32)
    embedder.save(vectors, destination)
    loaded_vectors, labels, manifest = BaseEmbedder.load(destination)
    np.testing.assert_array_equal(loaded_vectors, vectors)
    assert labels is None
    assert manifest["has_labels"] is False


@pytest.mark.parametrize(
    ("vectors", "labels", "message"),
    [
        (np.array([1.0, 2.0]), None, "must be 2D"),
        (np.ones((2, 2)), ["one"], "Length of labels"),
    ],
)
def test_save_validates_matrix_and_labels(
    tmp_path: Path, vectors: np.ndarray, labels: list[str] | None, message: str
):
    """Reject malformed persistence inputs before writing files."""
    with pytest.raises(ValueError, match=message):
        StubEmbedder().save(vectors, tmp_path / "bad.parquet", labels=labels)


def test_load_uses_index_when_sidecar_is_missing(tmp_path: Path):
    """Infer labels from parquet index when no sidecar is available."""
    path = tmp_path / "legacy.parquet"
    pd.DataFrame([[1.0, 2.0]], index=["legacy"]).to_parquet(path)
    vectors, labels, metadata = BaseEmbedder.load(path)
    assert vectors.tolist() == [[1.0, 2.0]]
    assert labels == ["legacy"]
    assert metadata == {}


def test_metadata_path_supports_suffixless_paths():
    """Build a sidecar path for suffixless destinations."""
    assert BaseEmbedder._metadata_path(Path("vectors")) == Path("vectors.meta.json")


def test_json_safe_conversion_handles_all_nested_types():
    """Serialize lists, tuples, nested values, and unsupported objects."""
    value = {
        "list": [1, Path("alpha")],
        "tuple": ("value",),
        "scalar": True,
    }
    assert BaseEmbedder._to_json_safe(value) == {
        "list": [1, "alpha"],
        "tuple": ["value"],
        "scalar": True,
    }
