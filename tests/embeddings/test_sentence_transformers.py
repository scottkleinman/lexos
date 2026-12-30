"""test_sentence_transformers.py.

Coverage: 100%
Last Updated: 12 December 2026

Tests for the SentenceTransformers embedding backend.
"""

import sys
from types import ModuleType

import numpy as np
import pytest

from lexos.embeddings.sentence_transformers import SentenceTransformersEmbedder


@pytest.mark.parametrize("prompt", [None, "passage: "])
def test_sentence_transformers_forwards_encode_options(monkeypatch, prompt):
    """Forward model and encoding options to SentenceTransformer."""
    initialized = []

    class SentenceTransformer:
        """Fake SentenceTransformers model."""

        def __init__(self, *args, **kwargs):
            """Record constructor arguments."""
            initialized.append((args, kwargs))

        def encode(self, texts, **kwargs):
            """Record encode arguments and return vectors."""
            self.encode_kwargs = kwargs
            return np.array([[1.0, 2.0], [3.0, 4.0]])

    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = SentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    embedder = SentenceTransformersEmbedder(
        model_name="model-id",
        batch_size=7,
        device="cpu",
        prompt=prompt,
        trust_remote_code=True,
        normalize=False,
    )
    vectors = embedder.embed(["a", "b"])
    assert initialized == [
        (("model-id",), {"device": "cpu", "trust_remote_code": True})
    ]
    assert embedder._model.encode_kwargs["batch_size"] == 7
    assert embedder._model.encode_kwargs["normalize_embeddings"] is False
    assert ("prompt" in embedder._model.encode_kwargs) is (prompt is not None)
    assert vectors.dtype == np.float32


def test_sentence_transformers_reports_missing_dependency(monkeypatch):
    """Raise an actionable error when SentenceTransformers is unavailable."""
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match=r"lexos\[embeddings-st\]"):
        SentenceTransformersEmbedder()
