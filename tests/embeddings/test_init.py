"""test_init.py.

Coverage: 100%
Last Updated: 12 December 2026

Tests for embeddings backend factory aliases.
"""

import pytest

from lexos.embeddings import get_embedder
from lexos.embeddings.fastembed import FastEmbedder
from lexos.embeddings.ollama import OllamaEmbedder
from lexos.embeddings.sentence_transformers import SentenceTransformersEmbedder
from lexos.embeddings.spacy import SpacyEmbedder
from lexos.embeddings.transformers import TransformersEmbedder


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("spacy", SpacyEmbedder),
        ("fastembed", FastEmbedder),
        ("onnx", FastEmbedder),
        ("ollama", OllamaEmbedder),
        ("sentence_transformers", SentenceTransformersEmbedder),
        ("sentence-transformers", SentenceTransformersEmbedder),
        ("st", SentenceTransformersEmbedder),
        ("transformers", TransformersEmbedder),
        ("hf", TransformersEmbedder),
        ("huggingface", TransformersEmbedder),
    ],
)
def test_factory_routes_all_backend_aliases(monkeypatch, alias: str, expected):
    """Route each public backend alias to its concrete class."""
    monkeypatch.setattr(expected, "model_post_init", lambda self, context: None)
    embedder = get_embedder(alias)
    assert isinstance(embedder, expected)


def test_factory_rejects_unknown_backend():
    """Reject backend names outside the public Literal."""
    with pytest.raises(ValueError, match="validation error"):
        get_embedder("unknown")
