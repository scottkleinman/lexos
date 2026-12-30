"""test_fastembed.py.

Coverage: 100%
Last Updated: 12 December 2026
"""

import sys
from types import ModuleType

import numpy as np
import pytest

from lexos.embeddings.fastembed import FastEmbedder


def test_fastembed_initialization_and_compute(monkeypatch):
    """Forward optional runtime settings and stack generator output."""
    created = []

    class TextEmbedding:
        """Fake FastEmbed runtime for adapter tests."""

        def __init__(self, **kwargs):
            """Record runtime kwargs."""
            created.append(kwargs)

        def embed(self, texts, batch_size):
            """Yield deterministic vectors."""
            assert batch_size == 2
            yield from [
                np.array([len(text), index], dtype=np.float64)
                for index, text in enumerate(texts)
            ]

    module = ModuleType("fastembed")
    module.TextEmbedding = TextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", module)

    embedder = FastEmbedder(
        model_name="model-id",
        max_length=128,
        batch_size=2,
        threads=3,
        cache_dir="cache",
        providers=["CPUExecutionProvider"],
        normalize=False,
    )
    vectors = embedder.embed(["a", "bb"])
    assert created == [
        {
            "model_name": "model-id",
            "max_length": 128,
            "threads": 3,
            "cache_dir": "cache",
            "providers": ["CPUExecutionProvider"],
        }
    ]
    np.testing.assert_array_equal(vectors, np.array([[1, 0], [2, 1]], dtype=np.float32))


def test_fastembed_reports_missing_optional_dependency(monkeypatch):
    """Raise an actionable error when FastEmbed is unavailable."""
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(ImportError, match=r"lexos\[embeddings-onnx\]"):
        FastEmbedder()
