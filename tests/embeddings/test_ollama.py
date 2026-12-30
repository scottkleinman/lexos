"""test_ollama.py.

Coverage: 100%
Last Updated: 12 December 2026

Tests for the Ollama embedding backend.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from lexos.embeddings.ollama import OllamaEmbedder


def test_ollama_batches_requests_and_forwards_options(monkeypatch):
    """Send bounded Ollama batches with keep-alive and runtime options."""
    requests = []

    class Client:
        """Fake Ollama HTTP client."""

        def __init__(self, host):
            """Record the server host."""
            self.host = host

        def embed(self, **kwargs):
            """Record request kwargs and return matching vectors."""
            requests.append(kwargs)
            return SimpleNamespace(
                embeddings=[
                    [index, len(text)]
                    for index, text in enumerate(kwargs["input"], start=1)
                ]
            )

    module = ModuleType("ollama")
    module.Client = Client
    monkeypatch.setitem(sys.modules, "ollama", module)

    embedder = OllamaEmbedder(
        model="nomic",
        host="http://example.test",
        batch_size=2,
        truncate=False,
        keep_alive="5m",
        options={"num_ctx": 4096},
        normalize=False,
    )
    vectors = embedder.embed(["a", "bb", "ccc"])
    assert embedder._client.host == "http://example.test"
    assert requests[0] == {
        "model": "nomic",
        "input": ["a", "bb"],
        "truncate": False,
        "keep_alive": "5m",
        "options": {"num_ctx": 4096},
    }
    assert requests[1]["input"] == ["ccc"]
    assert vectors.shape == (3, 2)


def test_ollama_reports_missing_optional_dependency(monkeypatch):
    """Raise an actionable error when the Ollama client is unavailable."""
    monkeypatch.setitem(sys.modules, "ollama", None)
    with pytest.raises(ImportError, match=r"lexos\[embeddings-ollama\]"):
        OllamaEmbedder()
