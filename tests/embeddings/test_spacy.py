"""test_spacy.py.

Coverage: 100%
Last Updated: 12 December 2026

Tests for the spaCy embedding backend.
"""

import numpy as np
import pytest
import spacy

from lexos.embeddings.spacy import SpacyEmbedder


def test_spacy_reuses_loaded_language(monkeypatch):
    """Reuse an existing Language pipeline without loading it again."""
    nlp = spacy.blank("en")
    monkeypatch.setattr("lexos.embeddings.spacy.spacy.load", lambda model: None)
    embedder = SpacyEmbedder(model=nlp)
    assert embedder.nlp is nlp


def test_spacy_loads_named_model(monkeypatch):
    """Load a named spaCy model when a model string is provided."""
    nlp = spacy.blank("en")
    calls = []
    monkeypatch.setattr(
        "lexos.embeddings.spacy.spacy.load",
        lambda model: calls.append(model) or nlp,
    )
    embedder = SpacyEmbedder(model="example_md")
    assert embedder.nlp is nlp
    assert calls == ["example_md"]


def test_spacy_warns_when_vectors_are_missing():
    """Warn when a non-transformer model has no static vectors."""
    nlp = spacy.blank("en")
    with pytest.warns(UserWarning, match="no static word vectors"):
        SpacyEmbedder(model=nlp)


def test_spacy_computes_float32_document_vectors():
    """Return document vectors from the expected spaCy pipes in float32."""
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    embedder = SpacyEmbedder(model=nlp, normalize=False)
    vectors = embedder._compute_embeddings(["alpha", "beta"])
    assert vectors.shape == (2, 0)
    assert vectors.dtype == np.float32


def test_spacy_rejects_blank_model_name():
    """Reject whitespace-only spaCy model names."""
    with pytest.raises(ValueError, match="cannot be an empty string"):
        SpacyEmbedder(model=" ")
