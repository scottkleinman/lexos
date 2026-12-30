"""test_transformers.py.

Coverage: 100%
Last Updated: 12 December 2026

Tests for the Hugging Face Transformers embedding backend.
"""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from lexos.embeddings.transformers import TransformersEmbedder


class FakeBatch(dict):
    """Dictionary-like tokenizer batch with a mock device transfer."""

    def to(self, device):
        """Record and return a device-local batch."""
        self["device"] = device
        return self


class FakeTokenizer:
    """Tokenizer stub for TransformersEmbedder tests."""

    model_max_length = 77

    @classmethod
    def from_pretrained(cls, model_name):
        """Return a tokenizer while validating the model id."""
        assert model_name
        return cls()

    def __call__(self, texts, **kwargs):
        """Return deterministic token ids and attention masks."""
        self.kwargs = kwargs
        return FakeBatch(
            input_ids=torch.tensor(
                [[index + 1, index + 2] for index in range(len(texts))]
            ),
            attention_mask=torch.tensor(
                [[1, 1 if index else 0] for index in range(len(texts))]
            ),
        )


class FakeTransformersModel:
    """Transformer stub with deterministic hidden states."""

    @classmethod
    def from_pretrained(cls, model_name):
        """Return a new fake model."""
        assert model_name
        return cls()

    def to(self, device):
        """Record device placement."""
        self.device = device
        return self

    def eval(self):
        """Mark the fake model as evaluation-ready."""
        self.eval_called = True

    def __call__(self, **batch):
        """Return two-token hidden states from input ids."""
        values = batch["input_ids"].unsqueeze(-1).float()
        hidden = torch.cat((values, values + 10), dim=-1)
        return SimpleNamespace(last_hidden_state=hidden)


def _install_fake_transformers(monkeypatch) -> ModuleType:
    """Install fake AutoTokenizer and AutoModel classes."""
    module = ModuleType("transformers")
    module.AutoTokenizer = FakeTokenizer
    module.AutoModel = FakeTransformersModel
    monkeypatch.setitem(sys.modules, "transformers", module)
    return module


def test_transformers_device_autodetection_and_max_length(monkeypatch):
    """Auto-select CPU and tokenizer max length by default."""
    _install_fake_transformers(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    embedder = TransformersEmbedder(model_name="model-id")
    assert embedder._resolved_device == "cpu"
    assert embedder._resolved_max_length == 77
    assert embedder._model.eval_called


@pytest.mark.parametrize(
    ("pooling", "expected"),
    [
        ("mean", [[1.0, 11.0]]),
        ("cls", [[1.0, 11.0]]),
    ],
)
def test_transformers_pooling_modes(monkeypatch, pooling, expected):
    """Compute expected mean and CLS pooling values."""
    _install_fake_transformers(monkeypatch)
    embedder = TransformersEmbedder(
        model_name="model-id",
        pooling=pooling,
        batch_size=1,
        max_length=12,
        device="cpu",
        normalize=False,
    )
    vectors = embedder.embed(["alpha"])
    np.testing.assert_allclose(vectors, expected)
    assert embedder._tokenizer.kwargs["max_length"] == 12


def test_transformers_batches_inputs(monkeypatch):
    """Split long corpora into configured inference batches."""
    _install_fake_transformers(monkeypatch)
    tokenizer_calls = []
    embedder = TransformersEmbedder(
        model_name="model-id", batch_size=2, device="cpu", normalize=False
    )
    original = FakeTokenizer.__call__

    def tracking_call(tokenizer, texts, **kwargs):
        """Track tokenizer batch sizes."""
        tokenizer_calls.append(list(texts))
        return original(tokenizer, texts, **kwargs)

    monkeypatch.setattr(FakeTokenizer, "__call__", tracking_call)
    vectors = embedder.embed(["a", "b", "c"])
    assert tokenizer_calls == [["a", "b"], ["c"]]
    assert vectors.shape == (3, 2)


@pytest.mark.parametrize(
    ("cuda_available", "mps_available", "expected"),
    [(True, False, "cuda"), (False, True, "mps")],
)
def test_transformers_accelerator_autodetection(
    monkeypatch, cuda_available, mps_available, expected
):
    """Prefer CUDA, then MPS, when an accelerator is available."""
    _install_fake_transformers(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps_available)
    embedder = TransformersEmbedder(model_name="model-id")
    assert embedder._resolved_device == expected


def test_transformers_reports_missing_dependencies(monkeypatch):
    """Raise an actionable error when Transformers is unavailable."""
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match=r"lexos\[embeddings-hf\]"):
        TransformersEmbedder()
