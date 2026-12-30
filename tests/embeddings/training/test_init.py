"""test_init.py.

Coverage: 100%
Last Updated: 12 December 2026

Tests for training backend factory aliases.
"""

import pytest

from lexos.embeddings.training import (
    SentenceTransformersMLMTrainer,
    SentenceTransformersSequenceClassificationTrainer,
    TransformersMLMTrainer,
    TransformersSequenceClassificationTrainer,
    get_trainer,
)


def test_get_trainer_returns_transformers_trainer():
    """Return transformers trainer for transformers backend aliases."""
    trainer = get_trainer(
        backend="transformers",
        model_id="bert-base-uncased",
        source_dir="sources",
        output_path="model/out",
    )
    assert isinstance(trainer, TransformersSequenceClassificationTrainer)
    assert trainer.task == "sequence_classification"


def test_get_trainer_returns_transformers_mlm_trainer():
    """Return transformers MLM trainer when task is mlm."""
    trainer = get_trainer(
        backend="hf",
        task="mlm",
        model_id="bert-base-uncased",
        source_dir="sources",
        output_path="model/out",
    )
    assert isinstance(trainer, TransformersMLMTrainer)
    assert trainer.task == "mlm"


@pytest.mark.parametrize("alias", ["st", "sentence-transformers"])
def test_get_trainer_returns_sentence_transformers_trainer(alias: str):
    """Return sentence-transformers trainer for each supported alias."""
    trainer = get_trainer(
        backend=alias,
        source_dir="sources",
        output_path="model/out",
    )
    assert isinstance(trainer, SentenceTransformersSequenceClassificationTrainer)


def test_get_trainer_returns_sentence_transformers_mlm_trainer():
    """Return sentence-transformers MLM trainer when task is mlm."""
    trainer = get_trainer(
        backend="sentence_transformers",
        task="mlm",
        source_dir="sources",
        output_path="model/out",
    )
    assert isinstance(trainer, SentenceTransformersMLMTrainer)


@pytest.mark.parametrize("backend", ["fastembed", "onnx", "ollama", "spacy"])
def test_get_trainer_rejects_unsupported_backends(backend: str):
    """Raise explicit NotImplementedError for unsupported training backends."""
    with pytest.raises(NotImplementedError):
        get_trainer(
            backend=backend,
            model_id="bert-base-uncased",
            source_dir="sources",
            output_path="model/out",
        )
