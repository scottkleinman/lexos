"""test_base.py.

Coverage: 100%
Last Updated: 12 December 2026

Tests for shared training configuration and result models.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from lexos.embeddings.training import TrainingResult
from lexos.embeddings.training.transformers import (
    TransformersMLMTrainer,
    TransformersSequenceClassificationTrainer,
)


def test_training_result_standardized_contract():
    """Validate standardized training result object shape."""
    result = TrainingResult(
        backend="transformers",
        task="sequence_classification",
        model_id="bert-base-uncased",
        output_path="model/out",
        checkpoint_dir="checkpoints",
        metrics={"eval_accuracy": 0.9},
        num_labels=2,
        label_names=["A", "B"],
        metadata={"source_dir": "sources"},
    )
    assert result.metrics["eval_accuracy"] == pytest.approx(0.9)
    assert result.label_names == ["A", "B"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_train_epochs", 0),
        ("batch_size", 0),
        ("learning_rate", 0),
        ("weight_decay", -0.1),
        ("warmup_ratio", 1.1),
        ("test_size", 1),
    ],
)
def test_transformers_trainer_validates_common_config(field: str, value):
    """Reject invalid common training configuration values."""
    kwargs = {
        "model_id": "bert-base-uncased",
        "source_dir": "sources",
        "output_path": "model/out",
        field: value,
    }
    with pytest.raises(ValidationError):
        TransformersSequenceClassificationTrainer(**kwargs)


def test_trainer_resolves_default_and_custom_paths():
    """Resolve source, output, and checkpoint path properties."""
    trainer = TransformersSequenceClassificationTrainer(
        model_id="bert-base-uncased",
        source_dir="sources",
        output_path="model/out",
        checkpoint_dir="custom/checkpoints",
    )
    assert trainer.source_path == Path("sources")
    assert trainer.output_dir == Path("model/out")
    assert trainer.effective_checkpoint_dir == Path("custom/checkpoints")


def test_trainer_resolves_default_checkpoint_path():
    """Use backend-specific checkpoint path when none is provided."""
    trainer = TransformersSequenceClassificationTrainer(
        model_id="bert-base-uncased",
        source_dir="sources",
        output_path="model/out",
    )
    assert trainer.effective_checkpoint_dir == Path("transformers-training-checkpoints")


def test_mlm_probability_validation():
    """Reject invalid masked-language-model probabilities."""
    with pytest.raises(ValidationError):
        TransformersMLMTrainer(
            model_id="bert-base-uncased",
            source_dir="sources",
            output_path="model/out",
            mlm_probability=1.0,
        )
