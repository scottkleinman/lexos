"""test_sentence_transformers.py.

Coverage: 100%
Last Updated: 12 December 2026

Tests for SentenceTransformers training classes.
"""

from lexos.embeddings.training.sentence_transformers import (
    SentenceTransformersMLMTrainer,
    SentenceTransformersSequenceClassificationTrainer,
)


def test_classification_trainer_defaults():
    """Use sentence-transformers defaults for classification training."""
    trainer = SentenceTransformersSequenceClassificationTrainer(
        source_dir="sources",
        output_path="model/out",
    )
    assert trainer.backend == "sentence_transformers"
    assert trainer.task == "sequence_classification"
    assert trainer.model_id == "sentence-transformers/all-MiniLM-L6-v2"


def test_mlm_trainer_defaults():
    """Use sentence-transformers defaults for MLM training."""
    trainer = SentenceTransformersMLMTrainer(
        source_dir="sources",
        output_path="model/out",
    )
    assert trainer.backend == "sentence_transformers"
    assert trainer.task == "mlm"
    assert trainer.model_id == "sentence-transformers/all-MiniLM-L6-v2"
