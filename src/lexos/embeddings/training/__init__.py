"""__init__.py.

Last Updated: 12 December 2026
Last Tested: 12 December 2026

Training interfaces for Lexos embeddings backends.
"""

from typing import Any, Literal

from pydantic import validate_call

from .base import BaseTrainer, TrainingResult, TrainingTaskType
from .evaluation import (
    build_classification_report,
    build_confusion_matrix,
    build_per_label_metrics,
    confusion_matrix_to_dataframe,
    per_label_metrics_to_dataframe,
)
from .sentence_transformers import (
    SentenceTransformersMLMTrainer,
    SentenceTransformersSequenceClassificationTrainer,
)
from .transformers import (
    TransformersMLMTrainer,
    TransformersSequenceClassificationTrainer,
)

__all__ = [
    "BaseTrainer",
    "TrainingResult",
    "TrainingTaskType",
    "build_confusion_matrix",
    "build_per_label_metrics",
    "build_classification_report",
    "confusion_matrix_to_dataframe",
    "per_label_metrics_to_dataframe",
    "TransformersSequenceClassificationTrainer",
    "TransformersMLMTrainer",
    "SentenceTransformersSequenceClassificationTrainer",
    "SentenceTransformersMLMTrainer",
    "get_trainer",
]

TrainingBackendType = Literal[
    "spacy",
    "transformers",
    "hf",
    "huggingface",
    "sentence_transformers",
    "sentence-transformers",
    "st",
    "fastembed",
    "onnx",
    "ollama",
]


@validate_call
def get_trainer(
    backend: TrainingBackendType = "transformers",
    task: TrainingTaskType = "sequence_classification",
    **kwargs: Any,
) -> BaseTrainer:
    """Instantiate a validated trainer for supported embedding backends."""
    if backend in {"transformers", "hf", "huggingface"}:
        if task == "sequence_classification":
            return TransformersSequenceClassificationTrainer(task=task, **kwargs)
        return TransformersMLMTrainer(task=task, **kwargs)

    if backend in {"sentence_transformers", "sentence-transformers", "st"}:
        if task == "sequence_classification":
            return SentenceTransformersSequenceClassificationTrainer(
                task=task, **kwargs
            )
        return SentenceTransformersMLMTrainer(task=task, **kwargs)

    if backend in {"fastembed", "onnx"}:
        raise NotImplementedError(
            "Training is not supported for 'fastembed/onnx' backends. "
            "FastEmbed is an inference-focused ONNX runtime."
        )

    if backend == "ollama":
        raise NotImplementedError(
            "Training is not supported for 'ollama' backend. "
            "Ollama integration is inference-only in Lexos."
        )

    raise NotImplementedError(
        "Training is not supported for 'spacy' backend in v1. "
        "Use 'transformers' or 'sentence_transformers' for sequence classification."
    )
