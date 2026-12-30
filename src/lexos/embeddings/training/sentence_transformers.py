"""sentence_transformers.py.

Sentence-transformers training entrypoints.

Last Updated: 12 December 2026
Last Tested: 12 December 2026
"""

from pydantic import Field

from .base import TrainingTaskType
from .transformers import (
    TransformersMLMTrainer,
    TransformersSequenceClassificationTrainer,
)


class SentenceTransformersSequenceClassificationTrainer(
    TransformersSequenceClassificationTrainer
):
    """Train sequence classification models from sentence-transformers checkpoints."""

    backend: str = Field(default="sentence_transformers")
    task: TrainingTaskType = Field(default="sequence_classification")
    model_id: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        min_length=1,
        description="Sentence-transformers checkpoint ID.",
    )


class SentenceTransformersMLMTrainer(TransformersMLMTrainer):
    """Train MLM/domain-adaptation from sentence-transformers checkpoints."""

    backend: str = Field(default="sentence_transformers")
    task: TrainingTaskType = Field(default="mlm")
    model_id: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        min_length=1,
        description="Sentence-transformers checkpoint ID.",
    )
