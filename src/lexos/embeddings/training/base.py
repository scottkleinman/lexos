"""base.py.

Shared interfaces and models for embedding training workflows.

Last Updated: 12 December 2026
Last Tested: 12 December 2026
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TrainingTaskType = Literal["sequence_classification", "mlm"]


class TrainingResult(BaseModel):
    """Standardized result object returned by training workflows."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    backend: str = Field(..., description="Training backend used for this run.")
    task: TrainingTaskType = Field(
        ..., description="Task type completed by the training workflow."
    )
    model_id: str = Field(..., description="Base model ID used for fine-tuning.")
    output_path: str = Field(..., description="Directory containing saved model files.")
    checkpoint_dir: str | None = Field(
        default=None,
        description="Checkpoint directory used during training, if any.",
    )
    metrics: dict[str, float] = Field(
        default_factory=dict,
        description="Evaluation and runtime metrics for the training run.",
    )
    num_labels: int | None = Field(
        default=None,
        description="Number of labels for supervised classification tasks.",
    )
    label_names: list[str] = Field(
        default_factory=list,
        description="Resolved label names used during training.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional backend-specific metadata.",
    )


class BaseTrainer(BaseModel, ABC):
    """Abstract base class for embedding training backends."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    backend: str = Field(..., description="Backend identifier for this trainer.")
    task: TrainingTaskType = Field(
        default="sequence_classification",
        description="Training task for this trainer.",
    )
    model_id: str = Field(..., min_length=1, description="Base model identifier.")
    source_dir: str = Field(
        ..., min_length=1, description="Directory containing source .txt corpus files."
    )
    output_path: str = Field(
        ..., min_length=1, description="Directory where final model files are saved."
    )
    checkpoint_dir: str | None = Field(
        default=None,
        description="Optional checkpoint directory. Defaults to a backend-specific path.",
    )
    num_train_epochs: int = Field(default=3, gt=0)
    batch_size: int = Field(default=8, gt=0)
    learning_rate: float = Field(default=2e-5, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    warmup_ratio: float = Field(default=0.1, ge=0, le=1)
    test_size: float = Field(default=0.2, gt=0, lt=1)
    seed: int = Field(default=42)
    logging_steps: int = Field(default=50, gt=0)
    use_fp16: bool | None = Field(
        default=None,
        description="Force fp16 on/off. If None, backend auto-detects.",
    )

    @property
    def source_path(self) -> Path:
        """Return source directory as a resolved path object.

        Returns:
            Path: Resolved path object for the source directory.
        """
        return Path(self.source_dir)

    @property
    def output_dir(self) -> Path:
        """Return output directory as a resolved path object.

        Returns:
            Path: Resolved path object for the output directory.
        """
        return Path(self.output_path)

    @property
    def effective_checkpoint_dir(self) -> Path:
        """Return checkpoint directory, using backend default when unset.

        Returns:
            Path: Resolved path object for the checkpoint directory.
        """
        if self.checkpoint_dir:
            return Path(self.checkpoint_dir)
        return Path(f"./{self.backend}-training-checkpoints")

    @abstractmethod
    def train(self) -> TrainingResult:
        """Run training and return a standardized result object.

        Returns:
            TrainingResult: Standardized result object containing training outcomes.
        """
