"""test_transformers.py.

Coverage: 100%
Last Updated: 12 December 2026

Tests for Transformers-based training workflows.
"""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from lexos.embeddings.training.transformers import (
    TransformersMLMTrainer,
    TransformersSequenceClassificationTrainer,
)


def test_read_authorship_corpus_uses_filename_labels(tmp_path):
    """Infer and encode author labels from corpus filenames."""
    (tmp_path / "EDGAR-work.txt").write_text("The raven", encoding="utf-8")
    (tmp_path / "MELVILLE-work.txt").write_text("Call me Ishmael", encoding="utf-8")
    (tmp_path / "EMPTY-work.txt").write_text("   \n", encoding="utf-8")
    dataset = TransformersSequenceClassificationTrainer._read_authorship_corpus(
        tmp_path
    )
    assert len(dataset) == 2
    assert dataset["text"] == ["The raven", "Call me Ishmael"]
    assert dataset.features["label"].names == ["EDGAR", "MELVILLE"]


def test_read_authorship_corpus_rejects_missing_files(tmp_path):
    """Raise a clear error for an empty authorship corpus directory."""
    with pytest.raises(FileNotFoundError, match="No .txt files"):
        TransformersSequenceClassificationTrainer._read_authorship_corpus(tmp_path)


def test_read_authorship_corpus_rejects_empty_content(tmp_path):
    """Raise a clear error when source files contain no usable authorship texts."""
    (tmp_path / "EDGAR-work.txt").write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="No non-empty labeled texts"):
        TransformersSequenceClassificationTrainer._read_authorship_corpus(tmp_path)


def test_read_authorship_corpus_skips_labels_with_no_author(tmp_path):
    """Skip filenames whose prefix before the separator is empty."""
    (tmp_path / "-anonymous.txt").write_text("Text", encoding="utf-8")
    with pytest.raises(ValueError, match="No non-empty labeled texts"):
        TransformersSequenceClassificationTrainer._read_authorship_corpus(tmp_path)


def test_read_mlm_corpus_flattens_nonempty_lines(tmp_path):
    """Flatten nonempty corpus lines into one MLM training example per line."""
    (tmp_path / "corpus.txt").write_text(
        "first line\n\n  second line  \n", encoding="utf-8"
    )
    dataset = TransformersMLMTrainer._read_mlm_corpus(tmp_path)
    assert dataset["text"] == ["first line", "second line"]


def test_read_mlm_corpus_rejects_empty_content(tmp_path):
    """Raise a clear error when corpus files contain no usable text."""
    (tmp_path / "corpus.txt").write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="No non-empty texts"):
        TransformersMLMTrainer._read_mlm_corpus(tmp_path)


def test_read_mlm_corpus_rejects_missing_files(tmp_path):
    """Raise a clear error for a directory without text files."""
    with pytest.raises(FileNotFoundError, match="No .txt files"):
        TransformersMLMTrainer._read_mlm_corpus(tmp_path)


class FakeTrainingArguments:
    """Minimal stand-in for Hugging Face TrainingArguments."""

    def __init__(
        self,
        output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        learning_rate=0.001,
        weight_decay=0.0,
        fp16=False,
        logging_steps=1,
        save_strategy="no",
        seed=42,
        **kwargs,
    ):
        """Store selected training settings."""
        self.output_dir = output_dir
        self.kwargs = kwargs


class FakeTokenizer:
    """Tokenizer stand-in with save and batch behavior."""

    @classmethod
    def from_pretrained(cls, model_id):
        """Create a tokenizer for a model id."""
        instance = cls()
        instance.model_id = model_id
        return instance

    def __call__(self, texts, **kwargs):
        """Return token-like lists and overflow mappings."""
        tokens = {
            "input_ids": [[index, index + 1] for index, _ in enumerate(texts)],
            "attention_mask": [[1, 1] for _ in texts],
            "special_tokens_mask": [[0, 0] for _ in texts],
        }
        if kwargs.get("return_overflowing_tokens"):
            tokens["overflow_to_sample_mapping"] = list(range(len(texts)))
        return tokens

    def save_pretrained(self, output_path):
        """Record tokenizer save path."""
        self.saved_path = output_path


class FakeModelLoader:
    """Auto-model loader stand-in."""

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        """Record model loader kwargs."""
        instance = cls()
        instance.model_id = model_id
        instance.kwargs = kwargs
        return instance


class FakeTrainer:
    """Trainer stand-in that executes the result-building workflow."""

    instances = []

    def __init__(self, **kwargs):
        """Record constructor inputs."""
        self.kwargs = kwargs
        self.saved_path = None
        compute_metrics = kwargs.get("compute_metrics")
        if compute_metrics:
            self.metrics = compute_metrics(
                (
                    np.array([[0.8, 0.2], [0.1, 0.9]]),
                    np.array([0, 1]),
                )
            )
        FakeTrainer.instances.append(self)

    def train(self):
        """Return deterministic training metrics."""
        return SimpleNamespace(metrics={"train_loss": 1.25, "ignored": "value"})

    def evaluate(self):
        """Return deterministic evaluation metrics."""
        return {"eval_loss": 0.5, "eval_accuracy": 0.75}

    def predict(self, dataset):
        """Return two correct and one incorrect predictions."""
        return SimpleNamespace(
            predictions=np.array([[0.8, 0.2], [0.1, 0.9], [0.7, 0.3]]),
            label_ids=np.array([0, 1, 1]),
        )

    def save_model(self, output_path):
        """Record model save path."""
        self.saved_path = output_path


class FakeCollator:
    """Collator stand-in that records initialization."""

    def __init__(self, **kwargs):
        """Store collator kwargs."""
        self.kwargs = kwargs


def _install_fake_training_transformers(monkeypatch):
    """Install training API stand-ins into the transformers module."""
    module = ModuleType("transformers")
    module.AutoTokenizer = FakeTokenizer
    module.AutoModelForSequenceClassification = FakeModelLoader
    module.AutoModelForMaskedLM = FakeModelLoader
    module.DataCollatorWithPadding = FakeCollator
    module.DataCollatorForLanguageModeling = FakeCollator
    module.TrainingArguments = FakeTrainingArguments
    module.Trainer = FakeTrainer
    module.PreTrainedTokenizerBase = FakeTokenizer
    monkeypatch.setitem(sys.modules, "transformers", module)
    FakeTrainer.instances.clear()


def test_sequence_classification_train_workflow(monkeypatch, tmp_path):
    """Execute and standardize a mocked classification training run."""
    _install_fake_training_transformers(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    trainer = TransformersSequenceClassificationTrainer(
        model_id="model-id",
        source_dir="unused",
        output_path=str(tmp_path / "model"),
        checkpoint_dir=str(tmp_path / "checkpoints"),
    )
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "old.bin").write_bytes(b"old")

    from datasets import Dataset

    dataset = Dataset.from_dict(
        {
            "text": ["a", "b", "c", "d", "e", "f"],
            "label": [0, 0, 0, 1, 1, 1],
        }
    )
    dataset = dataset.class_encode_column("label")
    dataset = dataset.rename_column("text", "original_text")
    dataset = dataset.rename_column("original_text", "text")
    dataset.features["label"].names
    original_split = dataset.train_test_split

    def fallback_split(**kwargs):
        """Exercise fallback path when stratified splitting is unavailable."""
        if kwargs.get("stratify_by_column"):
            raise ValueError("stratification unavailable")
        return original_split(**kwargs)

    monkeypatch.setattr(dataset, "train_test_split", fallback_split)
    monkeypatch.setattr(trainer, "_read_authorship_corpus", lambda path: dataset)

    result = trainer.train()
    assert result.task == "sequence_classification"
    assert result.metrics["eval_accuracy"] == 0.75
    assert result.metrics["eval_macro_f1"] == pytest.approx(2 / 3)
    assert result.metadata["evaluation_report"]["confusion_matrix"]
    assert FakeTrainer.instances[0].saved_path == str(tmp_path / "model")
    assert FakeTrainer.instances[0].metrics == {"accuracy": 1.0}
    assert not checkpoint_dir.exists()


def test_mlm_train_workflow(monkeypatch, tmp_path):
    """Execute and standardize a mocked MLM training run."""
    _install_fake_training_transformers(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "EDGAR-work.txt").write_text(
        "one two three four five\nsix seven eight nine ten", encoding="utf-8"
    )
    trainer = TransformersMLMTrainer(
        model_id="model-id",
        source_dir=str(corpus),
        output_path=str(tmp_path / "model"),
        checkpoint_dir=str(tmp_path / "checkpoints"),
        block_size=2,
        batch_size=2,
    )
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "old.bin").write_bytes(b"old")

    result = trainer.train()
    assert result.task == "mlm"
    assert result.metrics == {"train_loss": 1.25}
    assert result.metadata["block_size"] == 2
    assert result.metadata["train_rows"] == 2
    assert not checkpoint_dir.exists()


@pytest.mark.parametrize(
    "trainer_cls",
    [TransformersSequenceClassificationTrainer, TransformersMLMTrainer],
)
def test_training_kwargs_supports_legacy_warmup_steps(monkeypatch, trainer_cls):
    """Convert warmup ratio when an older TrainingArguments signature is used."""

    class LegacyTrainingArguments:
        """Legacy signature exposing only warmup_steps."""

        def __init__(self, output_dir, warmup_steps, **kwargs):
            """Record the legacy warmup argument."""
            self.output_dir = output_dir
            self.warmup_steps = warmup_steps

    module = ModuleType("transformers")
    module.TrainingArguments = LegacyTrainingArguments
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    trainer = trainer_cls(
        model_id="model-id",
        source_dir="sources",
        output_path="model/out",
        warmup_ratio=0.2,
        batch_size=2,
        num_train_epochs=2,
    )
    kwargs = trainer._build_training_kwargs(train_row_count=10)
    assert kwargs["warmup_steps"] == 2


def test_training_corpus_reports_missing_datasets(monkeypatch, tmp_path):
    """Raise actionable errors when datasets is unavailable."""
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(ImportError, match="Install with: pip install datasets"):
        TransformersSequenceClassificationTrainer._read_authorship_corpus(tmp_path)
    with pytest.raises(ImportError, match="Install with: pip install datasets"):
        TransformersMLMTrainer._read_mlm_corpus(tmp_path)


def test_train_reports_missing_transformers(monkeypatch):
    """Raise actionable errors before loading a training model."""
    monkeypatch.setitem(sys.modules, "transformers", None)
    trainer = TransformersSequenceClassificationTrainer(
        model_id="model-id",
        source_dir="sources",
        output_path="model/out",
    )
    with pytest.raises(ImportError, match="embeddings-hf"):
        trainer.train()

    mlm_trainer = TransformersMLMTrainer(
        model_id="model-id",
        source_dir="sources",
        output_path="model/out",
    )
    with pytest.raises(ImportError, match="embeddings-training"):
        mlm_trainer.train()
