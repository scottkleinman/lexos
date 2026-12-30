"""transformers.py.

Sentence-transformers training entrypoints.

Last Updated: 12 December 2026
Last Tested: 12 December 2026
"""

import inspect
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from pydantic import Field

from .base import BaseTrainer, TrainingResult, TrainingTaskType
from .evaluation import build_classification_report


class TransformersSequenceClassificationTrainer(BaseTrainer):
    """Train a Hugging Face sequence classifier for authorship prediction."""

    backend: str = Field(default="transformers")
    task: TrainingTaskType = Field(default="sequence_classification")
    block_size: int = Field(default=256, gt=0)

    @staticmethod
    def _read_authorship_corpus(corpus_dir: Path):
        """Build a labeled authorship dataset from `.txt` files.

        Args:
            corpus_dir (Path): The directory containing `.txt` files for authorship dataset construction.
        """
        try:
            from datasets import Dataset
        except ImportError as exc:
            raise ImportError(
                "Transformers training requires `datasets`. "
                "Install with: pip install datasets accelerate"
            ) from exc

        text_paths = sorted(corpus_dir.rglob("*.txt"))
        if not text_paths:
            raise FileNotFoundError(f"No .txt files found in {corpus_dir}")

        texts: list[str] = []
        labels: list[str] = []
        for path in text_paths:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if not text:
                continue
            author = path.stem.split("-", 1)[0].strip().upper()
            if not author:
                continue
            texts.append(text)
            labels.append(author)

        if not texts:
            raise ValueError(f"No non-empty labeled texts found in {corpus_dir}")

        dataset = Dataset.from_dict({"text": texts, "label": labels})
        return dataset.class_encode_column("label")

    def _build_training_kwargs(self, train_row_count: int) -> dict:
        """Resolve training kwargs supported by the installed Transformers version.

        Args:
            train_row_count (int): The number of rows in the training dataset.

        Returns:
            dict: A dictionary of training keyword arguments compatible with the installed Transformers version.
        """
        from transformers import TrainingArguments

        use_cuda = torch.cuda.is_available()
        fp16 = use_cuda if self.use_fp16 is None else self.use_fp16
        desired_args = {
            "output_dir": str(self.effective_checkpoint_dir),
            "num_train_epochs": self.num_train_epochs,
            "per_device_train_batch_size": self.batch_size,
            "per_device_eval_batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "warmup_ratio": self.warmup_ratio,
            "fp16": fp16,
            "dataloader_pin_memory": use_cuda,
            "save_strategy": "epoch",
            "eval_strategy": "epoch",
            "logging_steps": self.logging_steps,
            "load_best_model_at_end": True,
            "metric_for_best_model": "accuracy",
            "greater_is_better": True,
            "report_to": "none",
            "seed": self.seed,
        }
        supported_params = set(inspect.signature(TrainingArguments.__init__).parameters)
        training_kwargs = {
            k: v for k, v in desired_args.items() if k in supported_params
        }

        if (
            "warmup_ratio" not in supported_params
            and "warmup_steps" in supported_params
        ):
            steps_per_epoch = max(1, math.ceil(train_row_count / self.batch_size))
            total_steps = max(1, int(steps_per_epoch * self.num_train_epochs))
            training_kwargs["warmup_steps"] = int(total_steps * self.warmup_ratio)

        return training_kwargs

    def train(self) -> TrainingResult:
        """Train a sequence classification model and save the resulting checkpoint."""
        try:
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
                DataCollatorWithPadding,
                Trainer,
                TrainingArguments,
            )
        except ImportError as exc:
            raise ImportError(
                "Transformers training requires `transformers` and `torch`. "
                "Install with: pip install 'lexos[embeddings-hf]'"
            ) from exc

        dataset = self._read_authorship_corpus(self.source_path)
        label_names = dataset.features["label"].names

        try:
            split_datasets = dataset.train_test_split(
                test_size=self.test_size,
                seed=self.seed,
                stratify_by_column="label",
            )
        except ValueError:
            split_datasets = dataset.train_test_split(
                test_size=self.test_size,
                seed=self.seed,
            )

        tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        def tokenize_function(examples):
            tokenized = tokenizer(
                examples["text"],
                truncation=True,
                max_length=self.block_size,
                return_overflowing_tokens=True,
            )
            overflow_map = tokenized.pop("overflow_to_sample_mapping")
            tokenized["label"] = [examples["label"][i] for i in overflow_map]
            return tokenized

        tokenized_datasets = split_datasets.map(
            tokenize_function,
            batched=True,
            remove_columns=["text"],
        )

        id2label = {idx: label for idx, label in enumerate(label_names)}
        label2id = {label: idx for idx, label in id2label.items()}
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_id,
            num_labels=len(label_names),
            id2label=id2label,
            label2id=label2id,
        )

        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            predictions = np.argmax(logits, axis=-1)
            accuracy = float((predictions == labels).mean())
            return {"accuracy": accuracy}

        checkpoint_dir = self.effective_checkpoint_dir
        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir)

        training_kwargs = self._build_training_kwargs(len(tokenized_datasets["train"]))
        training_args = TrainingArguments(**training_kwargs)

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_datasets["train"],
            eval_dataset=tokenized_datasets["test"],
            data_collator=data_collator,
            compute_metrics=compute_metrics,
        )
        trainer.train()
        eval_metrics = trainer.evaluate()
        prediction_output = trainer.predict(tokenized_datasets["test"])
        predicted_ids = np.argmax(prediction_output.predictions, axis=-1).tolist()
        true_ids = prediction_output.label_ids.tolist()
        report = build_classification_report(
            y_true=true_ids,
            y_pred=predicted_ids,
            label_names=[str(label) for label in label_names],
        )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(self.output_dir))
        tokenizer.save_pretrained(str(self.output_dir))

        scalar_metrics = {k: float(v) for k, v in eval_metrics.items()}
        scalar_metrics["eval_macro_f1"] = float(report["summary"]["macro_f1"])
        scalar_metrics["eval_weighted_f1"] = float(report["summary"]["weighted_f1"])
        scalar_metrics["eval_macro_precision"] = float(
            report["summary"]["macro_precision"]
        )
        scalar_metrics["eval_macro_recall"] = float(report["summary"]["macro_recall"])

        return TrainingResult(
            backend=self.backend,
            task="sequence_classification",
            model_id=self.model_id,
            output_path=str(self.output_dir),
            checkpoint_dir=str(checkpoint_dir),
            metrics=scalar_metrics,
            num_labels=len(label_names),
            label_names=[str(label) for label in label_names],
            metadata={
                "source_dir": str(self.source_path),
                "block_size": self.block_size,
                "test_size": self.test_size,
                "evaluation_report": report,
            },
        )


class TransformersMLMTrainer(BaseTrainer):
    """Train a masked language model for domain adaptation."""

    backend: str = Field(default="transformers")
    task: TrainingTaskType = Field(default="mlm")
    block_size: int = Field(default=256, gt=0)
    mlm_probability: float = Field(default=0.15, gt=0, lt=1)

    @staticmethod
    def _read_mlm_corpus(corpus_dir: Path):
        """Build a text-only dataset from `.txt` files.

        Args:
            corpus_dir (Path): The directory containing `.txt` files for the masked language model corpus.
        """
        try:
            from datasets import Dataset
        except ImportError as exc:
            raise ImportError(
                "Transformers training requires `datasets`. "
                "Install with: pip install datasets accelerate"
            ) from exc

        text_paths = sorted(corpus_dir.rglob("*.txt"))
        if not text_paths:
            raise FileNotFoundError(f"No .txt files found in {corpus_dir}")

        texts: list[str] = []
        for path in text_paths:
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                cleaned = line.strip()
                if cleaned:
                    texts.append(cleaned)

        if not texts:
            raise ValueError(f"No non-empty texts found in {corpus_dir}")

        return Dataset.from_dict({"text": texts})

    def _build_training_kwargs(self, train_row_count: int) -> dict:
        """Resolve training kwargs supported by the installed Transformers version.

        Args:
            train_row_count (int): The number of rows in the training dataset.

        Returns:
            dict: A dictionary of training keyword arguments compatible with the installed Transformers version.
        """
        from transformers import TrainingArguments

        use_cuda = torch.cuda.is_available()
        fp16 = use_cuda if self.use_fp16 is None else self.use_fp16
        desired_args = {
            "output_dir": str(self.effective_checkpoint_dir),
            "num_train_epochs": self.num_train_epochs,
            "per_device_train_batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "warmup_ratio": self.warmup_ratio,
            "fp16": fp16,
            "dataloader_pin_memory": use_cuda,
            "save_strategy": "epoch",
            "logging_steps": self.logging_steps,
            "report_to": "none",
            "seed": self.seed,
        }
        supported_params = set(inspect.signature(TrainingArguments.__init__).parameters)
        training_kwargs = {
            k: v for k, v in desired_args.items() if k in supported_params
        }
        if (
            "warmup_ratio" not in supported_params
            and "warmup_steps" in supported_params
        ):
            steps_per_epoch = max(1, math.ceil(train_row_count / self.batch_size))
            total_steps = max(1, int(steps_per_epoch * self.num_train_epochs))
            training_kwargs["warmup_steps"] = int(total_steps * self.warmup_ratio)
        return training_kwargs

    def train(self) -> TrainingResult:
        """Train an MLM model and save adapted checkpoints."""
        try:
            from transformers import (
                AutoModelForMaskedLM,
                AutoTokenizer,
                DataCollatorForLanguageModeling,
                Trainer,
                TrainingArguments,
            )
        except ImportError as exc:
            raise ImportError(
                "Transformers MLM training requires `transformers` and `torch`. "
                "Install with: pip install 'lexos[embeddings-hf,embeddings-training]'"
            ) from exc

        raw_dataset = self._read_mlm_corpus(self.source_path)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        def tokenize_function(examples):
            return tokenizer(examples["text"], return_special_tokens_mask=True)

        tokenized_dataset = raw_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=["text"],
        )

        def group_texts(examples):
            """Group tokenized texts into blocks of `self.block_size`.

            Args:
                examples (dict): A dictionary of tokenized examples.

            Returns:
                dict: A dictionary of grouped tokenized examples.
            """
            concatenated = {k: sum(examples[k], []) for k in examples.keys()}
            total_length = len(concatenated[list(examples.keys())[0]])
            total_length = (total_length // self.block_size) * self.block_size
            return {
                k: [
                    t[i : i + self.block_size]
                    for i in range(0, total_length, self.block_size)
                ]
                for k, t in concatenated.items()
            }

        lm_dataset = tokenized_dataset.map(group_texts, batched=True)

        model = AutoModelForMaskedLM.from_pretrained(self.model_id)
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=self.mlm_probability,
        )

        checkpoint_dir = self.effective_checkpoint_dir
        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir)

        training_kwargs = self._build_training_kwargs(len(lm_dataset))
        training_args = TrainingArguments(**training_kwargs)

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=lm_dataset,
            data_collator=data_collator,
        )
        train_output = trainer.train()

        self.output_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(self.output_dir))
        tokenizer.save_pretrained(str(self.output_dir))

        train_metrics = {
            k: float(v)
            for k, v in train_output.metrics.items()
            if isinstance(v, (int, float))
        }
        return TrainingResult(
            backend=self.backend,
            task="mlm",
            model_id=self.model_id,
            output_path=str(self.output_dir),
            checkpoint_dir=str(checkpoint_dir),
            metrics=train_metrics,
            metadata={
                "source_dir": str(self.source_path),
                "block_size": self.block_size,
                "mlm_probability": self.mlm_probability,
                "train_rows": int(len(lm_dataset)),
            },
        )
