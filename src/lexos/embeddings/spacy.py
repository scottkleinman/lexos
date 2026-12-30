"""spacy.py.

spaCy embedding backend for Lexos.

Pydantic's `model_post_init` handles loading the spaCy model when a string name is passed and emits a warning if static word vectors are missing.

Last Updated: 12 December 2026
Last Tested: 12 December 2026
"""

import warnings
from typing import Any

import numpy as np
import spacy
from pydantic import Field, PrivateAttr, field_validator
from spacy.language import Language

from .base import BaseEmbedder


class SpacyEmbedder(BaseEmbedder):
    """Document embedder using spaCy's built-in `doc.vector` representation.

    Attributes:
        model: Either a spaCy model name (e.g., `"en_core_web_md"`) or an
            already-loaded `spacy.language.Language` pipeline.
        batch_size: Number of texts to process per batch in `nlp.pipe`.
        normalize: Whether to L2-normalize output vectors to unit length.
    """

    model: str | Language = Field(
        default="en_core_web_md",
        description="A spaCy model name or an initialized Language instance.",
    )
    batch_size: int = Field(
        default=32,
        gt=0,
        description="Batch size passed to `nlp.pipe`.",
    )
    _nlp: Language = PrivateAttr()

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str | Language) -> str | Language:
        """Ensure model string is non-empty if not a Language instance."""
        if isinstance(value, str) and not value.strip():
            raise ValueError("spaCy model name cannot be an empty string.")
        return value

    def model_post_init(self, __context: Any) -> None:
        """Load the spaCy pipeline and verify vector availability."""
        if isinstance(self.model, Language):
            self._nlp = self.model
        else:
            self._nlp = spacy.load(self.model)

        if (
            not self._nlp.vocab.vectors_length
            and "transformer" not in self._nlp.pipe_names
        ):
            warnings.warn(
                f"Model '{self._nlp.meta.get('name', 'unknown')}' has no static word "
                "vectors (common in '_sm' models). Resulting vectors rely solely on "
                "context-sensitive tensors and may be lower quality. Consider using "
                "'_md', '_lg', or '_trf'.",
                UserWarning,
                stacklevel=2,
            )

    @property
    def nlp(self) -> Language:
        """Return the underlying spaCy `Language` pipeline."""
        return self._nlp

    def _compute_embeddings(self, texts: list[str]) -> np.ndarray:
        """Compute document vectors via `nlp.pipe` with unused components disabled.

        Args:
            texts: A non-empty list of strings to embed.

        Returns:
            A 2D NumPy array of shape `(n_texts, n_dims)` with dtype `float32`.
        """
        keep_pipes = [
            p for p in ("tok2vec", "transformer") if p in self._nlp.pipe_names
        ]
        other_pipes = [p for p in self._nlp.pipe_names if p not in keep_pipes]

        with self._nlp.select_pipes(disable=other_pipes):
            docs = self._nlp.pipe(texts, batch_size=self.batch_size)
            vectors = np.vstack([doc.vector for doc in docs])

        return vectors.astype(np.float32)
