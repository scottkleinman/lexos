"""base.py.

Base classes and shared interfaces for Lexos embedding backends.

Uses Pydantic BaseModel (with `arbitrary_types_allowed=True` so instantiated models like `spacy.Language` or `torch.nn.Module` can be stored cleanly) to give you automatic type validation on initialization and method calls via `@validate_call`.

Last Updated: 12 December 2026
Last Tested: 12 December 2026
"""

import json
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator, validate_call

LongDocStrategy = Literal["truncate", "mean_pool_chunks", "expand"]


class BaseEmbedder(BaseModel, ABC):
    """Abstract base class for all Lexos embedding backends.

    Subclasses must implement `_compute_embeddings` to return a 2D NumPy array
    of shape `(n_texts, n_dims)`.

    Attributes:
        normalize: Whether to L2-normalize output vectors to unit length.
        long_doc_strategy: Strategy for handling documents that exceed
            `chunk_size` words:
            - `"truncate"`: Pass texts directly to the backend without chunking.
            - `"mean_pool_chunks"`: Split long texts into overlapping chunks,
              embed each chunk, and average them into one vector per document.
            - `"expand"`: Split long texts into overlapping chunks and return
              each chunk as a separate row.
        chunk_size: Maximum number of whitespace-delimited words per chunk when
            `long_doc_strategy` is `"mean_pool_chunks"` or `"expand"`.
        chunk_overlap: Number of overlapping words between consecutive chunks.
            Must be strictly less than `chunk_size`.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    normalize: bool = Field(
        default=True,
        description="Whether to L2-normalize output vectors to unit length.",
    )
    long_doc_strategy: LongDocStrategy = Field(
        default="truncate",
        description="How to handle documents longer than `chunk_size` words.",
    )
    chunk_size: int = Field(
        default=350,
        gt=0,
        description="Target number of words per chunk (approx. 450-500 subword tokens).",
    )
    chunk_overlap: int = Field(
        default=50,
        ge=0,
        description="Number of overlapping words between adjacent chunks.",
    )

    @model_validator(mode="after")
    def _validate_chunk_params(self) -> "BaseEmbedder":
        """Ensure `chunk_overlap` is strictly smaller than `chunk_size`."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})."
            )
        return self

    @abstractmethod
    def _compute_embeddings(self, texts: list[str]) -> np.ndarray:
        """Compute raw embedding vectors for a sequence of texts.

        Args:
            texts: A non-empty list of strings to embed.

        Returns:
            A 2D NumPy array of shape `(n_texts, n_dims)` with dtype `float32`.
        """

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        """L2-normalize rows of a 2D array safely (zero rows remain zero).

        Args:
            vectors: A 2D NumPy array of shape `(n_rows, n_dims)`.

        Returns:
            A 2D NumPy array with unit-norm rows.
        """
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)

    def _chunk_text(self, text: str) -> list[str]:
        """Split a single text into overlapping word-level chunks.

        Args:
            text: Input document string.

        Returns:
            A list of chunk strings. If the text has `<= chunk_size` words (or
            is empty/whitespace), returns `[text]`.
        """
        words = text.split()
        if len(words) <= self.chunk_size:
            return [text]

        step = self.chunk_size - self.chunk_overlap
        chunks: list[str] = []
        for start in range(0, len(words), step):
            chunk_words = words[start : start + self.chunk_size]
            chunks.append(" ".join(chunk_words))
            if start + self.chunk_size >= len(words):
                break
        return chunks

    def _prepare_chunks(
        self, texts: list[str], labels: list[str] | None = None
    ) -> tuple[list[str], list[tuple[int, int]], list[str]]:
        """Chunk a list of documents and track index spans and chunk labels.

        Args:
            texts: List of input document strings.
            labels: Optional document labels corresponding to `texts`.

        Returns:
            A 3-tuple of:
                - `flat_chunks`: Flattened list of all chunk strings.
                - `doc_spans`: List of `(start_idx, end_idx)` slices into
                  `flat_chunks` for each original document.
                - `expanded_labels`: Per-chunk labels formatted as
                  `"{doc_label}_chunk_{k}"` when a document splits into multiple
                  chunks, or `"{doc_label}"` if it fits in one chunk.
        """
        base_labels = (
            labels if labels is not None else [f"doc_{i}" for i in range(len(texts))]
        )
        flat_chunks: list[str] = []
        doc_spans: list[tuple[int, int]] = []
        expanded_labels: list[str] = []

        for doc_label, text in zip(base_labels, texts):
            chunks = self._chunk_text(text)
            start = len(flat_chunks)
            flat_chunks.extend(chunks)
            end = len(flat_chunks)
            doc_spans.append((start, end))

            if len(chunks) == 1:
                expanded_labels.append(doc_label)
            else:
                expanded_labels.extend(
                    f"{doc_label}_chunk_{k}" for k in range(len(chunks))
                )

        return flat_chunks, doc_spans, expanded_labels

    @validate_call
    def embed(self, texts: list[str]) -> np.ndarray:
        """Compute document- or chunk-level embeddings for a list of texts.

        Args:
            texts: A list of document or chunk strings to embed.

        Returns:
            A 2D NumPy array of shape `(n_rows, n_dims)`. For `"truncate"` and
            `"mean_pool_chunks"`, `n_rows == len(texts)`. For `"expand"`,
            `n_rows >= len(texts)` depending on how many documents exceed
            `chunk_size`. Returns shape `(0, 0)` if `texts` is empty.
        """
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        if self.long_doc_strategy == "truncate":
            vectors = self._compute_embeddings(texts)
            return self._l2_normalize(vectors) if self.normalize else vectors

        flat_chunks, doc_spans, _ = self._prepare_chunks(texts)
        chunk_vectors = self._compute_embeddings(flat_chunks)

        if self.normalize:
            # Normalize individual chunk vectors before pooling so long chunks
            # do not disproportionately dominate the mean vector
            chunk_vectors = self._l2_normalize(chunk_vectors)

        if self.long_doc_strategy == "expand":
            return chunk_vectors

        # long_doc_strategy == "mean_pool_chunks"
        doc_vectors = np.vstack(
            [np.mean(chunk_vectors[start:end], axis=0) for start, end in doc_spans]
        ).astype(np.float32)

        return self._l2_normalize(doc_vectors) if self.normalize else doc_vectors

    @validate_call
    def to_dataframe(
        self, texts: list[str], labels: list[str] | None = None
    ) -> pd.DataFrame:
        """Compute embeddings and return them as a DTM-compatible DataFrame.

        When `long_doc_strategy="expand"`, multi-chunk documents automatically
        receive suffixed row labels (`"<label>_chunk_0"`, `"<label>_chunk_1"`,
        etc.).

        Args:
            texts: A list of document or chunk strings to embed.
            labels: Optional row labels corresponding to `texts`. Defaults to
                `["doc_0", "doc_1", ...]`.

        Returns:
            A pandas DataFrame of shape `(n_rows, n_dims)` with dimension columns
            named `"dim_0"`, `"dim_1"`, etc.

        Raises:
            ValueError: If `labels` is provided and its length does not match `texts`.
        """
        if labels is not None and len(labels) != len(texts):
            raise ValueError(
                f"Length of labels ({len(labels)}) must match length of texts ({len(texts)})."
            )

        if not texts:
            return pd.DataFrame()

        if self.long_doc_strategy == "expand":
            _, _, row_labels = self._prepare_chunks(texts, labels=labels)
        else:
            row_labels = (
                labels
                if labels is not None
                else [f"doc_{i}" for i in range(len(texts))]
            )

        vectors = self.embed(texts)
        n_dims = vectors.shape if vectors.ndim == 2 and vectors.size > 0 else 0
        # WARNING: Check whether this is necessary
        if isinstance(n_dims, tuple):
            n_dims = n_dims[1]
        print(n_dims)
        columns = [f"dim_{i}" for i in range(n_dims)]
        return pd.DataFrame(vectors, index=row_labels, columns=columns)

    @staticmethod
    def _metadata_path(path: Path) -> Path:
        """Return the sidecar metadata path for a parquet embedding file."""
        if path.suffix:
            return path.with_suffix(f"{path.suffix}.meta.json")
        return path.with_suffix(".meta.json")

    @staticmethod
    def _to_json_safe(value: Any) -> Any:
        """Convert nested values into JSON-serializable objects."""
        if isinstance(value, dict):
            return {k: BaseEmbedder._to_json_safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [BaseEmbedder._to_json_safe(v) for v in value]
        if isinstance(value, tuple):
            return [BaseEmbedder._to_json_safe(v) for v in value]
        try:
            json.dumps(value)
            return value
        except TypeError:
            return str(value)

    def save(
        self,
        vectors: np.ndarray,
        path: str | Path,
        labels: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        compression: str = "zstd",
    ) -> None:
        """Save embedding vectors as parquet plus a JSON sidecar manifest.

        Args:
            vectors: Embedding matrix of shape `(n_rows, n_dims)`.
            path: Destination parquet file path.
            labels: Optional row labels for vectors.
            metadata: Optional user metadata merged into the sidecar JSON.
            compression: Parquet compression codec.

        Raises:
            ValueError: If vectors are not 2D or labels length mismatches.
        """
        if vectors.ndim != 2:
            raise ValueError(f"`vectors` must be 2D, got shape {vectors.shape}.")
        if labels is not None and len(labels) != vectors.shape[0]:
            raise ValueError(
                f"Length of labels ({len(labels)}) must match number of vector rows "
                f"({vectors.shape[0]})."
            )

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        vector_df = pd.DataFrame(
            vectors.astype(np.float32, copy=False),
            index=labels,
            columns=[f"dim_{i}" for i in range(vectors.shape[1])],
        )
        vector_df.to_parquet(
            output_path,
            compression=compression,
            index=labels is not None,
        )

        embedder_config = self._to_json_safe(self.model_dump(exclude_none=True))
        sidecar_payload: dict[str, Any] = {
            "saved_at_utc": datetime.now(UTC).isoformat(),
            "backend_class": self.__class__.__name__,
            "embedder_config": embedder_config,
            "shape": [int(vectors.shape[0]), int(vectors.shape[1])],
            "dtype": str(vectors.dtype),
            "has_labels": labels is not None,
        }
        if metadata:
            sidecar_payload["user_metadata"] = self._to_json_safe(metadata)

        metadata_path = self._metadata_path(output_path)
        metadata_path.write_text(
            json.dumps(sidecar_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @staticmethod
    def load(
        path: str | Path,
    ) -> tuple[np.ndarray, list[str] | None, dict[str, Any]]:
        """Load embeddings from parquet and its JSON sidecar metadata.

        Args:
            path: Path to parquet embedding file created by `save_embeddings`.

        Returns:
            A 3-tuple of `(vectors, labels, metadata)`.
        """
        input_path = Path(path)
        vector_df = pd.read_parquet(input_path)
        vectors = vector_df.to_numpy(dtype=np.float32, copy=False)

        metadata_path = BaseEmbedder._metadata_path(input_path)
        metadata: dict[str, Any] = {}
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        has_labels = metadata.get("has_labels")
        if has_labels is None:
            has_labels = not isinstance(vector_df.index, pd.RangeIndex)

        labels = vector_df.index.astype(str).tolist() if has_labels else None
        return vectors, labels, metadata
