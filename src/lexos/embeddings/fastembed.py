"""fastembed.py.

Wraps Qdrant's FastEmbed (TextEmbedding), which runs quantized ONNX models on CPU without requiring PyTorch. Note that `TextEmbedding.embed()` returns a generator of 1D arrays, which this backend consumes cleanly into a 2D float32 matrix.

Last Updated: 12 December 2026
Last Tested: 12 December 2026
"""

from typing import Any

import numpy as np
from pydantic import Field, PrivateAttr

from .base import BaseEmbedder


class FastEmbedder(BaseEmbedder):
    """Document embedder using Qdrant's `fastembed` ONNX Runtime library.

    Provides fast CPU-friendly inference without requiring PyTorch. Requires the
    optional `embeddings-onnx` dependency group (`fastembed`).

    Attributes:
        model_name: FastEmbed-supported ONNX model identifier (e.g.,
            `"BAAI/bge-small-en-v1.5"`).
        batch_size: Number of texts processed per ONNX inference batch.
        max_length: Maximum token sequence length before truncation.
        threads: Number of CPU threads allocated to ONNX Runtime. Uses all
            available cores if `None`.
        cache_dir: Optional local directory path for caching downloaded ONNX weights.
        providers: Optional list of ONNX Runtime execution providers (e.g.,
            `["CPUExecutionProvider"]` or `["CUDAExecutionProvider"]`).
        normalize: Whether to L2-normalize output vectors to unit length.
    """

    model_name: str = Field(
        default="BAAI/bge-small-en-v1.5",
        min_length=1,
        description="FastEmbed model identifier.",
    )
    batch_size: int = Field(
        default=32,
        gt=0,
        description="Number of texts processed per ONNX inference batch.",
    )
    max_length: int = Field(
        default=512,
        gt=0,
        description="Maximum token sequence length before truncation.",
    )
    threads: int | None = Field(
        default=None,
        gt=0,
        description="Number of ONNX Runtime CPU threads. Auto-selected if None.",
    )
    cache_dir: str | None = Field(
        default=None,
        description="Optional directory path for caching ONNX model files.",
    )
    providers: list[str] | None = Field(
        default=None,
        description="Optional ONNX Runtime execution providers.",
    )

    _model: Any = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        """Import `fastembed` and initialize the `TextEmbedding` model.

        Raises:
            ImportError: If `fastembed` is not installed.
        """
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ImportError(
                "FastEmbedder requires `fastembed`. "
                "Install it with: pip install 'lexos[embeddings-onnx]'"
            ) from exc

        init_kwargs: dict[str, Any] = {
            "model_name": self.model_name,
            "max_length": self.max_length,
        }
        if self.threads is not None:
            init_kwargs["threads"] = self.threads
        if self.cache_dir is not None:
            init_kwargs["cache_dir"] = self.cache_dir
        if self.providers is not None:
            init_kwargs["providers"] = self.providers

        self._model = TextEmbedding(**init_kwargs)

    def _compute_embeddings(self, texts: list[str]) -> np.ndarray:
        """Compute batched ONNX embeddings for a list of texts.

        Args:
            texts: A non-empty list of strings to embed.

        Returns:
            A 2D NumPy array of shape `(n_texts, n_dims)` with dtype `float32`.
        """
        # TextEmbedding.embed returns a generator of 1D numpy arrays
        embeddings = list(self._model.embed(texts, batch_size=self.batch_size))
        return np.vstack(embeddings).astype(np.float32)
