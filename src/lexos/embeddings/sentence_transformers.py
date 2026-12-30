"""sentence_transformers.py.

Wraps Sentence Transformers (`SentenceTransformer.encode`), supporting prompt prefixes (essential for modern asymmetric models like `intfloat/e5-*` or `BAAI/bge-*`) and native batching.

Last Updated: 12 December 2026
Last Tested: 12 December 2026
"""

from typing import Any

import numpy as np
from pydantic import Field, PrivateAttr

from .base import BaseEmbedder


class SentenceTransformersEmbedder(BaseEmbedder):
    """Document embedder using the `sentence-transformers` library.

    Requires the optional `embeddings-st` or `embeddings-hf` dependency group.

    Attributes:
        model_name: SentenceTransformers or Hugging Face Hub model identifier.
        batch_size: Number of texts encoded per batch.
        device: Compute device (`"cpu"`, `"cuda"`, `"mps"`). Auto-selected if `None`.
        prompt: Optional text prefix prepended to every input (e.g., `"passage: "`).
        trust_remote_code: Whether to allow custom model code from Hugging Face Hub.
        normalize: Whether to L2-normalize output vectors to unit length.
    """

    model_name: str = Field(
        default="all-MiniLM-L6-v2",
        min_length=1,
        description="SentenceTransformers or Hugging Face model ID.",
    )
    batch_size: int = Field(
        default=32,
        gt=0,
        description="Number of texts processed per encoding batch.",
    )
    device: str | None = Field(
        default=None,
        description="Compute device ('cpu', 'cuda', 'mps'). Auto-selected if None.",
    )
    prompt: str | None = Field(
        default=None,
        description="Optional prompt prefix prepended to each text prior to encoding.",
    )
    trust_remote_code: bool = Field(
        default=False,
        description="Whether to allow execution of remote modeling code on Hub.",
    )

    _model: Any = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        """Import `sentence_transformers` and load the model.

        Raises:
            ImportError: If `sentence-transformers` is not installed.
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "SentenceTransformersEmbedder requires `sentence-transformers`. "
                "Install it with: pip install 'lexos[embeddings-st]'"
            ) from exc

        self._model = SentenceTransformer(
            self.model_name,
            device=self.device,
            trust_remote_code=self.trust_remote_code,
        )

    def _compute_embeddings(self, texts: list[str]) -> np.ndarray:
        """Compute embeddings using `SentenceTransformer.encode`.

        Args:
            texts: A non-empty list of strings to embed.

        Returns:
            A 2D NumPy array of shape `(n_texts, n_dims)` with dtype `float32`.
        """
        encode_kwargs: dict[str, Any] = {
            "batch_size": self.batch_size,
            "show_progress_bar": False,
            "convert_to_numpy": True,
            "normalize_embeddings": False,  # Handled consistently in BaseEmbedder.embed
        }
        if self.prompt is not None:
            encode_kwargs["prompt"] = self.prompt

        vectors = self._model.encode(texts, **encode_kwargs)
        return np.asarray(vectors, dtype=np.float32)
