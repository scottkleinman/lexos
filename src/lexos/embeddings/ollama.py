"""ollama.py.

Ollama embedding backend for Lexos.

Uses the official ollama Python client (`ollama.Client.embed`), which supports batched `input` lists natively and lets users connect to either a local Ollama instance (`http://localhost:11434`) or a remote server on their lab network.

Last Updated: 12 December 2026
Last Tested: 12 December 2026
"""

from typing import Any

import numpy as np
from pydantic import Field, PrivateAttr

from .base import BaseEmbedder


class OllamaEmbedder(BaseEmbedder):
    """Document embedder using a local or remote Ollama server.

    Decouples model weights and GPU/CPU acceleration from the Lexos Python
    environment. Requires the optional `embeddings-ollama` dependency group
    (`ollama`).

    Attributes:
        model: Name of the Ollama embedding model pulled on the server (e.g.,
            `"nomic-embed-text"`, `"mxbai-embed-large"`).
        host: Base URL of the Ollama server. Defaults to `"http://localhost:11434"`.
        batch_size: Number of texts sent per `/api/embed` request.
        truncate: Whether to truncate inputs exceeding the model's context length.
        keep_alive: Duration to keep the model loaded in memory (e.g., `"5m"`, `0`).
        options: Optional dictionary of Ollama runtime parameters (e.g., `{"num_ctx": 4096}`).
        normalize: Whether to L2-normalize output vectors to unit length.
    """

    model: str = Field(
        default="nomic-embed-text",
        min_length=1,
        description="Ollama embedding model tag.",
    )
    host: str = Field(
        default="http://localhost:11434",
        min_length=1,
        description="Base URL of the Ollama API server.",
    )
    batch_size: int = Field(
        default=32,
        gt=0,
        description="Number of texts sent per API batch request.",
    )
    truncate: bool = Field(
        default=True,
        description="Whether to truncate inputs that exceed the model context window.",
    )
    keep_alive: str | int | None = Field(
        default=None,
        description="Duration to keep the model loaded in Ollama memory (e.g., '5m').",
    )
    options: dict[str, Any] | None = Field(
        default=None,
        description="Optional model runtime options passed to Ollama.",
    )

    _client: Any = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        """Import `ollama` and initialize the HTTP client.

        Raises:
            ImportError: If `ollama` is not installed.
        """
        try:
            from ollama import Client
        except ImportError as exc:
            raise ImportError(
                "OllamaEmbedder requires `ollama`. "
                "Install it with: pip install 'lexos[embeddings-ollama]'"
            ) from exc

        self._client = Client(host=self.host)

    def _compute_embeddings(self, texts: list[str]) -> np.ndarray:
        """Compute embeddings via batched requests to the Ollama `/api/embed` endpoint.

        Args:
            texts: A non-empty list of strings to embed.

        Returns:
            A 2D NumPy array of shape `(n_texts, n_dims)` with dtype `float32`.
        """
        all_embeddings: list[np.ndarray] = []

        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]
            embed_kwargs: dict[str, Any] = {
                "model": self.model,
                "input": batch_texts,
                "truncate": self.truncate,
            }
            if self.keep_alive is not None:
                embed_kwargs["keep_alive"] = self.keep_alive
            if self.options is not None:
                embed_kwargs["options"] = self.options

            response = self._client.embed(**embed_kwargs)
            all_embeddings.append(np.asarray(response.embeddings, dtype=np.float32))

        return np.vstack(all_embeddings).astype(np.float32)
