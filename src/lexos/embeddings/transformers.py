"""transformers.py.

Hugging Face Transformers and PyTorch embedding backend for Lexos.

Heavy imports (`torch` and `transformers`) remain isolated inside `model_post_init` and private attributes (`_torch`, `_tokenizer`, `_model`) so Pydantic schema generation and serialization remain fast and dependency-safe.

Last Updated: 12 December 2026
Last Tested: 12 December 2026
"""

from typing import Any, Literal

import numpy as np
from pydantic import Field, PrivateAttr

from .base import BaseEmbedder


class TransformersEmbedder(BaseEmbedder):
    """Document embedder using Hugging Face Transformers and PyTorch.

    Requires the optional `embeddings-hf` dependency group (`torch` and
    `transformers`).

    Attributes:
        model_name: Hugging Face model identifier or local path.
        pooling: Token pooling strategy (`"mean"` or `"cls"`).
        batch_size: Number of texts to encode per forward pass.
        max_length: Maximum token sequence length before truncation. Defaults
            to the tokenizer's `model_max_length`.
        device: PyTorch device string (e.g., `"cpu"`, `"cuda"`, `"mps"`).
            Auto-detects the best available device if `None`.
        normalize: Whether to L2-normalize output vectors to unit length.
    """

    model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        min_length=1,
        description="Hugging Face Hub model ID or local model directory.",
    )
    pooling: Literal["mean", "cls"] = Field(
        default="mean",
        description="Pooling strategy applied to token hidden states.",
    )
    batch_size: int = Field(
        default=32,
        gt=0,
        description="Number of texts processed per inference batch.",
    )
    max_length: int | None = Field(
        default=None,
        gt=0,
        description="Maximum token sequence length; defaults to model max length.",
    )
    device: str | None = Field(
        default=None,
        description="Compute device ('cpu', 'cuda', 'mps'). Auto-selected if None.",
    )

    _torch: Any = PrivateAttr()
    _tokenizer: Any = PrivateAttr()
    _model: Any = PrivateAttr()
    _resolved_device: str = PrivateAttr()
    _resolved_max_length: int = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        """Import PyTorch/Transformers and load the tokenizer and model.

        Raises:
            ImportError: If `torch` or `transformers` is not installed.
        """
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "TransformersEmbedder requires PyTorch and Transformers. "
                "Install them with: pip install 'lexos[embeddings-hf]'"
            ) from exc

        self._torch = torch

        if self.device is None:
            if torch.cuda.is_available():
                self._resolved_device = "cuda"
            elif torch.backends.mps.is_available():
                self._resolved_device = "mps"
            else:
                self._resolved_device = "cpu"
        else:
            self._resolved_device = self.device

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).to(
            self._resolved_device
        )
        self._model.eval()
        self._resolved_max_length = self.max_length or self._tokenizer.model_max_length

    def _mean_pool(self, token_embeddings: Any, attention_mask: Any) -> Any:
        """Compute attention-masked mean pooling over token embeddings.

        Args:
            token_embeddings: Tensor of shape `(batch_size, seq_len, hidden_dim)`.
            attention_mask: Tensor of shape `(batch_size, seq_len)`.

        Returns:
            Pooled tensor of shape `(batch_size, hidden_dim)`.
        """
        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        )
        sum_embeddings = self._torch.sum(token_embeddings * input_mask_expanded, dim=1)
        sum_mask = self._torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    def _compute_embeddings(self, texts: list[str]) -> np.ndarray:
        """Compute batched transformer embeddings for a list of texts.

        Args:
            texts: A non-empty list of strings to embed.

        Returns:
            A 2D NumPy array of shape `(n_texts, n_dims)` with dtype `float32`.
        """
        all_embeddings: list[np.ndarray] = []

        with self._torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i : i + self.batch_size]
                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self._resolved_max_length,
                    return_tensors="pt",
                ).to(self._resolved_device)

                outputs = self._model(**encoded)
                token_embeddings = outputs.last_hidden_state

                if self.pooling == "cls":
                    pooled = token_embeddings[:, 0]
                else:
                    pooled = self._mean_pool(
                        token_embeddings, encoded["attention_mask"]
                    )

                all_embeddings.append(pooled.cpu().numpy())

        return np.vstack(all_embeddings).astype(np.float32)
