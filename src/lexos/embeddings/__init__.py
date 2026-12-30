"""__init__.py.

Annotating `get_embedder` with `@validate_call` and a `Literal` type for `backend` ensures invalid backend names or bad parameter types raise clean Pydantic `ValidationErrors` automatically.

Last Updated: 12 December 2026
Last Tested: 12 December 2026
"""

from typing import Any, Literal

from pydantic import validate_call

from .base import BaseEmbedder

__all__ = ["BaseEmbedder", "get_embedder"]

BackendType = Literal[
    "spacy",
    "transformers",
    "hf",
    "huggingface",
    "sentence_transformers",
    "sentence-transformers",
    "st",
    "fastembed",
    "onnx",
    "ollama",
]


@validate_call
def get_embedder(backend: BackendType = "spacy", **kwargs: Any) -> BaseEmbedder:
    """Instantiate a validated Lexos embedding backend.

    Args:
        backend: Name or alias of the embedding backend to instantiate.
            Supported options:
            - `"spacy"`: spaCy `doc.vector` pipeline backend (default).
            - `"transformers"` (aliases: `"hf"`, `"huggingface"`): PyTorch and
              Hugging Face `AutoModel` backend.
            - `"sentence_transformers"` (aliases: `"sentence-transformers"`,
              `"st"`): SentenceTransformers backend.
            - `"fastembed"` (alias: `"onnx"`): Qdrant FastEmbed ONNX Runtime
              backend.
            - `"ollama"`: Local or remote Ollama API backend.
        **kwargs: Configuration keyword arguments forwarded to the target
            embedder's Pydantic model constructor.

    Returns:
        An initialized and validated `BaseEmbedder` instance.
    """
    if backend == "spacy":
        from .spacy import SpacyEmbedder

        return SpacyEmbedder(**kwargs)

    if backend in {"transformers", "hf", "huggingface"}:
        from .transformers import TransformersEmbedder

        return TransformersEmbedder(**kwargs)

    if backend in {"sentence_transformers", "sentence-transformers", "st"}:
        from .sentence_transformers import SentenceTransformersEmbedder

        return SentenceTransformersEmbedder(**kwargs)

    if backend in {"fastembed", "onnx"}:
        from .fastembed import FastEmbedder

        return FastEmbedder(**kwargs)

    from .ollama import OllamaEmbedder

    return OllamaEmbedder(**kwargs)
