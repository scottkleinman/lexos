"""factory.py.

Provider registry and client factory for LLM topic labeling.

Last Updated: 12 December, 2026
Last Tested: 12 December, 2026
"""

from typing import Type

from lexos.topic_modeling.mallet.llm_labeler import TopicLabelerClient
from lexos.topic_modeling.mallet.llm_labeler.claude import Claude
from lexos.topic_modeling.mallet.llm_labeler.gemini import Gemini
from lexos.topic_modeling.mallet.llm_labeler.openai_compatible import OpenAICompatible

ProviderClass = Type[TopicLabelerClient]

_PROVIDER_REGISTRY: dict[str, ProviderClass] = {
    "openai": OpenAICompatible,
    "gemini": Gemini,
    "claude": Claude,
}


def register_provider(name: str, client_cls: ProviderClass) -> None:
    """Register or replace a provider in the registry.

    Args:
        name (str): The name of the provider to register.
        client_cls (ProviderClass): The client class to associate with the provider.

    Raises:
        ValueError: If the provider name is empty.
        TypeError: If client_cls does not inherit from TopicLabelerClient.
    """
    provider = name.strip().lower()
    if not provider:
        raise ValueError("Provider name cannot be empty.")
    if not issubclass(client_cls, TopicLabelerClient):
        raise TypeError("client_cls must inherit from TopicLabelerClient.")
    _PROVIDER_REGISTRY[provider] = client_cls


def create_topic_labeler_client(provider: str, **client_kwargs) -> TopicLabelerClient:
    """Create a concrete TopicLabelerClient from a registered provider name.

    Args:
        provider (str): The name of the registered provider to create a client for.
        **client_kwargs: Additional keyword arguments to pass to the client class constructor.

    Returns:
        TopicLabelerClient: An instance of the requested provider's client class.

    Raises:
        ValueError: If the provider is not registered.
    """
    key = provider.strip().lower()
    client_cls = _PROVIDER_REGISTRY.get(key)
    if client_cls is None:
        supported = ", ".join(sorted(_PROVIDER_REGISTRY))
        raise ValueError(
            f"Unsupported provider '{provider}'. Supported providers: {supported}"
        )
    return client_cls(**client_kwargs)


def get_registered_providers() -> tuple[str, ...]:
    """Return registered provider names.

    Returns:
        tuple[str, ...]: A tuple of registered provider names.
    """
    return tuple(sorted(_PROVIDER_REGISTRY))
