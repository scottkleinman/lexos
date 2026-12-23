"""test_llm_labeler_factory.py.

Coverage: 100%

Last updated: 12 December, 2026
"""

import pytest

from lexos.topic_modeling.mallet.llm_labeler import (
    TopicLabelerClient,
    create_topic_labeler_client,
    get_registered_providers,
    register_provider,
)
from lexos.topic_modeling.mallet.llm_labeler.factory import _PROVIDER_REGISTRY
from lexos.topic_modeling.mallet.llm_labeler.openai_compatible import OpenAICompatible


class CustomProvider(TopicLabelerClient):
    """Custom provider used for registry tests."""

    def _build_request(self, prompt):
        return {
            "url": self.base_url or "https://example.test",
            "headers": {"x-api-key": self.api_key or ""},
            "payload": {"prompt": prompt},
        }

    def _parse_response(self, response_json):
        return response_json.get("label", "custom")


def test_factory_has_core_providers():
    """Test that the core provider set is registered by default."""
    providers = get_registered_providers()
    assert providers == ("claude", "gemini", "openai")


def test_factory_creates_registered_provider():
    """Test client creation for a built-in provider."""
    client = create_topic_labeler_client(
        "openai", model="gpt-4o-mini", api_key="sk-test"
    )
    assert isinstance(client, OpenAICompatible)


def test_factory_rejects_unknown_provider():
    """Test factory error for unsupported providers."""
    with pytest.raises(ValueError, match="Unsupported provider"):
        create_topic_labeler_client("unknown", model="m", api_key="k")


def test_register_provider_enables_custom_provider():
    """Test registering and creating a custom provider."""
    previous = _PROVIDER_REGISTRY.get("custom")
    try:
        register_provider("custom", CustomProvider)
        client = create_topic_labeler_client(
            "custom",
            model="custom-model",
            api_key="custom-key",
            base_url="https://custom.example",
        )
        assert isinstance(client, CustomProvider)
    finally:
        if previous is None:
            _PROVIDER_REGISTRY.pop("custom", None)
        else:
            _PROVIDER_REGISTRY["custom"] = previous


def test_register_provider_requires_client_subclass():
    """Test type validation for provider registration."""
    with pytest.raises(TypeError, match="must inherit from TopicLabelerClient"):
        register_provider("invalid", dict)


def test_register_provider_rejects_empty_name():
    """Test validation for empty provider names."""
    with pytest.raises(ValueError, match="Provider name cannot be empty"):
        register_provider("   ", CustomProvider)
