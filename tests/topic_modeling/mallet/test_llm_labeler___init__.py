"""test___init__.py.

Coverage: 100%

Last updated: 12 December, 2026
"""

from unittest.mock import MagicMock, patch

import pytest
import requests
from pydantic import ValidationError

from lexos.topic_modeling.mallet.llm_labeler import (
    LLMLabelingError,
    RequestSpec,
    TopicLabelerClient,
    create_topic_labeler_client,
    get_registered_providers,
    label_mallet_topics,
    register_provider,
)


class RetryClient(TopicLabelerClient):
    """Concrete TopicLabelerClient for exercising base logic."""

    def _build_request(self, prompt: str) -> RequestSpec:
        return {
            "url": "https://example.test/label",
            "headers": {"Content-Type": "application/json"},
            "payload": {"prompt": prompt},
        }

    def _parse_response(self, response_json: dict) -> str:
        return response_json["label"]


def _client(**kwargs) -> RetryClient:
    """Create a base client test instance."""
    return RetryClient(model="dummy-model", api_key="dummy-key", **kwargs)


def test_client_requires_auth_or_base_url():
    """Validate auth requirements and base_url-only support."""
    with pytest.raises(ValidationError, match="Either 'api_key' or 'base_url'"):
        RetryClient(model="dummy-model")

    client = RetryClient(model="dummy-model", base_url="https://example.test")
    assert client.base_url == "https://example.test"


def test_create_prompt_default_and_context_branches():
    """Cover default prompt creation with and without context snippets."""
    client = _client()
    prompt = client._create_prompt(["alpha", "beta"])
    assert "Words: alpha, beta" in prompt
    assert "Contextual context snippet" not in prompt

    context_client = _client(documents_snippet="sample context")
    context_prompt = context_client._create_prompt(["alpha", "beta"])
    assert "Contextual context snippet: sample context" in context_prompt


def test_create_prompt_custom_prompt_branch():
    """Cover custom prompt path with appended words and context."""
    client = _client(prompt="My prompt", documents_snippet="snippet")
    prompt = client._create_prompt(["one", "two"])
    assert prompt.startswith("My prompt")
    assert "Words: one, two" in prompt
    assert "Contextual context snippet: snippet" in prompt


@patch("lexos.topic_modeling.mallet.llm_labeler.time.sleep")
def test_sleep_and_backoff_doubles_delay(mock_sleep):
    """Verify retry delay backoff behavior."""
    assert _client()._sleep_and_backoff(2.0) == 4.0
    mock_sleep.assert_called_once_with(2.0)


def test_rate_limit_message_default():
    """Cover default provider rate limit message."""
    assert _client()._rate_limit_message() == "API rate limit reached repeatedly."


@patch("lexos.topic_modeling.mallet.llm_labeler.requests.post")
def test_post_with_retry_raises_on_rate_limit_exhaustion(mock_post):
    """Raise typed error after exhausted HTTP 429 retries."""
    mock_post.return_value = MagicMock(status_code=429)

    with pytest.raises(LLMLabelingError, match="API rate limit reached repeatedly"):
        _client(max_retries=1)._call_api("prompt")


@patch("lexos.topic_modeling.mallet.llm_labeler.time.sleep")
@patch("lexos.topic_modeling.mallet.llm_labeler.requests.post")
def test_post_with_retry_retries_rate_limit(mock_post, mock_sleep):
    """Retry after rate limit and succeed."""
    rate_limited = MagicMock(status_code=429)
    success = MagicMock(status_code=200)
    success.raise_for_status.return_value = None
    success.json.return_value = {"label": "ok"}
    mock_post.side_effect = [rate_limited, success]

    assert _client(max_retries=2)._call_api("prompt") == "ok"
    mock_sleep.assert_called_once_with(2.0)


@patch("lexos.topic_modeling.mallet.llm_labeler.time.sleep")
@patch("lexos.topic_modeling.mallet.llm_labeler.requests.post")
def test_post_with_retry_retries_http_error_then_succeeds(mock_post, mock_sleep):
    """Retry after HTTP error from raise_for_status and return success."""
    error_response = MagicMock(status_code=500)
    error_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
        "500 Server Error", response=error_response
    )
    success_response = MagicMock(status_code=200)
    success_response.raise_for_status.return_value = None
    success_response.json.return_value = {"label": "ok"}
    mock_post.side_effect = [error_response, success_response]

    assert _client(max_retries=2)._call_api("prompt") == "ok"
    mock_sleep.assert_called_once_with(2.0)


@patch("lexos.topic_modeling.mallet.llm_labeler.requests.post")
def test_post_with_retry_wraps_final_http_error(mock_post):
    """Wrap final HTTP failure in LLMLabelingError with status."""
    error_response = MagicMock(status_code=500)
    error_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
        "500 Server Error", response=error_response
    )
    mock_post.return_value = error_response

    with pytest.raises(LLMLabelingError, match="Topic labeling request failed"):
        _client(max_retries=1)._call_api("prompt")


@patch("lexos.topic_modeling.mallet.llm_labeler.time.sleep")
@patch("lexos.topic_modeling.mallet.llm_labeler.requests.post")
def test_base_client_wraps_request_failures(mock_post, mock_sleep):
    """Test that transport failures are raised as typed labeling errors."""
    mock_post.side_effect = requests.exceptions.RequestException("network down")

    with pytest.raises(LLMLabelingError, match="Topic labeling request failed"):
        _client(max_retries=2)._call_api("prompt")
    mock_sleep.assert_called_once_with(2.0)


def test_raise_request_error_without_status_code():
    """Set status_code to None when transport exception has no response."""
    with pytest.raises(LLMLabelingError) as exc_info:
        _client()._raise_request_error(requests.exceptions.RequestException("network"))
    assert exc_info.value.status_code is None


def test_generate_labels_batches_keywords():
    """Test that generate_labels returns one label per topic keyword list."""
    client = _client()
    with patch.object(client, "_call_api", side_effect=["one", "two"]) as mock_call:
        labels = client.generate_labels([["a", "b"], ["c", "d"]])
    assert labels == ["one", "two"]
    assert mock_call.call_count == 2


@patch("lexos.topic_modeling.mallet.llm_labeler.time.sleep")
@patch("lexos.topic_modeling.mallet.llm_labeler.requests.post")
def test_post_with_retry_reaches_unreachable_guard_when_error_hook_suppressed(
    mock_post, mock_sleep
):
    """Cover defensive RuntimeError guard when error hook is overridden."""
    client = _client(max_retries=1)
    client._raise_request_error = MagicMock(return_value=None)
    mock_post.side_effect = requests.exceptions.RequestException("network down")

    with pytest.raises(RuntimeError, match="Unreachable retry state"):
        client._call_api("prompt")
    mock_sleep.assert_called_once_with(2.0)


def test_create_topic_labeler_client_wrapper_delegates(monkeypatch):
    """Delegate client creation to the factory module function."""
    sentinel = object()
    monkeypatch.setattr(
        "lexos.topic_modeling.mallet.llm_labeler.factory.create_topic_labeler_client",
        lambda provider, **kwargs: sentinel,
    )
    assert create_topic_labeler_client("openai", model="m", api_key="k") is sentinel


def test_register_provider_wrapper_delegates(monkeypatch):
    """Delegate provider registration to the factory module function."""
    recorded = {}

    def fake_register(name, client_cls):
        recorded["name"] = name
        recorded["client_cls"] = client_cls

    monkeypatch.setattr(
        "lexos.topic_modeling.mallet.llm_labeler.factory.register_provider",
        fake_register,
    )
    register_provider("dummy", RetryClient)
    assert recorded == {"name": "dummy", "client_cls": RetryClient}


def test_get_registered_providers_wrapper_delegates(monkeypatch):
    """Delegate provider listing to the factory module function."""
    monkeypatch.setattr(
        "lexos.topic_modeling.mallet.llm_labeler.factory.get_registered_providers",
        lambda: ("dummy",),
    )
    assert get_registered_providers() == ("dummy",)


class StubTopicClient:
    """Simple stub for label_mallet_topics behavior tests."""

    n_terms = 2

    def __init__(self) -> None:
        """Initialize the stub topic client."""
        self.calls = 0

    def generate_label(self, top_words: list[str]) -> str:
        """Generate a label for the given top words."""
        self.calls += 1
        if top_words[0] == "foo":
            raise RuntimeError("boom")
        return '"Alpha\\Beta"'


def test_label_mallet_topics_handles_filtering_and_fallbacks(tmp_path):
    """Cover malformed rows, topic filters, cleanup, and failure fallback."""
    topic_keys = tmp_path / "topic_keys.txt"
    topic_keys.write_text(
        "1\t0.5\tfoo bar baz\nnot-enough-columns\n2\t0.4\talpha beta gamma\n",
        encoding="utf-8",
    )

    labels = label_mallet_topics(str(topic_keys), StubTopicClient())
    assert labels[1].startswith("Topic 1 (Labelling failed: boom)")
    assert labels[2] == "AlphaBeta"

    filtered_labels = label_mallet_topics(
        str(topic_keys), StubTopicClient(), topic_nums=2
    )
    assert filtered_labels == {2: "AlphaBeta"}
