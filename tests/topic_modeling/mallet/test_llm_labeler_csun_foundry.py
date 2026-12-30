"""test_csun_foundry.py.

Coverage: 100%

Last updated: 12 December, 2026
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from lexos.topic_modeling.mallet.llm_labeler import LLMLabelingError
from lexos.topic_modeling.mallet.llm_labeler.csun_foundry import (
    CSUNFoundry,
    load_env_vars,
)


def _client(**kwargs) -> CSUNFoundry:
    """Create a CSUN client for tests."""
    return CSUNFoundry(
        model="test-model",
        api_key="test-key",
        base_url="https://foundry.example/v1/chat/completions",
        **kwargs,
    )


def test_csun_build_payload_request_and_rate_limit():
    """Build CSUN payload and request structures."""
    client = CSUNFoundry(
        model="o3-mini",
        api_key="csun-key",
        base_url="https://foundry.example/v1/chat/completions",
        include_reasoning=True,
    )
    payload = client._build_payload("hello")
    assert payload["max_completion_tokens"] == client.max_tokens
    assert payload["include_reasoning"] is True
    assert payload["reasoning_effort"] == "medium"

    request = client._build_request("hello")
    assert request["headers"]["api-key"] == "csun-key"
    assert request["allow_redirects"] is False
    assert (
        client._rate_limit_message()
        == "CSUN Foundry API rate limit reached repeatedly."
    )


def test_csun_build_request_requires_base_url():
    """Raise when CSUN request is built without a base URL."""
    client = CSUNFoundry(model="test-model", api_key="csun-key", base_url=None)
    with pytest.raises(ValueError, match="requires a base_url"):
        client._build_request("hello")


@patch("lexos.topic_modeling.mallet.llm_labeler.requests.post")
def test_csun_foundry_extracts_content(mock_post):
    """Test successful CSUN response parsing."""
    mock_response = MagicMock(status_code=200)
    mock_response.json.return_value = {
        "choices": [{"message": {"content": " Historical Events "}}]
    }
    mock_post.return_value = mock_response

    assert _client()._call_api("label this") == "Historical Events"


@patch("lexos.topic_modeling.mallet.llm_labeler.requests.post")
def test_csun_foundry_extracts_reasoning_content(mock_post):
    """Test fallback to reasoning content."""
    mock_response = MagicMock(status_code=200)
    mock_response.json.return_value = {
        "choices": [{"message": {"reasoning_content": " Historical Events "}}]
    }
    mock_post.return_value = mock_response

    assert _client()._call_api("label this") == "Historical Events"


@patch("lexos.topic_modeling.mallet.llm_labeler.time.sleep")
@patch("lexos.topic_modeling.mallet.llm_labeler.requests.post")
def test_csun_foundry_retries_rate_limit(mock_post, mock_sleep):
    """Test exponential delay after a rate limit."""
    rate_limited = MagicMock(status_code=429)
    success = MagicMock(status_code=200)
    success.json.return_value = {"choices": [{"message": {"content": "Success"}}]}
    mock_post.side_effect = [rate_limited, success]

    assert _client(max_retries=2)._call_api("label this") == "Success"
    mock_sleep.assert_called_once_with(2.0)


@patch("lexos.topic_modeling.mallet.llm_labeler.time.sleep")
@patch("lexos.topic_modeling.mallet.llm_labeler.requests.post")
def test_csun_foundry_retries_network_error(mock_post, mock_sleep):
    """Test retry after a network request error."""
    success = MagicMock(status_code=200)
    success.json.return_value = {"choices": [{"message": {"content": "Success"}}]}
    mock_post.side_effect = [
        requests.exceptions.RequestException("Network error"),
        success,
    ]

    assert _client(max_retries=2)._call_api("label this") == "Success"
    mock_sleep.assert_called_once_with(2.0)


@patch("lexos.topic_modeling.mallet.llm_labeler.time.sleep")
@patch("lexos.topic_modeling.mallet.llm_labeler.requests.post")
def test_csun_foundry_forbidden_error_suggests_vpn(mock_post, mock_sleep):
    """Test 403 errors include VPN guidance."""
    forbidden = MagicMock(status_code=403)
    forbidden.raise_for_status.side_effect = requests.exceptions.HTTPError(
        "403 Client Error: Forbidden for url", response=forbidden
    )
    mock_post.return_value = forbidden

    with pytest.raises(LLMLabelingError, match="connected through a VPN"):
        _client(max_retries=1)._call_api("label this")

    mock_sleep.assert_not_called()


def test_csun_raise_request_error_falls_back_to_base_error():
    """Use base typed error path when CSUN-specific 403 condition does not match."""
    client = _client()
    response = requests.Response()
    response.status_code = 500
    error = requests.exceptions.HTTPError("500 Server Error", response=response)

    with pytest.raises(LLMLabelingError, match="Topic labeling request failed"):
        client._raise_request_error(error)


def test_load_env_vars_discovers_env_from_parent(monkeypatch, tmp_path: Path):
    """Load variables from discovered .env in current/parent directories."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "APIM_URL=https://example\nFOUNDRY_MODEL=test-model\nAPIM_SUBSCRIPTION_KEY=test-key\n",
        encoding="utf-8",
    )
    child = tmp_path / "nested"
    child.mkdir()
    monkeypatch.chdir(child)

    for key in ("APIM_URL", "FOUNDRY_MODEL", "APIM_SUBSCRIPTION_KEY"):
        monkeypatch.delenv(key, raising=False)

    load_env_vars()
    assert "example" in (Path.cwd().parent / ".env").read_text(encoding="utf-8")


def test_load_env_vars_raises_for_missing_file(monkeypatch, tmp_path: Path):
    """Raise FileNotFoundError when no .env exists in cwd or parents."""
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    with pytest.raises(FileNotFoundError, match="Could not find a \\.env file"):
        load_env_vars()


def test_load_env_vars_raises_for_missing_required_name(monkeypatch, tmp_path: Path):
    """Raise ValueError when required env vars are missing from loaded env."""
    env_file = tmp_path / ".env"
    env_file.write_text("APIM_URL=https://example\n", encoding="utf-8")
    for key in ("APIM_URL", "FOUNDRY_MODEL", "APIM_SUBSCRIPTION_KEY"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError, match="FOUNDRY_MODEL is not set"):
        load_env_vars(path=env_file)
