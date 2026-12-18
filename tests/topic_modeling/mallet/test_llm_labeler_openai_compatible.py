"""test_llm_labeler_openai_compatible.py.

Coverage: 100%

Last updated: 12 December, 2026
"""

from lexos.topic_modeling.mallet.llm_labeler.openai_compatible import OpenAICompatible


def test_openai_build_request_default_and_reasoning_fields():
    """Build OpenAI-compatible requests for default and reasoning models."""
    client = OpenAICompatible(model="gpt-4o-mini", api_key="sk-test")
    request = client._build_request("hello")
    assert request["url"] == "https://openai.com"
    assert request["headers"]["Authorization"] == "Bearer sk-test"
    assert request["allow_redirects"] is False
    assert "include_reasoning" not in request["payload"]

    reasoning = OpenAICompatible(
        model="o1-preview", api_key="sk-test", include_reasoning=True
    )
    request_reasoning = reasoning._build_request("hello")
    assert request_reasoning["payload"]["include_reasoning"] is True
    assert request_reasoning["payload"]["reasoning_effort"] == "medium"


def test_openai_parse_response_and_rate_limit_message():
    """Parse OpenAI-compatible responses and return rate-limit messaging."""
    client = OpenAICompatible(model="gpt-4o-mini", api_key="sk-test")
    assert (
        client._parse_response({"choices": [{"message": {"content": " hello "}}]})
        == "hello"
    )
    assert (
        client._parse_response(
            {"choices": [{"message": {"content": "", "reasoning_content": " think "}}]}
        )
        == "think"
    )
    assert (
        client._rate_limit_message()
        == "OpenAI/Local API rate limit reached repeatedly."
    )
