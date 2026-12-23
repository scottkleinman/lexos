"""test_claude.py.

Coverage: 100%

Last updated: 12 December, 2026
"""

from lexos.topic_modeling.mallet.llm_labeler.claude import Claude


def test_claude_build_request_parse_and_rate_limit_message():
    """Build and parse Claude requests and responses."""
    client = Claude(
        model="claude-3", api_key="ant-test", base_url="https://claude.example"
    )
    request = client._build_request("hello")
    assert request["url"] == "https://claude.example"
    assert request["headers"]["x-api-key"] == "ant-test"
    assert request["payload"]["model"] == "claude-3"
    assert client._parse_response({"content": [{"text": " response "}]}) == "response"
    assert (
        client._rate_limit_message()
        == "Claude API rate limit reached repeatedly. Halting."
    )
