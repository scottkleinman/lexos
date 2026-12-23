"""test_llm_labeler_gemini.py.

Coverage: 100%

Last updated: 12 December, 2026
"""

from lexos.topic_modeling.mallet.llm_labeler.gemini import Gemini


def test_gemini_build_request_model_prefix_and_passthrough():
    """Build Gemini URL with and without model prefix."""
    prefixed = Gemini(model="models/gemini-1.5", api_key="g-key")
    request_prefixed = prefixed._build_request("hello")
    assert "models/gemini-1.5:generateContent" in request_prefixed["url"]

    unprefixed = Gemini(model="gemini-1.5", api_key="g-key")
    request_unprefixed = unprefixed._build_request("hello")
    assert "models/gemini-1.5:generateContent" in request_unprefixed["url"]
    assert request_unprefixed["headers"]["Content-Type"] == "application/json"


def test_gemini_parse_response_branches_and_rate_limit():
    """Parse all Gemini response branches."""
    client = Gemini(model="gemini-1.5", api_key="g-key")
    assert (
        client._parse_response({"promptFeedback": {"blockReason": "SAFETY"}})
        == "[Blocked: SAFETY]"
    )
    assert client._parse_response({}) == "[No candidates returned]"
    assert (
        client._parse_response({"candidates": [{"finishReason": "RECITATION"}]})
        == "[No content: RECITATION]"
    )
    assert (
        client._parse_response(
            {"candidates": [{"content": {"parts": [{"text": " label "}]}}]}
        )
        == "label"
    )
    assert client._rate_limit_message() == "Gemini API rate limit reached repeatedly."
