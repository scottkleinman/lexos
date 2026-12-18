"""claude.py.

Client for interacting with Claude.

Last Updated: 12 December, 2026
Last Tested: 12 December, 2026
"""

from typing import Any

from lexos.topic_modeling.mallet.llm_labeler import RequestSpec, TopicLabelerClient


class Claude(TopicLabelerClient):
    """Client for interacting with Claude."""

    def _build_request(self, prompt: str) -> RequestSpec:
        """Build Claude request details.

        Args:
            prompt (str): The prompt text to send to Claude.

        Returns:
            RequestSpec: The request specification for Claude.
        """
        url = self.base_url or "https://anthropic.com"
        headers = {
            "x-api-key": self.api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        return {"url": url, "headers": headers, "payload": payload}

    def _parse_response(self, response_json: dict[str, Any]) -> str:
        """Extract and normalize Claude response text.

        Args:
            response_json (dict[str, Any]): The JSON response from Claude.

        Returns:
            str: The extracted and normalized response text from Claude.
        """
        return response_json["content"][0]["text"].strip()

    def _rate_limit_message(self) -> str:
        """Return Claude rate-limit message.

        Returns:
            str: The rate-limit message for Claude.
        """
        return "Claude API rate limit reached repeatedly. Halting."
