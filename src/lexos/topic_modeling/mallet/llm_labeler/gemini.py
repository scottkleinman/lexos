"""gemini.py.

Client for interacting with Google Gemini.

Last Updated: 12 December, 2026
Last Tested: 12 December, 2026
"""

from typing import Any

from lexos.topic_modeling.mallet.llm_labeler import RequestSpec, TopicLabelerClient


class Gemini(TopicLabelerClient):
    """Client for interacting with Gemini."""

    def _build_request(self, prompt: str) -> RequestSpec:
        """Build Gemini request details.

        Args:
            prompt (str): The prompt to send to the Gemini API.

        Returns:
            RequestSpec: The request specification including URL, headers, and payload.
        """
        model_name = self.model
        if not model_name.startswith("models/"):
            model_name = f"models/{model_name}"
        url = (
            "https://generativelanguage.googleapis.com/v1beta/"
            f"{model_name}:generateContent?key={self.api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        return {
            "url": url,
            "headers": {"Content-Type": "application/json"},
            "payload": payload,
        }

    def _parse_response(self, response_json: dict[str, Any]) -> str:
        """Extract and normalize Gemini response text.

        Args:
            response_json (dict[str, Any]): The JSON response from the Gemini API.

        Returns:
            str: The extracted and normalized content from the response.
        """
        if "candidates" not in response_json or not response_json["candidates"]:
            # Check for block reasons or errors
            if (
                "promptFeedback" in response_json
                and "blockReason" in response_json["promptFeedback"]
            ):
                return f"[Blocked: {response_json['promptFeedback']['blockReason']}]"
            return "[No candidates returned]"

        candidate = response_json["candidates"][0]
        if "content" not in candidate or "parts" not in candidate["content"]:
            # Check for safety ratings or finish reasons
            finish_reason = candidate.get("finishReason", "UNKNOWN")
            return f"[No content: {finish_reason}]"

        return candidate["content"]["parts"][0]["text"].strip()

    def _rate_limit_message(self) -> str:
        """Return Gemini rate-limit message.

        Returns:
            str: The rate-limit message.
        """
        return "Gemini API rate limit reached repeatedly."
