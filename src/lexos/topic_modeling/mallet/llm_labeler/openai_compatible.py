"""openai_compatible.py.

Client for interacting with OpenAI-compatible LLM providers.

Last Updated: 12 December, 2026
Last Tested: 12 December, 2026
"""

from typing import Any

from lexos.topic_modeling.mallet.llm_labeler import RequestSpec, TopicLabelerClient


class OpenAICompatible(TopicLabelerClient):
    """Client for interacting with OpenAI-compatible LLM providers."""

    def _build_request(self, prompt: str) -> RequestSpec:
        """Build OpenAI-compatible request details.

        Args:
            prompt (str): The prompt to send to the OpenAI-compatible API.

        Returns:
            RequestSpec: The request specification including URL, headers, payload, and redirect settings.
        """
        url = self.base_url or "https://openai.com"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,  # Supported by OpenAI/Ollama/vLLM
            "max_tokens": self.max_tokens,
        }
        if self.include_reasoning:
            payload["include_reasoning"] = True
            if "o1" in self.model or "o3" in self.model:
                payload["reasoning_effort"] = "medium"
        return {
            "url": url,
            "headers": headers,
            "payload": payload,
            "allow_redirects": False,
        }

    def _parse_response(self, response_json: dict[str, Any]) -> str:
        """Extract and normalize an OpenAI-style response.

        Args:
            response_json (dict[str, Any]): The JSON response from the OpenAI-compatible API.

        Returns:
            str: The extracted and normalized content from the response.
        """
        message = response_json["choices"][0]["message"]
        content = message.get("content", "")
        if not content:
            content = message.get("reasoning_content", "")
        return content.strip()

    def _rate_limit_message(self) -> str:
        """Return OpenAI-compatible rate-limit message.

        Returns:
            str: The rate-limit message.
        """
        return "OpenAI/Local API rate limit reached repeatedly."
