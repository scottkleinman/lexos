"""__init__.py.

Client and function for labelling topics using various LLM providers.

Last Updated: 12 December, 2026
Last Tested: 12 December, 2026
"""

import time
from abc import ABC, abstractmethod
from typing import Any, Optional, TypedDict

import requests
from pydantic import BaseModel, Field, model_validator
from tqdm.auto import tqdm

from lexos.util import ensure_list


class LLMLabelingError(Exception):
    """Error raised when a provider call for topic labeling fails."""

    def __init__(
        self,
        message: str,
        provider: str,
        status_code: Optional[int] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        """Initialize the LLMLabelingError with message, provider, status code, and cause.

        Args:
            message (str): Error message describing the failure.
            provider (str): Name of the LLM provider.
            status_code (Optional[int], optional): HTTP status code if available. Defaults to None.
            cause (Optional[BaseException], optional): Original exception causing the failure. Defaults to None.
        """
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.cause = cause


class RequestSpec(TypedDict, total=False):
    """HTTP request specification for provider-specific calls."""

    url: str
    headers: dict[str, str]
    payload: dict[str, Any]
    allow_redirects: bool


class TopicLabelerClient(BaseModel, ABC):
    """Client for the topic labeler function."""

    model: str = Field(..., description="The specific model to use from the provider.")
    api_key: Optional[str] = Field(
        None, description="API key for the LLM provider, if required."
    )
    base_url: Optional[str] = Field(
        None,
        description="Base URL for the LLM provider's API.",
    )
    n_terms: Optional[int] = Field(
        15, description="Number of top terms to consider from the topic model cluster."
    )
    temperature: Optional[float] = Field(
        0.1, description="Default to low creativity for clean labeling."
    )
    max_tokens: Optional[int] = Field(
        50, description="Default to short, concise outputs."
    )
    documents_snippet: Optional[str] = Field(
        None, description="Optional snippet of contextual context from the documents."
    )
    prompt: Optional[str] = Field(
        None, description="Optional custom prompt to override the default prompt."
    )
    include_reasoning: Optional[bool] = Field(
        False,
        description="Whether to request reasoning (thinking) from models that support it.",
    )
    timeout: Optional[int] = Field(
        120, description="Timeout in seconds for API requests to the LLM provider."
    )
    max_retries: Optional[int] = Field(
        5,
        description="Maximum number of retries for API requests in case of rate limiting.",
    )

    @model_validator(mode="after")
    def check_api_auth(self) -> "TopicLabelerClient":
        """Ensures either an api_key or a base_url is provided.

        Returns:
            TopicLabelerClient: The validated client instance.
        """
        if not self.api_key and not self.base_url:
            raise ValueError("Either 'api_key' or 'base_url' must be provided.")
        return self

    def _create_prompt(self, top_words: list[str]) -> str:
        """Creates the prompt for the topic labeler based on the top words and configuration.

        Args:
            top_words (list[str]): The list of top words from the topic model cluster.

        Returns:
            str: The constructed prompt string.
        """
        if self.prompt is None:
            prompt = (
                f"Analyze the following high-frequency words from a topic model cluster:\n"
                f"Words: {', '.join(top_words)}\n"
            )
            if self.documents_snippet:
                prompt += f"Contextual context snippet: {self.documents_snippet}\n\n"
            prompt += (
                "Provide 1 concise, clear title/label (3-5 words max) summarizing this topic. "
                "Return ONLY the plain text label without any preamble or quotes."
            )
        else:
            prompt = self.prompt
            prompt += f"\nWords: {', '.join(top_words)}"
            if self.documents_snippet:
                prompt += f"\nContextual context snippet: {self.documents_snippet}"
        return prompt

    @abstractmethod
    def _build_request(self, prompt: str) -> RequestSpec:
        """Build provider-specific URL, headers, and payload.

        Args:
            prompt (str): The prompt text to send to the LLM provider.

        Returns:
            RequestSpec: The request specification for the LLM provider.
        """

    @abstractmethod
    def _parse_response(self, response_json: dict[str, Any]) -> str:
        """Parse provider-specific JSON into a topic label.

        Args:
            response_json (dict[str, Any]): The JSON response from the LLM provider.

        Returns:
            str: The extracted topic label.
        """

    def _rate_limit_message(self) -> str:
        """Return provider-specific message for exhausted 429 retries.

        Returns:
            str: The rate-limit message for the provider.
        """
        return "API rate limit reached repeatedly."

    def _call_api(self, prompt: str) -> str:
        """Call an API endpoint with retry logic and provider-specific parsing.

        Args:
            prompt (str): The prompt text to send to the LLM provider.

        Returns:
            str: The extracted topic label from the provider's response.
        """
        request = self._build_request(prompt)
        response_json = self._post_with_retry(
            url=request["url"],
            headers=request["headers"],
            payload=request["payload"],
            allow_redirects=request.get("allow_redirects", True),
        )
        return self._parse_response(response_json)

    def _post_with_retry(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        allow_redirects: bool = True,
    ) -> dict[str, Any]:
        """POST JSON payload and retry for transport failures or rate limits.

        Args:
            url (str): The API endpoint URL.
            headers (dict[str, str]): The HTTP headers to include in the request.
            payload (dict[str, Any]): The JSON payload to send in the request body.
            allow_redirects (bool, optional): Whether to allow HTTP redirects. Defaults to True.

        Returns:
            dict[str, Any]: The JSON response from the API.
        """
        retries = max(1, self.max_retries or 1)
        delay = 2.0

        for attempt in range(retries):
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                    allow_redirects=allow_redirects,
                )
            except requests.exceptions.RequestException as exc:
                if attempt == retries - 1:
                    self._raise_request_error(exc)
                delay = self._sleep_and_backoff(delay)
                continue

            if response.status_code == 429:
                if attempt == retries - 1:
                    raise LLMLabelingError(
                        self._rate_limit_message(),
                        provider=self.__class__.__name__,
                        status_code=response.status_code,
                    )
                print(f"\n[Rate Limited] Provider busy. Retrying in {delay}s...")
                delay = self._sleep_and_backoff(delay)
                continue

            try:
                response.raise_for_status()
            except requests.exceptions.RequestException as exc:
                if attempt == retries - 1:
                    self._raise_request_error(exc)
                delay = self._sleep_and_backoff(delay)
                continue
            return response.json()

        raise RuntimeError("Unreachable retry state.")

    def _raise_request_error(self, exc: requests.exceptions.RequestException) -> None:
        """Raise a typed request error with provider and status metadata.

        Args:
            exc (requests.exceptions.RequestException): The exception raised during the HTTP request.

        Raises:
            LLMLabelingError: Raised with provider and status metadata when the request fails.
        """
        status_code = exc.response.status_code if exc.response is not None else None
        raise LLMLabelingError(
            f"Topic labeling request failed: {exc}",
            provider=self.__class__.__name__,
            status_code=status_code,
            cause=exc,
        ) from exc

    def _sleep_and_backoff(self, delay: float) -> float:
        """Sleep for the current delay and return the next retry delay.

        Args:
            delay (float): The current delay before retrying the request.

        Returns:
            float: The next retry delay, typically doubled from the current delay.
        """
        time.sleep(delay)
        return delay * 2

    def generate_label(self, top_words: list[str]) -> str:
        """Sends a structured prompt to the selected model provider.

        Args:
            top_words (list[str]): List of high-frequency words from a topic model cluster.

        Returns:
            str: The generated label for the topic.
        """
        return self._call_api(self._create_prompt(top_words))

    def generate_labels(self, topics_top_words: list[list[str]]) -> list[str]:
        """Generate labels for multiple topic keyword lists.

        Args:
            topics_top_words (list[list[str]]): A list of topic keyword lists.

        Returns:
            list[str]: A list of generated labels corresponding to each topic.
        """
        return [self.generate_label(top_words) for top_words in topics_top_words]


def label_mallet_topics(
    topic_keys_path: str,
    client: TopicLabelerClient,
    topic_nums: Optional[int | list[int]] = None,
) -> dict[int, str]:
    """Parses Mallet's output topic keys file and assigns AI labels.

    Args:
        topic_keys_path: Path to the Mallet output file (usually `topic_keys.txt`)
        client: TopicLabelerClient instance containing provider, model, api_key, and base_url
        topic_nums: Optional list of topic numbers to label. If None, all topics will be labeled.

    Returns:
        A dictionary mapping topic IDs to their generated labels.
    """
    topic_labels = {}
    topic_nums = ensure_list(topic_nums) if topic_nums is not None else None

    # Read the file lines first to count them for the progress bar
    with open(topic_keys_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    if not topic_nums or len(topic_nums) == 0:
        total = len(lines)
    else:
        total = len(topic_nums)

    pbar = tqdm(lines, total=total, desc="Labeling Topics", unit="Topic", leave=True)
    for line in pbar:
        # Mallet topic keys format: [topic_id] [weight] [word1] [word2] ...
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            topic_id = int(parts[0])
            if topic_nums is not None and topic_id not in topic_nums:
                continue

            # Update postfix instead of description to keep a single line
            pbar.set_postfix({"Topic": topic_id})

            # Grab top n_terms keywords representing the cluster
            top_words = parts[2].split(" ")[: client.n_terms]

            # Fetch generated label from LLM
            try:
                label = client.generate_label(top_words=top_words)
                topic_labels[topic_id] = label.strip('"').strip("'").replace("\\", "")
            except Exception as e:
                # Fallback gracefully to old index notation if an API error occurs
                topic_labels[topic_id] = f"Topic {topic_id} (Labelling failed: {e})"

    return topic_labels


def create_topic_labeler_client(
    provider: str, **client_kwargs: Any
) -> TopicLabelerClient:
    """Create a client from a registered provider name.

    Args:
        provider (str): The name of the registered provider to create a client for.
        **client_kwargs: Additional keyword arguments to pass to the client constructor.

    Returns:
        TopicLabelerClient: An instance of the requested topic labeler client.

    """
    from lexos.topic_modeling.mallet.llm_labeler.factory import (
        create_topic_labeler_client,
    )

    return create_topic_labeler_client(provider, **client_kwargs)


def register_provider(name: str, client_cls: type[TopicLabelerClient]) -> None:
    """Register or replace a topic labeler provider.

    Args:
        name (str): The name of the provider to register or replace.
        client_cls (type[TopicLabelerClient]): The client class to associate with the provider.
    """
    from lexos.topic_modeling.mallet.llm_labeler.factory import register_provider

    register_provider(name, client_cls)


def get_registered_providers() -> tuple[str, ...]:
    """Return all currently registered provider names.

    Returns:
        tuple[str, ...]: A tuple containing the names of all registered providers.
    """
    from lexos.topic_modeling.mallet.llm_labeler.factory import get_registered_providers

    return get_registered_providers()


__all__ = [
    "LLMLabelingError",
    "RequestSpec",
    "TopicLabelerClient",
    "create_topic_labeler_client",
    "get_registered_providers",
    "label_mallet_topics",
    "register_provider",
]
