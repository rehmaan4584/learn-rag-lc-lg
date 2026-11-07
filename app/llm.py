"""Thin wrapper around the Gemini chat model via the google-genai SDK."""

from functools import lru_cache

from google import genai

from app.config import get_settings


class LLMError(RuntimeError):
    """Raised when the language model is not configured or returns nothing."""


@lru_cache(maxsize=1)
def _get_client() -> genai.Client:
    """Create and cache the Gemini client, failing early if no key is set."""
    settings = get_settings()
    if settings.gemini_api_key is None:
        raise LLMError("GEMINI_API_KEY is not configured")
    return genai.Client(api_key=settings.gemini_api_key.get_secret_value())


def generate_text(prompt: str) -> str:
    """Send ``prompt`` to Gemini and return the generated answer text.

    Raises:
        LLMError: If the model is not configured or returns an empty response.
    """
    client = _get_client()
    response = client.models.generate_content(
        model=get_settings().gemini_chat_model,
        contents=prompt,
    )
    if not response.text:
        raise LLMError("The language model returned an empty response")
    return response.text
