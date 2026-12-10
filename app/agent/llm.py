"""Thin OpenAI-compatible chat client (Groq by default), configured from environment variables."""
from app import config


class OpenAICompatibleLLM:
    def __init__(self, base_url: str = config.LLM_BASE_URL, api_key: str = config.LLM_API_KEY,
                 model: str = config.LLM_MODEL, timeout: float = config.LLM_TIMEOUT_SECONDS):
        from openai import OpenAI
        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=1)

    def complete(self, system: str, user: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model, temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return (response.choices[0].message.content or "").strip()


def llm_from_env():
    """The configured LLM client, or None (offline mode) when LLM_API_KEY is not set."""
    return OpenAICompatibleLLM() if config.LLM_API_KEY else None
