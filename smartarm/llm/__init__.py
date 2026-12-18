"""The language-model interface (row 2.1): one client, any OpenAI-compatible provider, chosen by config."""
from .client import LLMClient, LLMError, Provider, Reply, StubClient, load_env, provider_from_config

__all__ = ["LLMClient", "LLMError", "Provider", "Reply", "StubClient", "load_env", "provider_from_config"]
