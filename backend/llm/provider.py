"""Select a single chat provider per agent, with no automatic paid fallback."""
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from database.connection import setting


class ProviderConfigError(ValueError):
    pass


def provider_name():
    return (setting("LLM_PROVIDER") or "ollama").strip().lower()


def ollama_model():
    model = (setting("OLLAMA_MODEL") or "qwen3.5:4b").strip()
    if not model or "cloud" in model.lower() or "/" in model:
        raise ProviderConfigError("Choose a locally installed Ollama model with thinking support.")
    return model


def create_model():
    provider = provider_name()
    if provider == "simulated":
        from .simulated import SimulatedChat
        return SimulatedChat()
    if provider == "ollama":
        return ChatOllama(
            model=ollama_model(),
            base_url="http://127.0.0.1:11434",
            reasoning=True,
            # Keep the thinking pass bounded, including when a tool is selected.
            temperature=0.6,
            num_ctx=8192,
            num_predict=2048,
            client_kwargs={"timeout": 180, "trust_env": False, "follow_redirects": False},
        )
    if provider == "openrouter":
        base_url = "https://openrouter.ai/api/v1"
        default_model = "openrouter/free"
    elif provider == "openai":
        base_url = "https://api.openai.com/v1"
        default_model = "gpt-4.1-mini"
    else:
        raise ProviderConfigError("Set LLM_PROVIDER to simulated, ollama, openrouter or openai.")

    key_name = provider.upper() + "_API_KEY"
    key = setting(key_name)
    if not key:
        raise ProviderConfigError(f"Set {key_name} in backend/.env.")
    return ChatOpenAI(
        model=setting(provider.upper() + "_MODEL") or default_model,
        base_url=base_url,
        api_key=key,
        use_responses_api=False,
        temperature=0,
        timeout=45,
        max_retries=0,
    )
