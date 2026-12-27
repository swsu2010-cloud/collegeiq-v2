"""Select a single chat provider per agent, with no automatic paid fallback."""
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from database.connection import setting
from .capabilities import DEFAULT_MODEL, MODELS

OPENROUTER_URL = "https://openrouter.ai/api/v1"


class ProviderConfigError(ValueError):
    pass


class OpenRouterChat(ChatOpenAI):
    """Adapt the shared tool bindings without changing the router or its schema."""

    def bind_tools(self, tools, **kwargs):
        if MODELS[self.model_name].parallel_tool_calls:
            kwargs["parallel_tool_calls"] = False
        else:
            kwargs.pop("parallel_tool_calls", None)
        return super().bind_tools(tools, **kwargs)

    def _create_chat_result(self, response, generation_info=None):
        # LangChain normally drops OpenRouter's upstream provider field.
        result = super()._create_chat_result(response, generation_info)
        upstream = response.get("provider") if isinstance(response, dict) else getattr(response, "provider", None)
        if upstream and result.llm_output is not None:
            result.llm_output["upstream_provider"] = upstream
        return result


def provider_name():
    return (setting("LLM_PROVIDER") or "ollama").strip().lower()


def ollama_model():
    model = (setting("OLLAMA_MODEL") or "qwen3.5:4b").strip()
    if not model or "cloud" in model.lower() or "/" in model:
        raise ProviderConfigError("Choose a locally installed Ollama model with thinking support.")
    return model


def ollama_options(thinking=False):
    return {
        "num_ctx": 8192,
        "num_predict": 2048 if thinking else 1024,
        "temperature": 0.6 if thinking else 0.1,
    }


def openrouter_model():
    name = (setting("OPENROUTER_MODEL") or DEFAULT_MODEL).strip()
    if name not in MODELS:
        raise ProviderConfigError("Set OPENROUTER_MODEL to one of " + ", ".join(MODELS))
    return name


def openrouter_options(model_name, *, thinking=False, tokens=1024):
    """Use the same free-only routing policy even when overriding generation settings."""
    return {
        "max_tokens": tokens,
        "extra_body": {
            "provider": {"require_parameters": True, "data_collection": "allow",
                         "allow_fallbacks": False},
            "reasoning": MODELS[model_name].reasoning(thinking),
        },
    }


def is_openrouter(model):
    return getattr(model, "openai_api_base", None) == OPENROUTER_URL


def create_model():
    provider = provider_name()
    if provider == "simulated":
        from .simulated import SimulatedChat
        return SimulatedChat()
    if provider == "ollama":
        return ChatOllama(
            model=ollama_model(),
            base_url="http://127.0.0.1:11434",
            reasoning=False,
            **ollama_options(),
            client_kwargs={"timeout": 180, "trust_env": False, "follow_redirects": False},
        )
    if provider == "openrouter":
        base_url = OPENROUTER_URL
        name = openrouter_model()
        chat_class = OpenRouterChat
    elif provider == "openai":
        base_url = "https://api.openai.com/v1"
        name = setting("OPENAI_MODEL") or "gpt-4.1-mini"
        chat_class = ChatOpenAI
    else:
        raise ProviderConfigError("Set LLM_PROVIDER to simulated, ollama, openrouter or openai.")

    key_name = provider.upper() + "_API_KEY"
    key = setting(key_name)
    if not key:
        raise ProviderConfigError(f"Set {key_name} in backend/.env.")
    return chat_class(
        model=name,
        base_url=base_url,
        api_key=key,
        use_responses_api=False,
        temperature=0,
        timeout=45,
        max_retries=0,
        **(openrouter_options(name) if provider == "openrouter" else {}),
    )
