"""Project OpenRouter failures onto safe fields. Never display upstream payloads."""
from collections.abc import Mapping
from email.utils import parsedate_to_datetime


_STATUS = {
    400: ("invalid_request", "The provider rejected the request format or parameters."),
    401: ("authentication", "OpenRouter did not accept the API key."),
    402: ("credits", "OpenRouter reported insufficient credits or a spending limit."),
    403: ("access_denied", "Access to this request was denied."),
    404: ("unavailable", "No compatible free chat endpoint was found."),
    408: ("timeout", "The provider timed out."),
    429: ("rate_limit", "The free chat model reached a request limit."),
    502: ("upstream_error", "The upstream provider failed to return a valid response."),
    503: ("unavailable", "No compatible chat provider is currently available."),
    504: ("timeout", "The provider timed out."),
}


def provider_label(value):
    # Only known public provider names can reach the logs.
    if isinstance(value, str):
        return {"nvidia": "NVIDIA", "primeintellect": "PrimeIntellect", "googleaistudio": "Google AI Studio"}.get(
            value.casefold().replace(" ", "").replace("-", ""))
    return None


def _mapping(value):
    return value if isinstance(value, Mapping) else {}


def _limit_headers(headers):
    fields = {}
    for key, value in _mapping(headers).items():
        name = str(key).lower()
        field = {"retry-after": "retry_after", "x-ratelimit-remaining": "rate_limit_remaining",
                 "x-ratelimit-limit": "rate_limit_limit", "x-ratelimit-reset": "rate_limit_reset"}.get(name)
        if not field or not isinstance(value, (str, int)):
            continue
        text = str(value).strip()
        if text.isascii() and text.isdecimal() and len(text) <= 16:
            fields[field] = int(text)
        elif field == "retry_after" and len(text) < 64:
            try:
                fields[field] = parsedate_to_datetime(text).isoformat()
            except (ValueError, TypeError, OverflowError):
                pass
    return fields


def error_details(error):
    """Read SDK status, metadata and selected headers without echoing user text."""
    status = getattr(error, "status_code", None)
    body = _mapping(getattr(error, "body", None))
    body = _mapping(body.get("error", body))
    meta = _mapping(body.get("metadata"))
    upstream = provider_label(meta.get("provider_name"))
    headers = _limit_headers(meta.get("headers"))
    headers.update(_limit_headers(getattr(getattr(error, "response", None), "headers", None)))
    category, description = _STATUS.get(status, ("provider_error", "The chat request failed."))
    source = "unknown"
    message = body.get("message")
    text = message.lower() if isinstance(message, str) else ""
    if meta.get("limit_source") == "openrouter_guardrail_rate_limit":
        source, description = "openrouter", "An OpenRouter capacity limit was reached."
    elif status == 429 and (meta.get("provider_code") or "rate-limited upstream" in text):
        source, description = "upstream", "The upstream provider is rate-limiting requests."
    elif status == 429 and "free-models-per-day" in text:
        source, description = "openrouter", "The daily free-model request limit was reached."
    elif status == 429 and "free-models-per-min" in text:
        source, description = "openrouter", "The free-model request limit per minute was reached."
    elif status == 404 and ("data policy" in text or "privacy" in text):
        source, description = "openrouter", "No endpoint matched the configured privacy policy."
    elif status == 404 and "parameter" in text:
        source, description = "openrouter", "No endpoint supported all required parameters."
    if upstream:
        headers["upstream_provider"] = upstream
    return dict(error_category=category, error_message=description, error_source=source, **headers)
