"""Local-only embedding client. No proxy, redirect or cloud fallback."""
import json
from http.client import HTTPConnection, HTTPException
from math import isfinite
from observability.tracer import current, span

MODEL = "qwen3-embedding:0.6b"
DIMENSIONS = 1024


def embed(*, model, input):
    connection = HTTPConnection("127.0.0.1", 11434, timeout=90)
    try:
        connection.request("POST", "/api/embed", json.dumps({
            "model": model, "input": input, "truncate": False,
        }), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Ollama HTTP {response.status}. Check ollama pull {MODEL}.")
        return json.load(response)
    except (HTTPException, OSError, json.JSONDecodeError) as exc:
        raise ValueError("Local embedding service unavailable. Start Ollama on port 11434.") from exc
    finally:
        connection.close()


def validate_vectors(vectors, count):
    if not isinstance(vectors, list) or len(vectors) != count:
        raise ValueError("Incomplete embedding batch.")
    for v in vectors:
        if (not isinstance(v, list) or len(v) != DIMENSIONS or not any(v)
                or not all(type(x) in (float, int) and isfinite(x) for x in v)):
            raise ValueError("Invalid embedding vector.")
    return vectors


def generate_embeddings(texts, *, client=None):
    if not texts or any(not t.strip() or len(t) > 2000 for t in texts):
        raise ValueError("Use nonempty descriptions up to 2000 characters.")
    with span("embeddings", MODEL, endpoint="injected client" if client else "127.0.0.1:11434/api/embed",
              embedding_input=texts, count=len(texts)) as output:
        response = (client or embed)(model=MODEL, input=texts)
        if not isinstance(response, dict) or response.get("model") != MODEL:
            raise ValueError("Unexpected embedding model.")
        vectors = validate_vectors(response.get("embeddings"), len(texts))
        if trace := current():
            tokens = response.get("prompt_eval_count")
            with trace.lock:
                trace.metrics.add(embedding_tokens=tokens)
            output.update(dimensions=DIMENSIONS, count=len(vectors), preview=vectors[0][:trace.preview])
            if "metrics" in trace.enabled:
                output["embedding_tokens"] = tokens
        return vectors
