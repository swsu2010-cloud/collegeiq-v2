"""Keep the query instruction separate from the major profile documents."""
from embeddings.ollama import DIMENSIONS, MODEL, generate_embeddings

QUERY_PREFIX = (
    "Instruct: Given a high school student's interests, retrieve the most relevant "
    "undergraduate major descriptions.\nQuery: "
)


def embed_interests(interests, *, client=None):
    query = interests.strip()
    if not query or len(query) > 1500:
        raise ValueError("Provide 1–1500 characters of interests.")
    return generate_embeddings([QUERY_PREFIX + query], client=client)[0]
