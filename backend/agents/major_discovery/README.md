# Major Discovery Agent

Run these commands from backend with the project's Python environment. The ten CollegeIQ profiles in data/majors.json are original exploration material linked by IPEDS CIP codes. They describe broad disciplines. They do not establish program availability or career eligibility.

## Explore offline

```sh
.venv/bin/python -m agents.major_discovery.ingest
.venv/bin/python -m agents.major_discovery.cli --details "Data Science"
.venv/bin/python -m agents.major_discovery.cli --compare "Computer Science" "Electrical Engineering"
.venv/bin/python -m unittest discover
```

These commands need no credentials and make no external requests. Tests use synthetic vectors and a local cosine function.

## Local embeddings and automatic upload

Run Ollama on 127.0.0.1 port 11434 and install the model once with `ollama pull qwen3-embedding:0.6b`. Embeddings use only the local Ollama endpoint. No embedding API key is needed.

For Supabase, the majors table must contain the ten IPEDS rows and a 1024-dimensional vector column. On a new database, apply migrations 001–004 in order. Migration 004 refuses to resize a populated vector column. Set INGEST_DATABASE_URL and DATABASE_URL in backend/.env for the writer and reader respectively.

From backend, run the following command to generate missing or changed embeddings, upload the profiles and verify committed data.

```sh
.venv/bin/python -m agents.major_discovery.ingest --apply --verify
```

The importer compares profile fields, model name and content hashes before embedding. It updates existing rows by CIP code and name in one transaction. Verification is a separate read after commit and checks that all ten vectors are distinct, finite, nonzero and 1024-dimensional. Use --verify alone to check stored data without generating anything.

## Search

```sh
.venv/bin/python -m agents.major_discovery.cli --match "I like wiring sensors and programming robots"
.venv/bin/python -m agents.major_discovery.cli --local-match "I like wiring sensors and programming robots"
.venv/bin/python -m tests.evaluate_local_majors
```

The first command embeds the interests locally and sends the vector to Supabase for exact cosine search. The second uses a separate local cache in backend/data/major_vectors.json. The last command checks 20 synthetic examples locally. Neither search mode invokes a chat model. Similarity is a ranking signal, not an admissions probability.

## Optional chat

The --chat option sends messages and tool results to the configured chat provider and can consume API credits. Use /reset to clear the session or /quit to exit. The runtime limits chat and tool calls separately to three per turn and twenty per conversation.
