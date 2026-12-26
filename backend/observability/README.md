# Following a CollegeIQ request

To see an offline trace, run this from the repository root. It uses simulated chat and an in-memory SQLite fixture with synthetic values. No API keys, Ollama process or Supabase connection are needed.

```sh
cd backend
DEBUG_ENABLED=true DEBUG_LEVEL=DETAILED DEBUG_LOG_TO_FILE=false LLM_PROVIDER=simulated \
  .venv/bin/python -m unittest tests.test_simulated.SimulatedChatTests.test_data_and_major_questions_do_not_fill_profile
```

For Streamlit, set `DEBUG_ENABLED=true` and `DEBUG_LEVEL=DETAILED` in `backend/.env`. Start the app as usual and watch the terminal running Streamlit. Environment variables override the file. Tracing never changes the configured provider. To try simulated chat for one launch, run these commands from the repository root.

```sh
cd frontend
LLM_PROVIDER=simulated DEBUG_ENABLED=true ../backend/.venv/bin/streamlit run app.py --server.address 127.0.0.1
```

In the app, simulated chat still uses the configured database and Ollama for searches that need them. Normal hosted chat can use credits. Tracing adds no model calls or database queries.

## Reading the output

For invalid profile answers and routing decisions, `graph.validation_error`
records the field, error type, reason and provider without the rejected value.
The event appears in `errors.log` when file and graph logging are enabled.
A request that handles the error and asks for clarification ends with status
`recovered`. A `graph.route` source of `profile_pick` or `academic_pick` means
Python handled the answer locally.

For card headings in detailed traces, follow `llm.end` for the generated text,
then `service.title` for validation and selection. Rejections include a reason.
The `selected` event includes the heading and its source, which can be
`specialist`, `router`, `direct`, `cache` or `fallback`. A `service.error` named
`tool result decoding` identifies a skipped tool result and counts toward the
request's error total. The error event omits the raw payload.

For OpenRouter, `llm.start` reports the selected model and token limit plus `reasoning_effort` for INTELLECT-4 or `think_mode` for Nemotron 3.5 Super VL and Gemma. These are requested settings. The provider may return usage and an upstream provider name on `llm.end`. On failure, `llm.error` records a safe description, category and source alongside any reported HTTP status and rate-limit fields. A numeric `retry_after` is in seconds. A date is shown in ISO format. A remaining count is scoped to the reported limit and may refer to a minute or a day. If there is insufficient evidence, the source is `unknown`. Raw provider error bodies and headers are never logged.

Each event starts with a UTC timestamp, request ID and step number. Match start and end events by category and call number. Nested actions share one request ID, while successive turns share a random session ID. The terminal uses stderr so CLI results remain available on stdout.

| Question or action | Events to follow |
| --- | --- |
| What was Stanford’s fall 2023 acceptance rate? | `graph.route data` delegates to CollegeDataAgent. Look for `tools.start get_admission_stats`, the SQL joining the college and admissions tables, returned rows, the tool result, then the model response. |
| I like coding and robotics | The majors route can call `search_similar_majors`. Check the catalog validation, Ollama input and vector preview, then the cosine query on `majors` and `rag.matches`. Selecting interest chips alone uses direct search and skips chat routing. |
| What are Stanford CS degree requirements? | CollegeResearchAgent calls `search_college_programs`. Look for the embedding, cosine lookup on `documents` and `document_chunks`, then `rag.retrieval` with passages and source URLs. `rag.augmentation` marks the tool result entering the next model call. The `after_tool` response shows what the model generated. |
| Find my choices button | The service retrieves or reuses evidence and scores candidates directly. `scoring.candidate` shows weights and points. `scoring.ranking` shows the final shortlist and skipped pairs. A chat request for recommendations can instead go through CollegeRecommendationAgent. |

The final `request.summary` includes elapsed milliseconds, counts of calls, retrieved chunks, cache hits, and any available usage. Model calls and simulated steps have separate counters. A missing provider measurement makes that total `null`. Cost comes only from provider responses. A recovered request had a failed step but returned normally. Errors count failed operations, so an exception propagating through several layers can contribute more than once.

## Controls

| Setting | Effect |
| --- | --- |
| `DEBUG_ENABLED=false` or `DEBUG_LEVEL=OFF` | Disable tracing. The checked-in template defaults to disabled. |
| `DEBUG_LEVEL=SUMMARY` | Show the route, key operations, errors and totals without prompts or result payloads. |
| `DEBUG_LEVEL=DETAILED` | Show filtered previews, up to ten messages including the newest, and up to three sample rows per query. |
| `DEBUG_LEVEL=FULL` | Include longer text, all messages, tool definitions when available, and all returned rows. Use synthetic data only. |
| `DEBUG_AGENTS`, `DEBUG_GRAPH`, `DEBUG_TOOLS`, `DEBUG_LLM` | Set any to `false` to hide that category. Simulated responses follow `DEBUG_LLM`. |
| `DEBUG_PROMPTS=false` | Hide model input messages and definitions. Other events can still contain inputs and results. Use SUMMARY to omit payloads across categories. |
| `DEBUG_EMBEDDINGS`, `DEBUG_DATABASE`, `DEBUG_RAG`, `DEBUG_SCORING` | Control embedding, reader query, retrieval and ranking events independently. Database tracing covers application reads. Ingestion runs separately. |
| `DEBUG_VECTOR_PREVIEW=5` | Show the first five coordinates of the first vector. Use 0 to omit coordinates. The maximum is 20. SQL parameters use a placeholder for vectors. |
| `DEBUG_METRICS=false` | Hide usage and aggregate counts. Timings and request status remain. Hiding individual categories leaves their totals available when metrics are on. |
| `DEBUG_LOG_TO_FILE=true` | Also write `backend/logs/collegeiq.log`, `traces.jsonl` and, on failure, `errors.log`. Each file rotates at 5 MB with three backups. The folder is ignored by Git. |

Use SUMMARY for real student conversations. The tracer filters known credentials, private reasoning fields, contact patterns and sensitive profile fields before writing. Free text and generated replies can still contain personal details. Avoid sharing detailed traces, and leave file output off unless needed.

The request boundary is in [Streamlit submit](../../frontend/app.py) and the [service](../services/collegeiq.py). [Callbacks](callbacks.py) observe chat and LangChain tools. [Reader tracing](database.py) captures the query and rows during the existing read. [Redaction](redaction.py) runs before [console and file output](formatter.py).
