# Following a CollegeIQ request

**DETAILED and FULL write unredacted content.** Student messages, profile values,
prompts, model replies, tool arguments and results can appear in the terminal
and local files. This includes any personal details or secrets in those values.
Use synthetic students for debugging. Use SUMMARY or disable tracing for real
student conversations. Keep trace files private.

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
records the field, error type, reason and provider. DETAILED and FULL include
the rejected input and validation message for Pydantic errors. Validation
errors appear in `errors.log` when file and graph logging are enabled. Look at
`llm.end` for the original Decision arguments before validation. A
`service.fallback` event with field `clarification` means the orchestrator
ignored malformed optional wording and kept a usable specialist request.
A request that handles the error and asks for clarification ends with status
`recovered`. A `graph.route` source of `profile_pick` or `academic_pick` means
Python handled the answer locally.

Each recorded chat turn emits one `service.follow_up` event in detailed traces.
`displayed` identifies the missing field and whether the wording came from the
router or a local template. `suppressed` explains why no extra question was
appended, including an existing question, a completed profile or the turn limit.
The `graph.route` source `unanswered` marks a standalone reply such as “skip”.
The same profile field stays pending.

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
| I like coding and robotics | Look for `graph.route collect`, `service.direct major search`, the Ollama embedding, cosine search, `rag.matches` and `service.card displayed`. Interest picks alone bypass routing. |
| What majors fit robotics? | The `majors` route delegates to Major Discovery, which can call `search_similar_majors`. |
| What are Stanford CS degree requirements? | CollegeResearchAgent calls `search_college_programs`. Look for the embedding, cosine lookup on `documents` and `document_chunks`, then `rag.retrieval` with passages and source URLs. `rag.augmentation` marks the tool result entering the next model call. The `after_tool` response shows what the model generated. |
| Find my choices button | The service retrieves or reuses evidence and scores candidates directly. `scoring.candidate` shows weights and points. `scoring.ranking` shows the final shortlist and skipped pairs. A chat request for recommendations can instead go through CollegeRecommendationAgent. |

In detailed traces, `service.card displayed` records a card group added to the transcript.
`service.card suppressed` gives the reason when a turn has no cards, such as
`clarification needed`, `no new interests` or `no eligible items`. An accepted
title alone does not establish that there were any eligible results.

The final `request.summary` includes elapsed milliseconds, counts of calls, retrieved chunks, cache hits, and any available usage. Model calls and simulated steps have separate counters. A missing provider measurement makes that total `null`. Cost comes only from provider responses. A recovered request had a failed step but returned normally. Errors count failed operations, so an exception propagating through several layers can contribute more than once.

## Controls

| Setting | Effect |
| --- | --- |
| `DEBUG_ENABLED=false` or `DEBUG_LEVEL=OFF` | Disable tracing. The checked-in template defaults to disabled. |
| `DEBUG_LEVEL=SUMMARY` | Show the route, key operations, errors and totals without prompts or result payloads. |
| `DEBUG_LEVEL=DETAILED` | Show full text for up to ten messages including the newest, and up to three sample rows per query. |
| `DEBUG_LEVEL=FULL` | Include all messages, tool definitions when available, and all returned rows. |
| `DEBUG_AGENTS`, `DEBUG_GRAPH`, `DEBUG_TOOLS`, `DEBUG_LLM` | Set any to `false` to hide that category. Simulated responses follow `DEBUG_LLM`. |
| `DEBUG_PROMPTS=false` | Hide model input messages and definitions. Other events can still contain inputs and results. Use SUMMARY to omit payloads across categories. |
| `DEBUG_EMBEDDINGS`, `DEBUG_DATABASE`, `DEBUG_RAG`, `DEBUG_SCORING` | Control embedding, reader query, retrieval and ranking events independently. Database tracing covers application reads. Ingestion runs separately. |
| `DEBUG_VECTOR_PREVIEW=5` | Show the first five coordinates of the first vector on embedding events. Use 0 to omit the preview. The maximum is 20. Database events include complete SQL parameters, including vectors. |
| `DEBUG_METRICS=false` | Hide usage and aggregate counts. Timings and request status remain. Hiding individual categories leaves their totals available when metrics are on. |
| `DEBUG_LOG_TO_FILE=true` | Also write `backend/logs/collegeiq.log`, `traces.jsonl` and, on failure, `errors.log`. Each file rotates at 5 MB with three backups. The folder is ignored by Git. |

The request boundary is in [Streamlit submit](../../frontend/app.py) and the [service](../services/collegeiq.py). [Callbacks](callbacks.py) observe chat and LangChain tools. [Reader tracing](database.py) captures the query and rows during the existing read. The [formatter](formatter.py) writes console and file output.
