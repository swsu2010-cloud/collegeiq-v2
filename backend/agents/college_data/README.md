# College Data Agent — IPEDS importer

Run from backend with the project's Python 3.13 environment. This administrative CLI runs separately from chat and requires no OpenAI key.

## Validate locally

```sh
uv sync --locked --python 3.13
.venv/bin/python -m agents.college_data.ingest --download --preview data/preview.json
.venv/bin/python -m unittest discover -v
```

The default is a dry run. The download flag fetches missing [NCES IPEDS archives](https://nces.ed.gov/ipeds/datacenter/DataFiles.aspx?gotoReportId=7&rtid=7&year=2023) into data/raw. Omit the flag for offline use. Use --raw with another folder to stage a fresh copy. The reader prefers revised CSV files ending in _RV.csv when present.

## Commit to Supabase

After reviewing the preview, use the existing five-table schema and INGEST_DATABASE_URL in backend/.env with the collegeiq_ingester role and SSL.

```sh
.venv/bin/python -m agents.college_data.ingest --apply
```

The command revalidates the cached archives. It never loads from the preview. One transaction upserts all five tables. Reruns update matching keys and retain rows absent from the batch. No records are deleted. Missing institutions, invalid percentiles, duplicates and inconsistent admissions counts stop the run.

## Coverage

The pilot is pinned to the 2023 release. For current advising, refresh the source release and verify column definitions before use.

| Archive | Interpretation |
|---|---|
| HD2023 | Directory for five exact UNITIDs, including ASU Campus Immersion and Purdue Main Campus |
| ADM2023 | Fall 2023 institutional admissions. Rate equals 100 times admitted divided by applicants. SAT section percentiles remain separate. |
| IC2023_AY | 2023–24 undergraduate tuition and required fees by residency. CHG5AY3 is on-campus room and board for the entering cohort. No net price or aid estimate. |
| C2023_A | 2022–23 completions, first major (MAJORNUM 1), bachelor's degree (AWLEVEL 5), ten exact CIP codes in config.py |

The year on completions is the reporting period's end year. Zero is a reported count. Missing combinations are omitted. Neither implies current availability. The pilot uses one exact code per discipline, so related or differently classified degrees may be excluded.

## Ask the College Data Agent

From backend, configure DATABASE_URL with the collegeiq_reader connection in .env. For chat, set LLM_PROVIDER in backend/.env and supply a key only for hosted providers.

| LLM_PROVIDER | Key | Model setting | Default model |
|---|---|---|---|
| simulated | None | None | Local rules for admissions and tuition |
| ollama | None | OLLAMA_MODEL | qwen3.5:4b |
| openrouter | OPENROUTER_API_KEY | OPENROUTER_MODEL | nvidia/nemotron-3.5-super-vl:free |
| openai | OPENAI_API_KEY | OPENAI_MODEL | gpt-4.1-mini |

Restart the CLI after changing providers. The example configuration uses simulated chat. With no provider configured, the default is local Ollama at 127.0.0.1:11434 with thinking off for college data lookups. OpenAI and OpenRouter use the OpenAI-compatible chat completions interface. There is no automatic fallback. Free routing can vary by request, so use public or synthetic questions for testing. The chat sends questions, recent conversation and retrieved IPEDS data to the configured model.

```sh
.venv/bin/python -m agents.college_data.cli
.venv/bin/python -m agents.college_data.cli "Compare Stanford and Berkeley on tuition and admissions."
```

In interactive mode, use /reset to clear conversation history and /quit to exit. Each session has its own in-memory LangGraph checkpoint. The last four turns are passed to the model. LangChain create_agent manages the model and tool loop. The model receives five read-only tools. Ingestion is separate.

### Chat limits

| Calls | Per question | Per conversation |
|---|---:|---:|
| Model | 3 | 20 |
| Tools across all five lookups | 3 | 20 |

The initial model request and final answer both count. If another call would exceed a limit, middleware ends the turn with a limit message. Use /reset to start a fresh conversation with new counters. These in-memory limits apply independently to each chat. They do not enforce account-wide spending limits.

Hosted models receive a request to disable parallel tool calls and have automatic SDK retries disabled. Ollama uses native tool calling with the same call limits. A comparison tool can run multiple SQL queries in one invocation. Direct CLI lookups bypass the agent and make no model requests.

### Direct lookups without OpenAI

```sh
.venv/bin/python -m agents.college_data.cli --tool get_college_details --args '{"state":"CA"}'
.venv/bin/python -m agents.college_data.cli --tool get_admission_stats --args '{"colleges":["Stanford"]}'
.venv/bin/python -m agents.college_data.cli --tool get_tuition_costs --args '{"colleges":["UCLA"],"residency":"out_state"}'
.venv/bin/python -m agents.college_data.cli --tool get_major_details --args '{"major":"Computer Science"}'
.venv/bin/python -m agents.college_data.cli --tool compare_colleges --args '{"colleges":["Purdue","ASU"],"major":"CS"}'
```

Omitting colleges searches all pilot institutions. Major queries return all requested college and major combinations with null counts for unavailable records. Data is historical. Verify current offerings with the university before applying.
