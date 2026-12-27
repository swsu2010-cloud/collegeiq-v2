# CollegeIQ

CollegeIQ helps high school juniors turn their interests, academic goals, tuition budget, residency and preferred states into a shortlist of up to three colleges and majors. The pilot covers five universities and ten disciplines.

## Getting started

Follow the [Streamlit setup guide](frontend/README.md). For a new checkout, copy `backend/.env.example` to `backend/.env` and configure the database connection locally. The template uses simulated chat. Search and ranking still need a populated Supabase database and local Ollama embeddings.

Use the [local tracing guide](backend/observability/README.md) to follow a turn through the orchestrator, model, tools, database and response. It includes an offline example.

## Architecture

The [conversation orchestrator](backend/agents/conversation_orchestrator/README.md) routes questions to four specialists.

| Agent | Role |
| --- | --- |
| [Major Discovery](backend/agents/major_discovery/README.md) | Matches interests to majors using vector similarity. |
| [College Data](backend/agents/college_data/README.md) | Queries IPEDS tuition, admissions and degree completion records. |
| [College Research](backend/agents/college_research/README.md) | Retrieves passages from university pages for answers with citations. |
| [College Recommendation](backend/agents/college_recommendation/README.md) | Combines program evidence, costs and preferences to rank college and major pairs. |

The [database migrations](backend/database/migrations) define the PostgreSQL tables, pgvector columns and roles. The app uses a read-only connection. Ingestion runs separately.

See the [two-page project overview](submission/CollegeIQ-Maven.pdf) for a sample student journey and the scoring breakdown. Admission rates provide historical context. The fit score does not predict admission.
