# Undergraduate research across five universities

Run from backend with Ollama serving qwen3-embedding:0.6b locally. The CS registry in sources.py maps 12 public Stanford, Berkeley, UCLA, Purdue and ASU pages to their campus UNITIDs and Computer Science CIP 11.0701. For compatibility, all schools use the existing data/stanford-cs cache directory. The registry excludes the UCLA CS research placeholder.

## Retrieval without a chat model

```sh
.venv/bin/python -m agents.college_research.cli --supabase "What research opportunities are available?"
.venv/bin/python -m agents.college_research.cli --supabase --school ucla --school purdue "How can I find a lab?"
.venv/bin/python -m agents.college_research.cli --school stanford "What are the honors requirements?"
```

Without --supabase the CLI searches the cached local index. Repeat --school to select a subset of stanford, berkeley, ucla, purdue and asu. Without a filter it searches every school. A single-school query returns up to five passages. Multi-school queries return up to two passages per selected school using the same locally generated query vector. Results are grouped by university. School selection for direct retrieval is explicit, regardless of names in the question.

## Ingestion and validation

```sh
.venv/bin/python -m agents.college_research.ingest --download
.venv/bin/python -m tests.evaluate_research
.venv/bin/python -m agents.college_research.ingest --apply --verify
.venv/bin/python -m tests.evaluate_research --supabase
```

Use --download for missing pages or --refresh to fetch again. Both check site crawl policies. Use --school to restrict ingestion. LangChain splits sections into chunks up to 900 characters with up to 120 characters of overlap. Local embeddings include the school, page title and section. Cached vectors are reused for unchanged revisions.

Migration 005 requires the existing IPEDS institutions, majors, pgvector and roles. The --apply option writes one transaction with the ingester role. Search joins only the current document revision. The --verify flag reads back metadata, text and vectors through the reader role. The evaluator checks 12 source and phrase matches plus five-school coverage.

## Limitations

The pages cover selected topics. Berkeley focuses on the CS BA and ASU degree requirements cover Tempe. UCLA's requirements page is an admissions overview. UCLA Samueli and ASU Fulton research pages are engineering-wide. HTML extraction excludes diagrams and linked catalogs. Check official sources before advising students.

The optional --chat command uses Supabase and the configured chat provider and may incur API charges. Include the desired schools in the chat question. Automated tests mock the chat model.

## Additional program pages

The [program registry](programs.json) contains one official page per campus for each of the other nine disciplines. The discipline's CIP code is a retrieval filter. A related program can have a different degree name or be a concentration. The field related_program carries that label and must be displayed when present. UCLA Statistics and Data Science evidence covers transfer preparation only. Some sources cover a department or a group of majors. Confirm requirements for the student's campus, admission route and catalog year.

Run from backend. Omit --programs for the original Computer Science collection. Omit --major on a direct lookup to default to Computer Science.

```sh
.venv/bin/python -m agents.college_research.ingest --programs --download
.venv/bin/python -m tests.evaluate_programs
.venv/bin/python -m agents.college_research.ingest --programs --apply --verify
.venv/bin/python -m tests.evaluate_programs --supabase
.venv/bin/python -m agents.college_research.cli --supabase --major "Data Science" --school stanford --school berkeley "Which courses cover programming?"
```

The additional evaluator checks 45 school and discipline filters and six targeted evidence queries. These checks measure attribution and passage retrieval. They do not assess conversational answers or establish that an exact degree exists.
