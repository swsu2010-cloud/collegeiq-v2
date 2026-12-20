# College Recommendation Agent

From the backend directory with Ollama running and DATABASE_URL configured for the Supabase reader, run

```sh
.venv/bin/python -m agents.college_recommendation.cli "Programming and machine learning" \
  --residency CA --preferred-state CA --budget 40000 \
  --academic-preferences "Undergraduate research"
```

Repeat --preferred-state for multiple US states. The CLI returns JSON without using a chat API.
The separate CollegeRecommendationAgent.ask interface uses the configured chat model and
the shared LangChain call limits. Session history stays in memory.

The ranking tool retrieves three majors, compares IPEDS details across the five campuses,
and retrieves official passages for each discipline. It keeps the highest scoring pair
per school and returns up to three schools. Ties use college then discipline name.
Missing evidence, location or required pricing can reduce the shortlist. Check skipped_missing_data.

The default weights in tools/scoring.py are 40 for interest similarity, 20 for the
strongest passage similarity, 25 for affordability and 15 for a preferred state.
Cosine similarities are clipped to [0,1]. The academic query defaults to interests.
The formula redistributes omitted budget and location weights proportionally.
Scores are exploratory. Passage similarity measures relevance of available text,
which varies in coverage across programs. Related programs are identified separately.

The annual budget covers 2023–24 tuition and fees before aid. At or below the target
earns full affordability points. Above it, points scale by budget divided by price.
State of residence approximates eligibility. Unknown residency uses the higher rate.
Fall 2023 admission rates are informational only.
