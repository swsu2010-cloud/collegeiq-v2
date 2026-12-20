# CollegeIQ

Run these commands from the project root. Starting from the frontend directory loads its Streamlit theme.

```sh
cd backend
uv sync --extra frontend
cd ../frontend
../backend/.venv/bin/streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. Use the existing backend/.env for the reader database and chat provider. The frontend never needs the ingester role. Interest matching and ranking use the existing local Ollama embedding model and Supabase indexes.

- On the first turn, select interests, type a message, or combine both. Press the up arrow or Enter. Interest selections alone use local matching. Typed messages go to the configured chat provider. After the first turn, use the text box for follow-ups.
- For browser testing, set `LLM_PROVIDER=simulated` in `backend/.env` and check for **Demo chat** under the message box. This is the example configuration. It simulates routing and replies locally for both Streamlit and the agent CLIs. Matching and ranking still use Ollama embeddings and the Supabase reader. No chat API key is needed. Use one answer per turn, such as “I like coding and robotics”, “Hands-on projects”, “$40,000”, “California”, “CA and AZ”, then “Show my top 3”. The simulator recognizes common prompts and has limited free-form understanding.
- For local chat inference, use `LLM_PROVIDER=ollama` and `OLLAMA_MODEL=qwen3.5:4b` in `backend/.env`. Start Ollama on 127.0.0.1 port 11434 with the model installed. Thinking stays enabled. Local inference has no chat API charges or automatic cloud fallback. The existing embedding model remains `qwen3-embedding:0.6b`.
- Selecting `openai` or `openrouter` explicitly enables the corresponding hosted API and can consume credits. Restart Streamlit after switching providers or models. The orchestrator receives recent history and the current profile. Opening the app and changing the budget do not call a chat model.
- The profile, saves, comparison list and evidence cache belong to one browser session. Use **Start over** to clear them. The score is exploratory. Check the linked official sources before applying.
- This prototype is for local use. Avoid entering personal identifiers. Keep the server on loopback.

Run offline tests from the frontend directory with `../backend/.venv/bin/python test_app.py`.
