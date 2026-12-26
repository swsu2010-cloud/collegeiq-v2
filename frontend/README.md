# CollegeIQ

Run these commands from the project root. Starting from the frontend directory loads its Streamlit theme.

```sh
cd backend
uv sync --extra frontend
cd ../frontend
../backend/.venv/bin/streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. Use the existing backend/.env for the reader database and chat provider. The frontend never needs the ingester role. Interest matching and ranking use the existing local Ollama embedding model and Supabase indexes.

## Using the workspace

- The opening screen puts interest suggestions below the message box. During a conversation, your messages appear on a sand background and CollegeIQ replies directly on the page. Selecting a suggested answer fills the message box. Edit it or type your own answer, then press Enter or the arrow to send. The suggestions use local rules and require no extra model calls.
- The left column holds **Your profile** and **My Favourites**. On small screens these appear below the conversation. Profile details appear as you share them in chat. **Edit** lets you change fields directly. When all five preferences are filled in, **Find my choices** appears alongside the suggested replies. Select it to see ranked college and major cards immediately, pick another suggestion to draft a message, or type your own question. Select a ranked card for its fit breakdown.
- Select any college logo to open its campus photo, IPEDS facts and program links. **Ask about this college** drafts an editable message. Press the arrow to send it. The heart saves a college or major for this session. **Compare** supports up to three schools.
- [The presenter](../backend/services/presenter.py) converts structured tool results into cards. Each group fills the chat width. When the cards need more room, swipe or use the arrows beside that group's heading to browse them. Each turn retains its original heading and results, even after profile edits. Open a card for more information. Research cards open the cited response.
- With OpenRouter, each specialist returns an answer and a heading together after a successful lookup. If its heading is missing or invalid, the app uses the router's suggestion or the default heading. Only tool data populates the cards.
- Interest picks alone and **Find my choices** bypass routing. Major Discovery and College Recommendation generate headings from the group type and public names. The session caches the result, including a failed attempt. Rendering, saving and reopening cards incur no additional calls. In simulated mode, local rules supply the headings.
- The bottom ticker cycles through the five colleges. Hover or focus a college to stop motion temporarily. Use the pause button, arrows or swipe to browse at your own pace. The ticker starts paused when reduced motion is enabled. Saved colleges appear first, with the newest favourite at the front. Removing a favourite restores its position among the unsaved colleges. Major suggestions appear in the chat. Use **Back to conversation** to leave a comparison. See [school image credits](assets/colleges/README.md).

## Running and testing

- On the first turn, select interests, type a message, or combine both. Press the up arrow or Enter. Interest selections alone use local matching. Typed messages go to the configured chat provider. After the first turn, use the text box for follow-ups.
- For browser testing, set `LLM_PROVIDER=simulated` in `backend/.env` and start Streamlit with `COLLEGEIQ_SHOW_DEBUG=1 ../backend/.venv/bin/streamlit run app.py --server.address 127.0.0.1`. Open **Developer details** below the colleges to check for **Demo chat**. The flag shows provider information in the UI independently of server logging. Leave it unset for the student view. This is the example configuration. It simulates routing and replies locally for both Streamlit and the agent CLIs. Matching and ranking still use Ollama embeddings and the Supabase reader. No chat API key is needed. Use one answer per turn, such as “I like coding and robotics”, “Hands-on projects”, “$40,000”, “California”, “CA and AZ”, then “Show my top 3”. The simulator recognizes common prompts and has limited free-form understanding.
- For local chat inference, use `LLM_PROVIDER=ollama` and `OLLAMA_MODEL=qwen3.5:4b` in `backend/.env`. Start Ollama on 127.0.0.1 port 11434 with the model installed. Python enables thinking for comparisons and explanations after successful research or recommendation lookups. Routine calls still use the same model with thinking off. Local inference has no chat API charges or automatic cloud fallback. The existing embedding model remains `qwen3-embedding:0.6b`.
- For OpenRouter, set `LLM_PROVIDER=openrouter`, `OPENROUTER_MODEL=nvidia/nemotron-3.5-super-vl:free` and `OPENROUTER_API_KEY` in `backend/.env`. Clear any shell overrides before restarting Streamlit. The app allows provider data collection and disables retries and fallback routes. Use synthetic profiles only. Free capacity varies.
- Nemotron 3.5 Super VL uses forced `Decision` calls for routing and a strict JSON schema for specialist answers. Python enables thinking for research synthesis with evidence and analytical explanations of populated shortlists. Routine calls and direct headings run with thinking off. The other free models remain available by explicit selection in the [model registry](../backend/llm/capabilities.py).
- Hosted chat sends the current message, recent conversation, profile and relevant tool results to the configured service. Use synthetic student profiles for testing. Opening the app does not call a chat model.
- The profile, saves, comparison list and evidence cache belong to one browser session. Select the power icon beside **Edit** in **Your profile**, then **Clear this session** to start over. The score is exploratory. Check the linked official sources before applying.
- This prototype is for local use. Avoid entering personal identifiers. Keep the server on loopback.

Run offline tests from the frontend directory with `../backend/.venv/bin/python test_app.py`.
