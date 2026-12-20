# Conversation orchestrator

Use one ConversationOrchestrator per student session. Call ask(message) for each
turn. The profile property returns a copy. Call reset() to clear preferences and
specialist conversations, and close() when the session ends. No student table is
required. The configured chat provider receives conversation content.

The StateGraph routes one turn, validates partial changes, checks for missing
interests before ranking, then asks a follow-up or delegates to one specialist.
The router receives the last four turns and the accumulated profile. Omitted
fields stay unchanged. To remove a budget use null, and to clear preferred states
use an empty list. The recommendation tool receives the current profile through
LangChain configuration. The router model interprets follow-ups and corrections.

The default turn_limit is 20 router attempts per session. Each turn uses one
routing model call plus up to three specialist model calls and three specialist
tool calls. Each specialist also has its own thread limits in agents/runtime.py.
There is no shared provider-wide spending cap. Reset starts fresh counters.

Run offline tests from backend with
` .venv/bin/python -m unittest discover `.
To start interactive chat, `.venv/bin/python -m agents.conversation_orchestrator.cli --chat`
uses the configured provider. The example configuration uses `LLM_PROVIDER=simulated` for rule-based demo replies and real tool calls. When unset, the provider defaults to local Ollama with thinking enabled.
The local router requests a structured JSON decision. Hosted providers use a
forced routing tool and may incur charges. Specialist tools need
the Supabase reader connection and semantic searches require local Ollama.
Use /reset or /quit. For offline tests supply a scripted model and fixture engine.

## Profile follow-ups in Streamlit

The existing routing call can return a short follow_up with a field and text.
Python validates proposed changes and selects the first missing field in this
order — interests, academic goals, annual tuition budget, home state, preferred
states. The service uses the suggested wording only for that field. Invalid or
absent suggestions fall back to local questions. Interest chips alone use the
local path. There is no separate generation call for follow-ups.

The transcript keeps the displayed question in recent history so a brief answer
has context. Profile edits discard stale wording. A completed profile, an existing
clarification, or a previously asked field suppresses the extra question.
