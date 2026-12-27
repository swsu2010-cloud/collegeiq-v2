# Conversation orchestrator

Use one ConversationOrchestrator per student session. Call ask(message) for each
turn. The profile property returns a copy. Call reset() to clear preferences and
specialist conversations, and close() when the session ends. No student table is
required. The configured chat provider receives conversation content.

The StateGraph routes one turn, validates partial changes, checks for missing
profile fields before ranking, then asks a follow-up or delegates to one specialist.
The router receives the last four turns and the accumulated profile. Omitted
fields stay unchanged. To remove a budget use null, and to clear preferred states
use an empty list. The recommendation tool receives the current profile through
LangChain configuration. The router model interprets follow-ups and corrections.

The default turn_limit is 20 orchestrator turns per session. Each turn uses up to
one routing model call plus up to three specialist model calls and three specialist
tool calls. Each specialist also has its own thread limits in agents/runtime.py.
There is no shared provider-wide spending cap. Reset starts fresh counters.

Run offline tests from backend with
` .venv/bin/python -m unittest discover `.
To start interactive chat, `.venv/bin/python -m agents.conversation_orchestrator.cli --chat`
uses the configured provider. The example configuration uses `LLM_PROVIDER=simulated` for rule-based demo replies and real tool calls. When unset, the provider defaults to local Ollama.

Python controls thinking for each Ollama call in `agents/runtime.py`. Routing,
profile updates, card headings, tool selection and routine answers use Qwen
with thinking off. For research and recommendation questions, Python checks
the student's current wording for comparison or explanation cues such as
“compare”, “why” or “trade-offs”. Thinking turns on for the final answer only
when the corresponding tool returns passages or recommendations. This wording
check can miss implicit requests. No extra model call is needed.
Detailed traces show `think_mode` on `llm.start` and Ollama's `done_reason` on
`llm.end` with metrics enabled.

The local router requests a structured JSON decision. Hosted providers use a
forced routing tool and may incur charges. Specialist tools need
the Supabase reader connection and semantic searches require local Ollama.
Use /reset or /quit. For offline tests supply a scripted model and fixture engine.

## Routing and profile follow-ups in Streamlit

The router returns a structured `Decision`. A specialist receives a self-contained
`specialist_request`. The `collect` route can return a short `acknowledgement`.
When an ambiguity blocks the request, `clarification` takes priority and the app
skips delegation, matching and profile prompts for that turn.

For optional decision text, blank strings and the strings `"None"` and `"null"`
count as absent, regardless of case. The same rule applies to card headings.
If a specialist route has a usable request, malformed clarification wording
is discarded. A missing specialist request still requires clarification.
Profile changes use their own validators. Only explicit JSON null or an empty
list of preferred states can clear a saved preference.

“I like coding and robotics” is a preference statement. When interests change on
`collect`, the service runs a direct semantic search and displays eligible majors.
“Which majors fit robotics?” requests exploration and goes to Major Discovery.
An acknowledgement that accidentally includes a question falls back to “Got it.”
The student's cards remain eligible and the profile question appears once.

The existing routing call can return a short follow_up with a field and text.
Python validates proposed changes and selects the first missing field in this
order — interests, academic goals, annual tuition budget, home state, preferred
states. The service uses the suggested wording only for that field. Invalid or
absent suggestions fall back to local questions. Interest chips alone use the
local path. There is no separate generation call for follow-ups.

The transcript keeps the displayed question in recent history so a brief answer
has context. Profile edits discard stale wording. A side question gets its own
answer or cards, followed by the first preference still missing. Asking about
Stanford while the budget is pending brings back the budget question. Standalone
replies such as “skip” or “I'm not sure” leave the preference open. A clarification
takes priority for one turn. The app stops adding prompts once all five fields
are filled or the conversation limit is reached.

When answering the displayed profile question, an academic choice such as
“Research”, a budget such as `$40,000` or `40k`, one home state, or a list of
preferred states updates the profile without a routing model call. The app
accepts US state names and postal codes and stores uppercase codes. A pending
shortlist can then resume. Mixed requests such as “I live in California but
want to study in Arizona” still go through the router.

## Card headings

The app first uses the specialist's validated heading, then the routing
decision's `card_title`, then a local heading based on the returned items.
Research headings can use the program and college names. A rejected title
never triggers a retry or drops a card.

Interest picks and the **Find my choices** button skip routing. For these
actions, the service requests one heading per distinct ordered set of result
labels, using only public names and the group type. It caches attempts, including
failures, and caps them separately at `MODEL_CALLS_PER_THREAD` per session.
Hosted providers may charge for these calls. The simulator uses local rules.
