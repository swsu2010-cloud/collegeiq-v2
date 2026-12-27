"""Run from frontend with ../backend/.venv/bin/streamlit run app.py."""
from html import escape
import os
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT.parent / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
# Streamlit's source watcher checks PYTHONPATH independently of sys.path.
# Watch imported application sources, excluding the virtualenv and data cache.
watch_paths = list(filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep)))
for folder in ("services", "agents", "llm", "database", "embeddings", "observability"):
    source = str(BACKEND / folder)
    if source not in watch_paths:
        watch_paths.append(source)
os.environ["PYTHONPATH"] = os.pathsep.join(watch_paths)
from agents.conversation_orchestrator.tools.preferences import PROFILE_ORDER, next_profile_field, next_profile_question
from campuses import STATES, asset, credit
from chat_replies import INTERESTS, inline_reply, reply_choices
from llm.diagnostics import error_details
from llm.provider import ProviderConfigError, openrouter_model
from observability.tracer import current, event, request
from services.presenter import card_group_title
from services.collegeiq import CAMPUSES, MAJORS, STATE_CODES, CollegeIQ, programs, ollama_model, provider_name

st.set_page_config(page_title="CollegeIQ · Find your major", page_icon="🎓", layout="wide")
st.html(ROOT / "style.css")

CAP = '<span class="cap" aria-hidden="true"></span>'
MAJOR_ICONS = {
    "11.0701": "code", "30.7001": "bar_chart", "14.1001": "memory", "14.1901": "settings",
    "52.0201": "business_center", "45.0601": "trending_up", "26.0101": "biotech",
    "42.0101": "psychology", "27.0101": "calculate", "45.1001": "balance",
}
# Rows of the two-column photo sheet, independent of the catalog's sort order.
SUBJECT_PHOTOS = (
    ("11.0701", "30.7001"), ("14.1001", "14.1901"), ("52.0201", "45.0601"),
    ("26.0101", "42.0101"), ("27.0101", "45.1001"),
)
s = st.session_state
if "service" not in s:
    s.service = CollegeIQ()
    s.page = "Discover"
    s.saved = []
    s.favorite_majors = []
    s.compare = []
    s.revision = 0
api = s.service
if getattr(api, "provider", None) != provider_name():
    api.close()
    s.service = api = CollegeIQ()
    s.revision += 1
    st.info("Chat provider changed. Started a new conversation.")
elif not isinstance(api, CollegeIQ):
    # Session state can outlive a backend module reload.
    s.service = api = CollegeIQ.resume(api)


missing_field = next_profile_field(api.profile)


def go(page):
    s.page = page


def toggle(items, item):
    if item in items:
        items.remove(item)
    else:
        items.append(item)


def money(value):
    return "Unavailable" if value is None else f"${value:,.0f}"


def percent(value):
    return "Unavailable" if value is None else f"{value:.2f}".rstrip("0").rstrip(".") + "%"


def label(name):
    st.html(f'<div class="eyebrow">{escape(name)}</div>')


def introduction(title, text):
    st.html(f'<h2 class="intro-title">{escape(title)}</h2><p class="intro-text">{escape(text)}</p>')


def reset():
    api.close()
    s.clear()


@st.dialog("Start over?")
def reset_dialog():
    st.write("This clears your conversation, preferences and saved choices for this session.")
    if st.button("Clear this session", type="primary"):
        reset()
        st.rerun()


@st.dialog("Edit your profile")
def edit_profile():
    p = api.profile
    with st.form("edit"):
        interests = st.text_area("Interests and activities", p.get("interests", ""), max_chars=1500)
        goals = st.text_input("Academic goals", p.get("academic_preferences", ""), max_chars=1500)
        budget = st.number_input("Annual tuition and fees target (USD)", min_value=0,
                                 value=p.get("budget"), step=1000, placeholder="No target")
        states = [None, *STATE_CODES]
        home = st.selectbox("State of residence", states, index=states.index(p.get("residency")),
                            format_func=lambda x: x or "Unspecified")
        locations = st.multiselect("Preferred states", STATE_CODES, default=p.get("preferred_states", []))
        if st.form_submit_button("Apply changes", type="primary"):
            api.change(interests=interests.strip() or None, academic_preferences=goals.strip() or None,
                       budget=budget, residency=home, preferred_states=locations)
            s.revision += 1
            st.rerun()


def profile():
    p = api.profile
    with st.container(key="profile"):
        with st.container(key="profile_heading", horizontal=True, wrap=False, gap="xsmall",
                          vertical_alignment="center"):
            st.html('<div class="section-title">Your profile</div>')
            if st.button("Edit", key="edit_profile", type="tertiary", icon=":material/edit:",
                         help="Edit your profile"):
                edit_profile()
            if st.button("Start over", key="restart", type="tertiary", icon=":material/power_settings_new:",
                         help="Start over and clear this session"):
                reset_dialog()
        completed = sum(bool(p.get(k)) or p.get(k) == 0 for k in PROFILE_ORDER)
        progress = completed * 100 // len(PROFILE_ORDER)
        st.html(f'<div class="meter" aria-hidden="true"><i style="width:{progress}%"></i></div>'
                f'<div class="progress-label">{completed} of {len(PROFILE_ORDER)} complete</div>')
        for key, title in [
            ("interests", "Interests"),
            ("academic_preferences", "Academic goals"),
            ("budget", "Annual tuition & fees"),
            ("residency", "Residency"),
            ("preferred_states", "Preferred location"),
        ]:
            value = p.get(key)
            if value is None or value in ("", []):
                continue
            if key == "interests":
                display = "".join(f'<span class="token">{escape(v.strip())}</span>'
                                  for v in value.split(",") if v.strip())
            elif key == "budget":
                display = money(value)
            else:
                display = escape(", ".join(value) if isinstance(value, list) else value)
            st.html(f'<div class="field"><div class="eyebrow">{title}</div>{display}</div>')
            if key == "budget":
                amount = st.slider("Budget", 0, max(100000, value), value,
                                   label_visibility="collapsed", key=f"cost{s.revision}", format="$%d")
                if amount != value:
                    api.change(budget=amount)
                    st.rerun()


def favourites():
    with st.container(key="favourites"):
        total = len(s.saved) + len(s.favorite_majors)
        st.html(f'<div class="section-title">My Favourites <span class="major-count">{total}</span></div>')
        if not total:
            st.caption("Save a college or major to see it here.")
        for title, items in (("Colleges", s.saved), ("Majors", s.favorite_majors)):
            if not items:
                continue
            with st.container(key="saved_"+title.lower(), gap=None):
                for item in items:
                    school = item in CAMPUSES
                    name = item if school else MAJORS[item]["name"]
                    icon = None if school else f":material/{MAJOR_ICONS[item]}:"
                    with st.container(horizontal=True, wrap=False, vertical_alignment="center", gap=None):
                        if school:
                            st.image(asset(item), width=34)
                        if st.button(name, icon=icon, key="fav"+item, type="tertiary", width="stretch"):
                            (college_details if school else major_details)(item)
                        heart(items, item, "rail"+item, name)


def compare_names(names):
    s.compare = list(names)
    s.pending_compare = list(names)
    go("Compare")


def heart(items, item, key, name):
    saved = item in items
    st.button("♥" if saved else "♡", key="heart_"+key, type="tertiary",
              help=("Remove from favourites · " if saved else "Save ")+name,
              on_click=toggle, args=(items, item))


def college_ticker():
    # Render in display order so keyboard navigation follows the cards.
    colleges = [*reversed(s.saved), *(name for name in CAMPUSES if name not in s.saved)]
    order = " ".join(CAMPUSES[name][0] for name in colleges)
    controls = (ROOT / "carousel.html").read_text(encoding="utf-8")
    with st.container(key="college_ticker", horizontal=True, vertical_alignment="center", wrap=False):
        st.html('<div class="ticker-title">Colleges</div>', width="content")
        with st.container(key="college_track", horizontal=True, wrap=False):
            for name in colleges:
                key, _ = CAMPUSES[name]
                with st.container(key="campus_"+key):
                    st.image(asset(name), width="stretch")
                    if st.button("Arizona State" if key == "asu" else name, key="visit_"+key,
                                 type="tertiary", width="stretch"):
                        college_details(name)
                    heart(s.saved, name, key, name)
        st.html(controls.replace("__ORDER__", order).replace("__SAVED__", str(len(s.saved))),
                width="content", unsafe_allow_javascript=True)


@st.dialog("Major details")
def major_details(code):
    item = MAJORS[code]
    st.subheader(item["name"])
    st.write(item["description"])
    label("Skills you can build")
    st.write(item["skills"])
    label("Possible career paths")
    st.write(item["career_paths"])
    st.caption("Some careers require additional education or training.")
    if st.button("Remove from saved" if code in s.favorite_majors else "Save major", type="primary"):
        toggle(s.favorite_majors, code)
        st.rerun()


def submit(message, picks):
    message = message.strip()
    if not message and not picks:
        st.info("Write a message first." if api.turns else "Choose an interest or write a message first.")
        return
    try:
        with st.spinner("Finding connections…"), request("Streamlit.submit", session=api.session_id,
                                                          turn=len(api.turns) + 1):
            event("frontend.input", "submit", message=message, picks=picks)
            if not message:
                api.choose(picks)
            else:
                if picks:
                    message = "I enjoy " + ", ".join(picks) + ". " + message
                api.ask(message)
            if current() and api.turns:
                event("frontend.response", "transcript", answer=api.transcript[-1][1])
        s.revision += 1
    except Exception as error:
        s.revision += 1
        if api.provider == "openrouter" and getattr(error, "status_code", None):
            failure = error_details(error)
            s.notice = failure["error_message"]
            if failure["error_category"] == "rate_limit":
                delay = failure.get("retry_after")
                s.notice += (f" Try again in {delay} seconds." if isinstance(delay, int)
                             else " Please try again later.")
        else:
            s.notice = ("I couldn't finish that search. Check Ollama and the database connection. "
                        "Typed questions also need a configured chat provider. No automatic retry was made.")
    st.rerun()


def school_heading(name, subtitle=""):
    with st.container(horizontal=True, vertical_alignment="center", wrap=False):
        st.image(asset(name), width=50)
        st.html(f'<div class="school-name">{escape(name)}</div><div class="fine">{escape(subtitle)}</div>')


def stats(values):
    st.html('<div class="facts">' + "".join(
        f'<div><strong>{escape(value)}</strong><span>{escape(title)}</span></div>'
        for title, value in values) + '</div>')


def budget_fit(cost, state, profile):
    if profile.get("budget") is None or not state or not profile.get("residency"):
        return None
    rate = "in_state" if state == profile["residency"] else "out_state"
    amount = cost.get(rate+"_tuition_plus_fees")
    return None if amount is None else max(0, amount - profile["budget"])


def budget_badge(over):
    if over is not None:
        text = money(over)+" over your target" if over else "Within your tuition target"
        st.html(f'<span class="budget {"over" if over else ""}">{text}</span>')


@st.dialog("Match details")
def match_details(row):
    name = row["college"]
    school_heading(name, row.get("related_program") or row["discipline"])
    if row.get("related_program"):
        st.caption(f"Related program for {row['discipline']}")
    stats([("Preference fit", f"{row['score']:.1f}/100"),
           ("Tuition & fees", money(row.get("estimated_usd"))),
           ("Acceptance", percent(row.get("acceptance_rate_pct")))])
    budget_badge(row.get("over_budget_usd"))
    st.caption("Fit measures your preferences. The acceptance rate covers all applicants to the college in fall 2023. IPEDS tuition and fees cover 2023–24 before aid.")
    if row.get("points"):
        st.markdown("**How this matches your profile**")
    for field, value in row.get("points", {}).items():
        st.progress(min(value / 100, 1.0), text=f"{field.title()} · {value:.1f} points")
    if row.get("evidence"):
        st.markdown("**From the program description**")
        st.text(row["evidence"])
    if row.get("sources"):
        st.markdown("**Sources**")
    sources(row.get("sources", {}))
    st.caption(credit(name))


@st.dialog("Program research", width="large")
def research_details(card):
    st.markdown(card.answer)
    seen = set()
    for hit in card.items:
        if hit["source_url"] not in seen:
            sources({hit["college"]+" · "+hit.get("section", "Program"): hit["source_url"]})
            seen.add(hit["source_url"])
    for name in dict.fromkeys(hit["college"] for hit in card.items):
        st.caption(credit(name))


def college_metrics(row):
    values = []
    if "admissions" in row:
        values.append(("Acceptance", percent(row["admissions"].get("acceptance_rate_pct"))))
    if "costs" in row:
        costs = row["costs"]
        for key, title in (("in_state", "In-state"), ("out_state", "Out-of-state")):
            if key+"_tuition" in costs or key+"_tuition_plus_fees" in costs:
                values.append((title, money(costs.get(key+"_tuition_plus_fees"))))
    if "completions" in row and len(row["completions"]) == 1:
        major, total = next(iter(row["completions"].items()))
        values.append((major+" degrees", f"{total:,}" if total is not None else "Unavailable"))
    return values


def card_face(title, subtitle, tag, values):
    metrics = "".join(f'<div><b>{escape(value)}</b><span>{escape(label)}</span></div>'
                      for label, value in values)
    st.html(f'<div class="face"><span class="tag">{escape(tag)}</span>'
            f'<div class="face-title">{escape(title)}</div>'
            f'<div class="face-sub">{escape(subtitle)}</div>'
            f'<div class="face-metrics">{metrics}</div></div>')


def choice_card(card, item, number, key):
    major = card.kind == "majors"
    title = MAJORS[item]["name"] if major else item["college"]
    target = s.favorite_majors if major else s.saved
    saved_item = item if major else title
    tag, subtitle, fit, values = "", "", "", []
    if card.kind == "ranking":
        tag = f"#{number}"
        fit = f"{item['score']:.1f}/100 fit"
        subtitle = item.get("related_program") or item["discipline"]
        if item.get("related_program"):
            subtitle = "Related · " + subtitle
        values = [("Tuition & fees · 2023–24", money(item.get("estimated_usd"))),
                  ("Acceptance · Fall 2023", percent(item.get("acceptance_rate_pct")))]
    elif card.kind == "colleges":
        values = college_metrics(item)
        detail = item.get("details", {})
        subtitle = " · ".join(filter(None, (detail.get("city"), detail.get("state"), detail.get("ownership"))))
        if not subtitle:
            subtitle = STATES[CAMPUSES[title][0]]
        if "costs" in item:
            tag = f"Tuition · {item['costs_year']}"
        elif "admissions" in item:
            tag = f"Fall {item['admissions_year']}"
        elif "completions" in item:
            tag = str(item["completions_year"] or "") + " degrees"
    elif card.kind == "research":
        tag = "Research"
        subtitle = item.get("related_program") or item.get("discipline", "")
    with st.container(key=f"choice_{card.kind}_{key}"):
        if major:
            row, col = next((i, pair.index(item)) for i, pair in enumerate(SUBJECT_PHOTOS) if item in pair)
            with st.container(key=f"subject_r{row}_c{col}_{key}"):
                st.image(str(ROOT / "assets/subjects.jpg"), width="stretch")
        else:
            st.image(asset(title, "jpg"), width="stretch")
        card_face(title, subtitle, tag, values)
        accessible = " · ".join(filter(None, [title, subtitle, tag, fit, *(f"{k} {v}" for k, v in values)]))
        if st.button(accessible, key="open_choice_"+key, type="tertiary", width="stretch"):
            if major:
                major_details(item)
            elif card.kind == "ranking":
                match_details(item)
            elif card.kind == "research":
                research_details(card)
            else:
                college_details(title, card.answer, item["sources"])
        heart(target, saved_item, key, title)


def response_card(card, index):
    prefix = f"turn{index}_"
    items = card.items
    if card.kind == "research":
        by_college = {}
        for hit in items:
            by_college.setdefault(hit["college"], hit)
        items = list(by_college.values())
    st.html(
        f'<div class="card-heading"><h2 id="title_{prefix}" class="card-group-title">'
        f'{escape(card_group_title(card))}</h2>'
        f'<div class="carousel-arrows" data-deck="{prefix}" data-count="{len(items)}" '
        f'role="group" aria-labelledby="title_{prefix}">'
        '<button type="button" aria-label="Previous card"></button>'
        '<button type="button" aria-label="Next card"></button></div></div>'
    )
    with st.container(key="deck_"+prefix, horizontal=True, wrap=False):
        for number, item in enumerate(items, 1):
            choice_card(card, item, number, prefix+(item if card.kind == "majors" else str(number-1)))


def fill_reply(text):
    s.draft_id = s.get("draft_id", 0) + 1
    s.draft = text


def draft(text):
    fill_reply(text)
    go("Discover")


def answer_choices(question, field):
    options = reply_choices(question, field, CAMPUSES, STATES.values())
    last = api.cards.get(len(api.turns) - 1)
    showing_matches = api.results is not None and last and last.kind == "ranking"
    can_find = missing_field is None and not showing_matches
    if can_find and not options:
        options = ["Compare tuition", "Compare acceptance rates"]
    if not options:
        return
    with st.container(key="quick_replies", horizontal=True, gap="xsmall"):
        find = can_find and st.button("Find my choices", key="find_top", icon=":material/arrow_forward:",
                                     icon_position="right")
        for text in options:
            st.button(text, key="reply_"+text, on_click=fill_reply, args=(text,),
                      type="primary" if s.get("draft") == text else "secondary")
    if find:
        try:
            with st.spinner("Finding your matches…"):
                api.shortlist(in_chat=True)
        except Exception:
            st.warning("Couldn't load your matches. Check Ollama and the database, then try again.")
        else:
            s.pop("draft", None)
            st.rerun()


def conversation():
    with st.container(key="conversation"):
        transcript = api.transcript
        welcome = not api.turns and not api.profile.get("interests")
        if welcome:
            introduction("What sparks your curiosity?", "Tell me what you enjoy, and let’s discover where it could take you.")
        active_question = ""
        if api.turns:
            with st.container(key="transcript", height=440, border=False, autoscroll=True):
                for i, (question, answer) in enumerate(transcript):
                    st.html(f'<div class="question">{escape(question)}</div>')
                    card = api.cards.get(i)
                    if card:
                        response_card(card, i)
                        # A specialist can end a card response with its own clarification.
                        answer = answer.removeprefix(card.answer).strip() or inline_reply(card.answer)[1]
                    line, active_question = inline_reply(answer, highlight=i == len(transcript) - 1)
                    if line:
                        with st.container(key=f"bubble_{i}"):
                            st.markdown(line)
        if "notice" in s:
            st.warning(s.pop("notice"))
        prompt = next_profile_question(api.profile, api.suggestion) if active_question else None
        is_profile = transcript != api.turns or (prompt and active_question in prompt)
        answer_choices(active_question, missing_field if is_profile else None)
        # Give each draft its own default so an untouched form submits what the
        # student sees, even if the previous composer was cleared on submit.
        initial = s.get("draft", "")
        input_key = f"draft_message_{s.draft_id}" if initial else "message"
        with st.form("compose", clear_on_submit=True, border=False):
            picks = []
            with st.container(key="composer", horizontal=True, wrap=False, vertical_alignment="center"):
                placeholder = "Ask about a major or college…" if api.turns else "Share an interest or ask about a college…"
                if missing_field is None:
                    placeholder = "Ask another question…"
                message = st.text_input("Message CollegeIQ", value=initial, placeholder=placeholder,
                                        label_visibility="collapsed", max_chars=1500, key=input_key)
                sent = st.form_submit_button("Send", icon=":material/arrow_upward:",
                                             key="send", type="primary")
            if welcome:
                picks = st.pills("Interests", INTERESTS, selection_mode="multi", key="interests",
                                 label_visibility="collapsed")
        if sent:
            s.pop("draft", None)
            submit(message, picks)


def developer_details():
    with st.expander("Developer details"):
        if api.provider == "simulated":
            st.caption("Demo chat · Simulated replies · No OpenRouter calls")
        elif api.provider == "ollama":
            st.caption(f"Local AI · {ollama_model()} · Selective thinking · No chat API credits")
        elif api.provider == "openrouter":
            try:
                st.caption(f"OpenRouter · {openrouter_model()} · Local embeddings")
            except ProviderConfigError as error:
                st.warning(str(error))


def facts():
    try:
        return api.colleges()
    except Exception:
        st.warning("College data is unavailable. Check the Supabase reader connection and try again.")
        return {}


def sources(items):
    for name, url in items.items():
        if url and url.startswith(("https://", "http://")):
            st.markdown(f"[{name.title()} ↗]({url})")


def campus_photo(name, key):
    with st.container(key="campusphoto_"+key):
        st.image(asset(name, "jpg"), width="stretch")
        st.caption(credit(name))


@st.dialog("College details", width="large")
def college_details(name, answer=None, references=None):
    campus_photo(name, "detail")
    if answer:
        st.markdown(answer)
        sources(references or {})
    info = facts()
    detail, cost, adm = info.get(name, ({}, {}, {}))
    subtitle = " · ".join(str(detail[k]) for k in ("city", "state", "ownership") if detail.get(k))
    school_heading(name, subtitle or STATES[CAMPUSES[name][0]])
    if info:
        stats([("Fall 2023 acceptance", percent(adm.get("acceptance_rate_pct"))),
               ("In-state tuition & fees", money(cost.get("in_state_tuition_plus_fees"))),
               ("Out-of-state tuition & fees", money(cost.get("out_state_tuition_plus_fees")))])
        st.caption("IPEDS · Annual tuition and fees for 2023–24 before aid, excluding housing.")
        sources({"IPEDS costs": cost.get("source_url"), "IPEDS admissions": adm.get("source_url")})
    with st.container(horizontal=True):
        if st.button("Ask about this college", icon=":material/chat_bubble_outline:", type="primary"):
            draft(f"Tell me about {name}.")
            st.rerun()
        if st.button("Unsave" if name in s.saved else "Save", icon=":material/favorite_border:"):
            toggle(s.saved, name)
            st.rerun()
        if st.button("Compare", disabled=len(s.compare) >= 3 and name not in s.compare):
            compare_names(list(dict.fromkeys([*s.compare, name])))
            st.rerun()
    if api.matches:
        label("Your matching majors")
        st.html("".join(f'<span class="token">{escape(MAJORS[c]["name"])}</span>' for c in api.matches))
    with st.expander("University program sources"):
        for discipline, related, url in programs(name):
            st.markdown(f"[{discipline}]({url})" + (f" · Related program — {related}" if related else ""))


def comparison():
    st.button("Back to conversation", key="back", icon=":material/arrow_back:", type="tertiary", on_click=go, args=("Discover",))
    introduction("Compare colleges", "Select up to three schools to see them side by side.")
    if "pending_compare" in s:
        s.compare_selection = s.pop("pending_compare")
    s.setdefault("compare_selection", s.compare)
    selected = st.multiselect("Universities", list(CAMPUSES), key="compare_selection", max_selections=3)
    s.compare = list(selected)
    if not selected:
        return
    data = facts()
    if not data:
        return
    with st.container(horizontal=True):
        for name in selected:
            with st.container(key="school_compare_"+CAMPUSES[name][0]):
                school_heading(name, STATES[CAMPUSES[name][0]])
                detail, cost, _ = data[name]
                budget_badge(budget_fit(cost, detail.get("state"), api.profile))
    rows = []
    for name in selected:
        detail, cost, adm = data[name]
        rows.append({"College": name, "State": detail.get("state"), "Type": detail.get("ownership"),
                     "In-state": money(cost.get("in_state_tuition_plus_fees")),
                     "Out-of-state": money(cost.get("out_state_tuition_plus_fees")),
                     "Acceptance": percent(adm.get("acceptance_rate_pct"))})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.bar_chart([{"College": name, "In-state": data[name][1].get("in_state_tuition_plus_fees"),
                   "Out-of-state": data[name][1].get("out_state_tuition_plus_fees")} for name in selected],
                 x="College", y=["In-state", "Out-of-state"], stack=False, color=["#B35031", "#50483F"])


with st.container(key="header"):
    st.image(str(ROOT / "assets/quad.jpg"), width="stretch")
    st.html(f'<div class="brand">{CAP}<span>CollegeIQ</span></div>'
            '<h1 class="headline">Discover where you belong.</h1>')

with st.container(key="workspace"):
    left, main = st.columns([23, 77], gap=None)
    with left:
        profile()
        favourites()
    with main:
        if s.page == "Compare":
            comparison()
            st.caption("IPEDS · Fall 2023 institutional admissions and 2023–24 annual tuition and fees before aid. Housing excluded.")
        else:
            conversation()
        if os.getenv("COLLEGEIQ_SHOW_DEBUG") == "1":
            developer_details()
        college_ticker()
