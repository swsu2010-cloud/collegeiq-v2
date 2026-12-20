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
for folder in ("services", "agents", "llm", "database", "embeddings"):
    source = str(BACKEND / folder)
    if source not in watch_paths:
        watch_paths.append(source)
os.environ["PYTHONPATH"] = os.pathsep.join(watch_paths)
from agents.conversation_orchestrator.tools.preferences import next_profile_field
from services.collegeiq import CAMPUSES, MAJORS, STATE_CODES, CollegeIQ, programs, ollama_model, provider_name

st.set_page_config(page_title="CollegeIQ · Find your major", page_icon="🎓", layout="wide")
st.html(ROOT / "style.css")

CAP = '<span class="cap" aria-hidden="true"></span>'
ICONS = {"11.0701": "code", "14.1001": "chip", "30.7001": "chart"}
INTERESTS = ["Coding", "Robotics", "Math", "Biology", "Business", "Psychology", "Politics", "Design"]
JOURNEY = [
    ("Discover", "Discover your interests", "explore"),
    ("Majors", "Find your major", "menu_book"),
    ("Colleges", "Research colleges", "account_balance"),
    ("My Top 3", "See your matches", "auto_awesome"),
]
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


PROFILE_LABELS = {
    "interests": "your interests",
    "academic_preferences": "your academic goals",
    "budget": "your tuition budget",
    "residency": "your state of residence",
    "preferred_states": "a preferred location",
}
missing_field = next_profile_field(api.profile)
if missing_field and s.page == "My Top 3":
    s.page = "Discover"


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
    return "Unavailable" if value is None else f"{value:.1f}%"


def label(name):
    st.html(f'<div class="eyebrow">{escape(name)}</div>')


def banner(title, text):
    with st.container(key="banner"):
        left, right = st.columns([1.35, 1], vertical_alignment="center")
        left.html(f'<div class="hero-title">{title}</div><div class="hero-sub">{text}</div>')
        right.image(str(ROOT / "assets/campus.png"), width="stretch")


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
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.html('<div class="section-title">Your profile</div>', width="content")
            if st.button("Edit", type="tertiary", icon=":material/edit:"):
                edit_profile()
        interests = [v.strip() for v in p.get("interests", "").split(",") if v.strip()]
        for title, value in [
            ("Interests", "".join(f'<span class="token">{escape(v)}</span>' for v in interests)),
            ("Academic goals", escape(p.get("academic_preferences", ""))),
            ("Annual tuition & fees", money(p["budget"]) if "budget" in p else "No target"),
            ("Residency", p.get("residency")),
            ("Preferred location", ", ".join(p.get("preferred_states", []))),
        ]:
            st.html(f'<div class="field"><div class="eyebrow">{title}</div>{value or "Not set"}</div>')
            if title.startswith("Annual") and "budget" in p:
                amount = st.slider("Budget", 0, max(100000, p["budget"]), p["budget"],
                                   label_visibility="collapsed", key=f"cost{s.revision}", format="$%d")
                if amount != p["budget"]:
                    api.change(budget=amount)
                    st.rerun()
        if missing_field:
            st.caption(f"Complete your profile to see matches. Next, add {PROFILE_LABELS[missing_field]}.")
        st.button("Find my top 3 →", key="find_top", type="primary", width="stretch",
                  disabled=missing_field is not None, on_click=go, args=("My Top 3",))
    st.html('<div class="tip">Change your budget to see how your matches shift. Your choices stay in this session.</div>')


def nav_item(page, title, icon, key):
    locked = page == "My Top 3" and missing_field is not None
    st.button(title, key=key, icon=f":material/{icon}:", width="stretch", disabled=locked,
              help="Complete your profile to see matches." if locked else None,
              type="primary" if s.page == page else "tertiary", on_click=go, args=(page,))


def path():
    with st.container(key="path", gap="xxsmall"):
        label("My journey")
        for i, (page, title, icon) in enumerate(JOURNEY, 1):
            nav_item(page, title, icon, f"nav{i}")

        st.divider()
        label("My shortlist")
        nav_item("Saved", "Saved choices", "favorite_border", "nav_saved")
        nav_item("Compare", "Compare colleges", "balance", "nav_compare")
        if s.saved:
            label("Saved colleges")
            for name in s.saved:
                if st.button(name, icon=":material/school:", key="fav"+name,
                             type="tertiary", width="stretch"):
                    college_details(name)

        st.divider()
        if st.button("Start over", key="restart", type="tertiary",
                     icon=":material/restart_alt:", width="stretch"):
            reset_dialog()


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


def major_card(code, prefix):
    name = MAJORS[code]["name"]
    with st.container(key=f"card_{prefix}{code.replace('.', '')}"):
        if code in ICONS:
            st.image(str(ROOT / f"assets/{ICONS[code]}.png"), width="stretch")
        else:
            symbol = {"14.1901": "⚙", "52.0201": "▥", "45.0601": "↗", "26.0101": "⚘",
                      "42.0101": "Ψ", "27.0101": "∑", "45.1001": "⚖"}[code]
            st.html(f'<div class="subject-symbol" aria-hidden="true">{symbol}</div>')
        if st.button(name, key=prefix+code, type="tertiary", width="stretch"):
            major_details(code)
        saved = code in s.favorite_majors
        st.button("♥" if saved else "♡", key="save"+prefix+code, type="tertiary",
                  help=("Unsave " if saved else "Save ")+name, on_click=toggle,
                  args=(s.favorite_majors, code))


def major_carousel(*, saved_only=False):
    matches = api.matches or []
    codes = s.favorite_majors if saved_only else list(dict.fromkeys([*matches, *ICONS, *MAJORS]))
    title = "Saved majors" if saved_only else "Majors"
    with st.container(key="major_carousel"):
        with st.container(horizontal=True, horizontal_alignment="distribute",
                          vertical_alignment="center", wrap=False):
            st.html(f'<div class="section-title">{title} <span class="major-count">{len(codes)}</span></div>',
                    width="content")
            if len(codes) > 1:
                # Only static, local controls run JavaScript. Card actions stay in Streamlit.
                st.html(ROOT / "carousel.html", width="content", unsafe_allow_javascript=True)
        with st.container(key="major_track", horizontal=True, wrap=False):
            for code in codes:
                prefix = "favorite" if saved_only else "match" if code in matches else "catalog"
                major_card(code, prefix)


def submit(message, picks):
    message = message.strip()
    if not message and not picks:
        st.info("Write a message first." if api.turns else "Choose an interest or write a message first.")
        return
    try:
        with st.spinner("Finding connections…"):
            if not message:
                api.choose(picks)
            else:
                if picks:
                    message = "I enjoy " + ", ".join(picks) + ". " + message
                api.ask(message)
        s.revision += 1
    except Exception:
        s.revision += 1
        s.notice = ("I couldn't finish that search. Check Ollama and the database connection. "
                    "Typed questions also need a configured chat provider. No automatic retry was made.")
    st.rerun()


def conversation():
    with st.container(key="conversation"):
        banner("What sparks your interest?", "Find majors and colleges that fit the things you love.")
        if api.turns:
            with st.container(key="transcript", height=400, border=False, autoscroll=True):
                for question, answer in getattr(api, "transcript", api.turns):
                    st.html(f'<div class="question">{escape(question)}</div>')
                    st.markdown(answer)
        if api.results and missing_field is None:
            st.button("See my ranked colleges →", on_click=go, args=("My Top 3",))
        if "notice" in s:
            st.warning(s.pop("notice"))

        with st.form("compose", clear_on_submit=True, border=False):
            picks = []
            if not api.turns:
                picks = st.pills("Interests", INTERESTS, selection_mode="multi", key="interests",
                                 label_visibility="collapsed")
            with st.container(key="composer", horizontal=True, wrap=False, vertical_alignment="center"):
                placeholder = "Ask a follow-up…" if api.turns else "Share an interest or ask a question…"
                message = st.text_input("Message CollegeIQ", placeholder=placeholder,
                                        label_visibility="collapsed", max_chars=1500, key="message")
                sent = st.form_submit_button("Send", icon=":material/arrow_upward:",
                                             key="send", type="primary")
        if sent:
            submit(message, picks)
        if api.provider == "simulated":
            st.caption("Demo chat · Simulated replies · No OpenRouter calls")
        elif api.provider == "ollama":
            st.caption(f"Local AI · {ollama_model()} · Thinking on · No chat API credits")

    major_carousel()


def school_actions(name, key):
    with st.container(horizontal=True):
        saved = name in s.saved
        st.button("Unsave" if saved else "Save", key="like"+key+name,
                  icon=":material/favorite:" if saved else ":material/favorite_border:",
                  on_click=toggle, args=(s.saved, name))
        comparing = name in s.compare
        st.button("Remove" if comparing else "Compare +", key="add"+key+name,
                  disabled=len(s.compare) >= 3 and not comparing, on_click=toggle, args=(s.compare, name))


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


@st.dialog("College details")
def college_details(name):
    st.subheader(name)
    info = facts()
    if name in info:
        details, cost, adm = info[name]
        st.write(" · ".join(str(details[k]) for k in ("city", "state", "ownership") if details.get(k)))
        st.write("Fall 2023 acceptance rate", percent(adm.get("acceptance_rate_pct")))
        st.write("2023–24 tuition and fees")
        for k in ["in_state", "out_state"]:
            st.write(k.replace("_", "-").title(), money(cost.get(k+"_tuition_plus_fees")))
        sources({"IPEDS costs": cost.get("source_url"), "IPEDS admissions": adm.get("source_url")})
    label("University program sources")
    for discipline, related, url in programs(name):
        st.markdown(f"[{discipline}]({url})" + (f" · Related program — {related}" if related else ""))


def college_list(names):
    if not names:
        st.caption("No colleges saved yet.")
        return
    data = facts()
    for name in names:
        key = CAMPUSES[name][0]
        with st.container(key="school_"+key):
            st.html(f'<div class="section-title">{name}</div>')
            if name in data:
                detail, cost, adm = data[name]
                st.caption(" · ".join(str(detail[k]) for k in ("city", "state", "ownership") if detail.get(k)))
                st.write("In-state", money(cost.get("in_state_tuition_plus_fees")),
                         " · Out-of-state", money(cost.get("out_state_tuition_plus_fees")))
                st.write("Acceptance rate", percent(adm.get("acceptance_rate_pct")))
            if st.button("Explore programs →", key="open"+key, type="tertiary"):
                college_details(name)
            school_actions(name, key)


def comparison():
    banner("Compare colleges", "Select up to three schools to see them side by side.")
    selected = st.multiselect("Universities", list(CAMPUSES), default=s.compare, max_selections=3)
    if selected != s.compare:
        s.compare = selected
        st.rerun()
    if not selected:
        return
    data = facts()
    if not data:
        return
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
                 x="College", y=["In-state", "Out-of-state"], stack=False, color=["#006c70", "#183957"])


def shortlist():
    banner("Your top 3", "See how each college fits your interests and priorities.")
    if api.results is None:
        try:
            with st.spinner("Matching majors, academic evidence and costs…"):
                api.shortlist()
        except Exception:
            st.warning("Couldn't load your matches. Check Ollama and the Supabase connection.")
            st.button("Try again")
            return
    st.caption("Scores measure preference alignment, not admission chances or program quality.")
    if api.results["skipped_missing_data"]:
        st.warning("Some combinations lacked evidence or pricing and were excluded.")
    report = ["CollegeIQ · My shortlist", "IPEDS 2023–24 tuition and fees · Fall 2023 admissions"]
    for i, row in enumerate(api.results["recommendations"], 1):
        name = row["college"]
        title = f"{i}. {name} · {row['discipline']}"
        with st.container(key=f"school_rank{i}"):
            st.subheader(title)
            if row["related_program"]:
                st.warning("Related program — " + row["related_program"])
            summary = (f"{row['score']:.1f}/100 fit · {money(row['estimated_usd'])} tuition and fees · "
                       f"{percent(row['acceptance_rate_pct'])} acceptance")
            st.write(summary)
            if row["pricing_basis"] == "higher_published_rate":
                rates = row["annual_tuition_and_fees_usd"]
                st.caption(f"In-state {money(rates['in_state'])} · Out-of-state {money(rates['out_state'])}")
            if row["over_budget_usd"] is not None:
                st.caption(money(row["over_budget_usd"])+" over your target" if row["over_budget_usd"]
                           else "Within your tuition target")
            with st.expander("Match breakdown and evidence"):
                for field, value in row["points"].items():
                    st.progress(min(value / 100, 1.0), text=f"{field.title()} · {value:.1f} points")
                st.write(row["section"])
                st.text(row["evidence"])
                sources(row["sources"])
            school_actions(name, "rank")
            report.extend(["", title, row["related_program"] or "", summary, row["sources"]["program"]])
    st.download_button("Download my shortlist", "\n".join(report), "CollegeIQ.txt")


with st.container(key="header"):
    cols = st.columns([5, 1, 1, 1], vertical_alignment="center")
    cols[0].html(f'<div class="brand">{CAP}<span>College<span class="brand-iq">IQ</span></span></div>')
    for col, (name, icon, page) in zip(cols[1:], [
            ("Chat", "chat_bubble_outline", "Discover"), ("Compare", "balance", "Compare"),
            ("Saved", "favorite_border", "Saved")]):
        col.button(name, icon=f":material/{icon}:", type="primary" if s.page == page else "tertiary",
                   key="top"+page,
                   on_click=go, args=(page,))

with st.container(key="workspace"):
    left, middle, right = st.columns([19, 55, 26], gap="medium")
    with left:
        path()
    with right:
        profile()
    with middle:
        if s.page == "Discover":
            conversation()
        elif s.page == "Majors":
            banner("Find your major", "Discover skills, career paths and activities to try.")
            major_carousel()
        elif s.page == "My Top 3":
            shortlist()
        elif s.page == "Compare":
            comparison()
        else:
            saved = s.page == "Saved"
            banner("Saved choices" if saved else "Explore colleges", "Open a college to see its program sources.")
            if saved and s.favorite_majors:
                major_carousel(saved_only=True)
            college_list(s.saved if saved else list(CAMPUSES))
        if s.page in ("Colleges", "Compare", "My Top 3", "Saved"):
            st.caption("IPEDS · Fall 2023 institutional admissions and 2023–24 annual tuition and fees before aid. Housing excluded.")
