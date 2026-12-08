"""The chatbot section: answers questions about the dashboard data with the Groq API.

The API key is read from Streamlit secrets (GROQ_API_KEY) and is never stored in the repo.
If the key is missing or the API fails, the rest of the dashboard keeps working.
"""
import sys
import time

import pandas as pd
import requests
import streamlit as st

API_URL = "https://api.groq.com/openai/v1/chat/completions"  # OpenAI-compatible
DEFAULT_MODEL = "openai/gpt-oss-120b"  # a production model on Groq; override with GROQ_MODEL

BOT_NAME = "WBB Record Expert"
MAX_QUESTIONS_PER_SESSION = 8      # per visitor (browser session)
MAX_CALLS_PER_DAY = 300            # shared by everyone using the app
MAX_QUESTION_CHARS = 300
MAX_ANSWER_TOKENS = 700           # gpt-oss also spends a few tokens thinking
TIMEOUT_SECONDS = 30

EXAMPLES = [
    "Why did Purdue fall out of the top three?",
    "Which school grew the most since 2018-19?",
    "How did Iowa's crowds change after 2023?",
]


@st.cache_resource
def _daily_counter() -> dict:
    """One counter shared by all sessions on this server, reset each day."""
    return {"day": time.strftime("%Y-%m-%d"), "calls": 0}


def _daily_quota_left() -> bool:
    c = _daily_counter()
    today = time.strftime("%Y-%m-%d")
    if c["day"] != today:
        c["day"], c["calls"] = today, 0
    return c["calls"] < MAX_CALLS_PER_DAY


def _system_prompt(df: pd.DataFrame, season_label) -> str:
    """Give the model the dashboard's numbers in a compact form (keeps the request small enough
    for Groq's free-tier tokens-per-minute limit), so it answers from data only."""
    lines = []
    for team, g in df.sort_values("season").groupby("team"):
        # every value carries its season so the model can't shift columns
        vals = "; ".join(f"{season_label(r.season)} {int(r.avg_attendance)} #{int(r['rank'])} "
                         f"{int(r.wins)}-{int(r.losses)}" for _, r in g.iterrows())
        lines.append(f"{team}: {vals}")
    table = "\n".join(lines)
    return f"""You are {BOT_NAME}, a helper inside a student dashboard for the Boiler Up Hammer Data
Challenge 2026 about home attendance in Big Ten women's basketball.

Rules:
- Answer only from the data below. Quote exact numbers from it (no rounding like "about 6,000").
  Before you quote a season, number or win-loss record, check it against that school's line.
- The seasons are 2016-17, 2017-18, 2018-19, 2019-20, then 2021-22 to 2025-26. There is NO 2020-21
  data (COVID). Never mention 2020-21 numbers.
- When talking about Purdue's rank, say it was #2 to #3 before COVID and #6 to #8 since.
- If asked "why", describe what the numbers show, then say the data can't prove the reason. Do not
  say one thing caused another.
- If the data can't answer, say so in one sentence and suggest a question it can answer. Never
  invent numbers, players, coaches or events. Politely decline anything off topic.
- Under 110 words, plain English, no tables, no em dashes.

Data: average fans per regular-season home game with reported attendance (neutral-site and
postseason games left out), the school's rank among the 18 schools that season (1 = biggest), and
the full-season win-loss record. Schools are grouped by their 2025-26 conference (UCLA, USC, Oregon
and Washington were in the Pac-12 before 2024-25). 2020-21 is left out (COVID). Ranks 6 to 10 are
often only a few hundred fans apart.

Extra facts: Purdue's median home game was 6,017 in 2018-19 and 5,203 in 2025-26. In 2023-24 one
Purdue home game vs Iowa drew 14,876 (median that season 5,205). Mackey Arena seats about 14,804
(about 35% full in 2025-26, 44% in 2018-19). Since COVID, Purdue's median weeknight home game drew
3,610 vs 5,012 on weekends (before COVID 5,864 vs 6,057). The Indiana home game averaged 10,721
since 2021-22; 5 of Purdue's 7 biggest home crowds since then were against Indiana. Purdue's crowds
vary much more game to game since COVID, which might mean the counting method changed (not
confirmed). Iowa's home games were listed as sold out (14,998) in all of 2023-24 and 2024-25.

Each entry: season, average fans per home game, rank, win-loss record.
{table}"""


class LLMError(Exception):
    def __init__(self, status: int, user_message: str):
        super().__init__(f"HTTP {status}")
        self.status, self.user_message = status, user_message


USER_MESSAGES = {
    401: "The AI service rejected the app's key. The dashboard owner needs to check it.",
    404: "The AI model name isn't available. The dashboard owner needs to update it.",
    413: "That request was too big for the AI service. Try a shorter question.",
    429: "The AI service is busy right now (rate limit). Please try again in a minute.",
}


def _payload(model: str, messages: list) -> dict:
    body = {"model": model, "messages": messages, "temperature": 0.2,
            "max_completion_tokens": MAX_ANSWER_TOKENS}
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"  # short answers, fewer tokens
    return body


def _clean(text: str) -> str:
    """House style: no em or en dashes in the answer."""
    text = text.replace(" \u2014 ", ", ").replace("\u2014", ", ")
    return text.replace(" \u2013 ", ", ")


def _ask_llm(messages: list) -> str:
    key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
    model = str(st.secrets.get("GROQ_MODEL", DEFAULT_MODEL)).strip()
    try:
        resp = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                     "User-Agent": "hammer-wbb-dashboard/1.0"},
            json=_payload(model, messages),
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException as e:
        # shows up under "Manage app" > logs on Streamlit Cloud; the key is never printed
        print(f"[chatbot] network error calling Groq: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        raise LLMError(0, "Sorry, I couldn't reach the AI service just now. Please try again in a minute.")
    if resp.status_code != 200:
        print(f"[chatbot] Groq returned HTTP {resp.status_code} (model={model}): {resp.text[:300]}",
              file=sys.stderr, flush=True)
        raise LLMError(resp.status_code, USER_MESSAGES.get(
            resp.status_code, "Sorry, the AI service returned an error. Please try again in a minute."))
    return _clean(resp.json()["choices"][0]["message"]["content"].strip())


def _has_key() -> bool:
    try:
        return bool(st.secrets.get("GROQ_API_KEY"))
    except Exception:  # no secrets file at all
        return False


def render(df: pd.DataFrame, season_label, gold: str) -> None:
    """Draw the chat section. df must have team, season, avg_attendance, rank, wins, losses."""
    st.session_state.setdefault("chat", [])
    st.session_state.setdefault("asked", 0)
    with st.container(border=True):  # inside a container the chat box stays inline, not pinned
        _render_inner(df, season_label)


def _render_inner(df: pd.DataFrame, season_label) -> None:
    if not _has_key():
        st.info(f"{BOT_NAME} is offline right now. The charts above still have every number.")
        return

    left = MAX_QUESTIONS_PER_SESSION - st.session_state.asked

    # example questions stay visible; each click asks that question
    st.caption("Try one of these:")
    picked = None
    for q in EXAMPLES:  # stacked, so they fit a narrow column
        if st.button(q, width="stretch", key=f"ex_{q}", disabled=left <= 0):
            picked = q

    history_box = st.container()
    with history_box:
        for m in st.session_state.chat:
            with st.chat_message(m["role"], avatar="🏀" if m["role"] == "assistant" else None):
                st.markdown(m["content"])

    noun = "question" if left == 1 else "questions"
    typed = st.chat_input(f"Ask about Big Ten crowds ({left} {noun} left in this visit)",
                          max_chars=MAX_QUESTION_CHARS, disabled=left <= 0)
    if left <= 0:
        st.caption("You've used all your questions for this visit. Thanks for trying it!")
    question = picked or typed
    if not question:
        return

    with history_box:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🏀"):
            with st.spinner("Checking the record book..."):
                answer = _answer(question, df, season_label)
    st.session_state.chat += [{"role": "user", "content": question},
                              {"role": "assistant", "content": answer}]
    st.rerun()  # redraw so the counter and history are up to date


def _answer(question: str, df: pd.DataFrame, season_label) -> str:
    if not _daily_quota_left():
        return f"{BOT_NAME} has hit today's limit. Please come back tomorrow."
    history = st.session_state.chat[-4:] + [{"role": "user", "content": question}]
    messages = [{"role": "system", "content": _system_prompt(df, season_label)}] + history
    try:
        answer = _ask_llm(messages)
    except LLMError as e:
        return e.user_message
    except Exception as e:  # unexpected response shape
        print(f"[chatbot] unexpected error: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return "Sorry, something went wrong with the AI service. Please try again in a minute."
    _daily_counter()["calls"] += 1
    st.session_state.asked += 1
    return answer
