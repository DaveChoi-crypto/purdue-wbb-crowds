"""The chatbot section: answers questions about the dashboard data with the Groq API.

The API key is read from Streamlit secrets (GROQ_API_KEY) and is never stored in the repo.
If the key is missing or the API fails, the rest of the dashboard keeps working.
"""
import time

import pandas as pd
import requests
import streamlit as st

API_URL = "https://api.groq.com/openai/v1/chat/completions"  # OpenAI-compatible
DEFAULT_MODEL = "llama-3.3-70b-versatile"  # a production model on Groq; override with GROQ_MODEL

BOT_NAME = "WBB Record Expert"
MAX_QUESTIONS_PER_SESSION = 8      # per visitor (browser session)
MAX_CALLS_PER_DAY = 300            # shared by everyone using the app
MAX_QUESTION_CHARS = 300
MAX_ANSWER_TOKENS = 450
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
    """Give the model the exact table the dashboard uses, so it answers from data only."""
    t = df.copy()
    t["season"] = t.season.map(season_label)
    t["record"] = t.wins.astype(int).astype(str) + "-" + t.losses.astype(int).astype(str)
    t = t[["team", "season", "avg_attendance", "median_attendance", "rank", "fill_rate",
           "home_games", "max_attendance", "record"]]
    table = t.to_csv(index=False)
    return f"""You are {BOT_NAME}, a helper inside a student dashboard for the Boiler Up Hammer Data
Challenge 2026. The dashboard is about home attendance in Big Ten women's basketball.

Rules:
- Answer only from the table below. If the table can't answer the question, say so in one sentence
  and suggest a question it can answer.
- Do not invent numbers, players, coaches or events. You may say that something is outside this data.
- Correlation is not cause. If someone asks "why", describe what the numbers show and say the data
  can't prove the reason.
- Keep answers under 120 words, plain English, no tables. Use exact numbers from the table.
- Stay on topic (this dataset and women's college basketball attendance). Politely decline anything else.

About the data: average fans per regular-season home game with reported attendance, neutral-site and
postseason games left out. Schools are grouped by their 2025-26 conference (UCLA, USC, Oregon and
Washington were in the Pac-12 before 2024-25). 2020-21 is left out because of COVID. rank is the
school's rank among the 18 schools that season (1 = biggest crowds). record is the full-season
win-loss record. median_attendance is the median home game. fill_rate is average fans divided by
the largest listed capacity of the school's main arena. Ranks 6 to 10 are often only a few hundred
fans apart. Purdue's game-to-game numbers were much more uneven after COVID, which might mean the
counting method changed; this is not confirmed. In 2023-24 one Purdue home game vs Iowa drew 14,876,
which lifts that season's average (median 5,205). Since COVID, Purdue's median weeknight home game drew 3,610 vs 5,012 on weekends (before COVID 5,864 vs 6,057), and the Indiana home game averaged 10,721 vs a 3,814 median for other home games. One typo game (Michigan State vs Michigan, Feb 24 2019, listed at 111,368) was dropped.

Table (CSV):
{table}"""


def _ask_llm(messages: list) -> str:
    key = st.secrets.get("GROQ_API_KEY")
    model = st.secrets.get("GROQ_MODEL", DEFAULT_MODEL)
    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model, "messages": messages, "temperature": 0.2,
              "max_completion_tokens": MAX_ANSWER_TOKENS},
        timeout=TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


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

    # example questions as one-click chips
    picked = None
    if not st.session_state.chat:
        st.caption("Try one of these:")
        for q in EXAMPLES:  # stacked, so they fit a narrow column
            if st.button(q, width="stretch", key=f"ex_{q}"):
                picked = q

    for m in st.session_state.chat:
        with st.chat_message(m["role"], avatar="🏀" if m["role"] == "assistant" else None):
            st.markdown(m["content"])

    typed = st.chat_input(f"Ask about Big Ten crowds ({left} left)",
                          max_chars=MAX_QUESTION_CHARS, disabled=left <= 0)
    question = picked or typed
    if left <= 0:
        st.caption("You've used all your questions for this visit. Thanks for trying it!")
    if not question:
        return

    st.session_state.chat.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🏀"):
        if not _daily_quota_left():
            answer = f"{BOT_NAME} has hit today's limit. Please come back tomorrow."
        else:
            history = st.session_state.chat[-6:]  # keep the prompt short
            messages = [{"role": "system", "content": _system_prompt(df, season_label)}] + history
            try:
                with st.spinner("Checking the record book..."):
                    answer = _ask_llm(messages)
                _daily_counter()["calls"] += 1
                st.session_state.asked += 1
            except Exception:
                answer = "Sorry, I couldn't reach the AI service just now. Please try again in a minute."
        st.markdown(answer)
    st.session_state.chat.append({"role": "assistant", "content": answer})
