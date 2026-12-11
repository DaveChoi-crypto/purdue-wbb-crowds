"""The chatbot section: answers questions about the dashboard data with the Groq API.

The API key is read from Streamlit secrets (GROQ_API_KEY) and is never stored in the repo.
If the key is missing or the API fails, the rest of the dashboard keeps working.

How it stays accurate: the model never gets the raw table to read. The app works out the facts
in pandas first (changes, peaks, rank ranges, leaderboards) and only sends the facts for the
schools and seasons the question is about. The example questions don't call the AI at all;
their answers are written from the same numbers the charts use.
"""
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = "https://api.groq.com/openai/v1/chat/completions"  # OpenAI-compatible
DEFAULT_MODEL = "openai/gpt-oss-120b"  # override with the GROQ_MODEL secret
FALLBACK_MODEL = "openai/gpt-oss-20b"  # Groq counts limits per model, so this is a second lane

BOT_NAME = "WBB Record Expert"
MAX_QUESTIONS_PER_SESSION = 8      # per visitor (browser session)
MAX_CALLS_PER_DAY = 300            # shared by everyone using the app
MAX_QUESTION_CHARS = 300
MAX_ANSWER_TOKENS = 450            # answer is under 110 words; the rest is room for thinking
TIMEOUT_SECONDS = 30
SHORT_WAIT = 6                     # on a rate limit, wait and retry once if Groq asks for <= this

NOTES = json.loads((Path(__file__).parent / "data" / "notes.json").read_text())
GROUPS = json.loads((Path(__file__).parent / "data" / "groups.json").read_text())
DRIVERS = json.loads((Path(__file__).parent / "data" / "drivers.json").read_text())


def _model_block() -> str:
    """Short facts from the k-means and game-day sections, so the bot can talk about them."""
    by = {}
    for s in GROUPS["schools"]:
        by.setdefault(s["group"], []).append(s["team"])
    groups = "; ".join(f"{g}: {', '.join(sorted(t))}" for g, t in by.items())
    since = "; ".join(f"{e['feature']} {e['effect']:+.0%}" for e in DRIVERS["eras"]["since"]["effects"])
    before = "; ".join(f"{e['feature']} {e['effect']:+.0%}" for e in DRIVERS["eras"]["before"]["effects"])
    return (f"Model sections. k-means grouped schools by how their crowds moved after COVID (vs the league "
            f"and vs their own pre-COVID level): {groups}. Every Took off school won at least 65% of games "
            f"since 2022-23; Iowa and USC had national stars (Caitlin Clark, JuJu Watkins). "
            f"A random forest predicted 2025-26 game crowds with R2 {DRIVERS['r2_holdout']} "
            f"(last season's average alone: {DRIVERS['r2_baseline']}); the school's usual crowd mattered most. "
            f"Compared with other games at the same school and season, since COVID: {since}. "
            f"Before COVID: {before}.")
COVID_YEAR, BASE_YEAR, LOW_YEAR, LAST_YEAR = 2021, 2019, 2022, 2026  # 2019 = the 2018-19 season

EXAMPLES = [
    "Why did Purdue fall out of the top three?",
    "Which school grew the most since 2018-19?",
    "How did Iowa's crowds change after 2023?",
]

# names people might type -> team name in the data (checked longest first)
ALIASES = {
    "michigan state": "Michigan St", "michigan st": "Michigan St", "msu": "Michigan St",
    "spartans": "Michigan St", "ohio state": "Ohio State", "buckeyes": "Ohio State",
    "osu": "Ohio State", "penn state": "Penn State", "psu": "Penn State", "nittany": "Penn State",
    "michigan": "Michigan", "wolverines": "Michigan", "purdue": "Purdue", "boilermakers": "Purdue",
    "boilers": "Purdue", "mackey": "Purdue", "indiana": "Indiana", "hoosiers": "Indiana",
    "iu": "Indiana", "iowa": "Iowa", "hawkeyes": "Iowa", "caitlin clark": "Iowa", "clark": "Iowa",
    "illinois": "Illinois", "illini": "Illinois", "maryland": "Maryland", "terps": "Maryland",
    "minnesota": "Minnesota", "gophers": "Minnesota", "nebraska": "Nebraska",
    "huskers": "Nebraska", "northwestern": "Northwestern", "wildcats": "Northwestern",
    "oregon": "Oregon", "ducks": "Oregon", "rutgers": "Rutgers", "ucla": "UCLA",
    "bruins": "UCLA", "usc": "USC", "trojans": "USC", "washington": "Washington",
    "huskies": "Washington", "wisconsin": "Wisconsin", "badgers": "Wisconsin",
}


# ---------- facts worked out in pandas ----------
def _n(x) -> str:
    return f"{int(round(x)):,}"


def _signed(x) -> str:
    return f"{'+' if x >= 0 else '-'}{_n(abs(x))}"


def _pct(new, old) -> str:
    return f"{(new / old - 1) * 100:+.0f}%"


def _drop(new, old) -> str:
    return f"{(1 - new / old) * 100:.0f}%"


WORDS = {n: w for n, w in enumerate("zero one two three four five six seven eight nine ten".split())}


def _rank_range(vals) -> str:
    lo, hi = int(min(vals)), int(max(vals))
    return f"#{lo}" if lo == hi else f"#{lo} to #{hi}"


def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot(index="team", columns="season", values=col)


def _school_block(df: pd.DataFrame, team: str, lab) -> str:
    g = df[df.team == team].sort_values("season").set_index("season")
    avg, rk = g.avg_attendance, g["rank"]
    pre, post = [s for s in g.index if s < COVID_YEAR], [s for s in g.index if s > COVID_YEAR]
    seasons = "; ".join(f"{lab(s)}: {_n(avg[s])} fans, rank #{int(rk[s])}, "
                        f"{int(g.wins[s])}-{int(g.losses[s])}" for s in g.index)
    hi, lo = avg.idxmax(), avg.idxmin()
    out = [team.upper(),
           f"By season (average fans per home game, rank of 18, win-loss): {seasons}.",
           f"Highest season: {lab(hi)} ({_n(avg[hi])}). Lowest: {lab(lo)} ({_n(avg[lo])}).",
           f"Rank before COVID: {_rank_range(rk[pre])}. Rank since COVID: {_rank_range(rk[post])}."]
    for start in (BASE_YEAR, LOW_YEAR):
        out.append(f"{lab(start)} to {lab(LAST_YEAR)}: {_n(avg[start])} to {_n(avg[LAST_YEAR])}, "
                   f"change {_signed(avg[LAST_YEAR] - avg[start])} fans "
                   f"({_pct(avg[LAST_YEAR], avg[start])}).")
    if pd.notna(g.capacity.iloc[-1]) and pd.notna(g.fill_rate.iloc[-1]):
        out.append(f"Arena: {g.arena.iloc[-1]}, about {_n(g.capacity.iloc[-1])} seats, "
                   f"{g.fill_rate.iloc[-1] * 100:.0f}% full on average in {lab(g.index[-1])}.")
    return "\n".join(out)


def _league_block(df: pd.DataFrame, lab) -> str:
    w = _wide(df, "avg_attendance")
    league = w.mean()
    lines = ["BIG TEN AVERAGE PER SCHOOL: " + "; ".join(f"{lab(s)} {_n(v)}" for s, v in league.items()),
             f"Big Ten average change {lab(BASE_YEAR)} to {lab(LAST_YEAR)}: "
             f"{_pct(league[LAST_YEAR], league[BASE_YEAR])}; {lab(LOW_YEAR)} to {lab(LAST_YEAR)}: "
             f"{_pct(league[LAST_YEAR], league[LOW_YEAR])}.",
             "TOP 3 EACH SEASON: " + "; ".join(
                 f"{lab(s)}: " + ", ".join(f"{t} {_n(v)}" for t, v in w[s].nlargest(3).items())
                 for s in w.columns),
             f"{lab(LAST_YEAR)} RANKING: " + ", ".join(
                 f"#{i} {t} {_n(v)}"
                 for i, (t, v) in enumerate(w[LAST_YEAR].sort_values(ascending=False).items(), 1))]
    for start in (BASE_YEAR, LOW_YEAR):
        ch = (w[LAST_YEAR] - w[start]).sort_values(ascending=False)
        lines.append(f"CHANGE IN FANS {lab(start)} TO {lab(LAST_YEAR)}, most to least: " + ", ".join(
            f"{t} {_signed(v)} ({_pct(w.loc[t, LAST_YEAR], w.loc[t, start])})" for t, v in ch.items()))
    return "\n".join(lines)


def _season_block(df: pd.DataFrame, season: int, lab) -> str:
    s = df[df.season == season].sort_values("avg_attendance", ascending=False)
    return f"FULL {lab(season)} RANKING: " + ", ".join(
        f"#{int(r['rank'])} {r.team} {_n(r.avg_attendance)}" for _, r in s.iterrows())


def _extra_notes(team: str) -> str:
    if team == "Purdue":
        wk = {(x["era"], x["day"]): x["median"] for x in NOTES["purdue_weekday_weekend"]}
        iu = NOTES["purdue_indiana"]
        return (f"Purdue notes: median home game 6,017 in 2018-19 and 5,203 in 2025-26. In 2023-24 one "
                f"home game vs Iowa drew 14,876, so that season's median (5,205) is fairer than the "
                f"average. Since COVID the median weeknight game drew {_n(wk[('since', 'weekday')])} vs "
                f"{_n(wk[('since', 'weekend')])} on weekends (before COVID {_n(wk[('before', 'weekday')])} "
                f"vs {_n(wk[('before', 'weekend')])}). Indiana home games since 2021-22 averaged "
                f"{_n(iu['indiana_avg'])}; 5 of Purdue's 7 biggest home crowds since then were vs Indiana. "
                f"Purdue's numbers vary much more game to game since COVID, which might mean the "
                f"counting method changed (not confirmed).")
    if team == "Iowa":
        so = "; ".join(f"{x['sold_out']} of {x['games']} home games in "
                       f"{x['season'] - 1}-{str(x['season'])[-2:]}" for x in NOTES["iowa_sellouts"])
        r = NOTES["iowa_road_2024"]
        return (f"Iowa notes: games listed as sold out (14,998): {so}. In 2023-24 Iowa's {r['games']} road "
                f"games averaged {_n(r['iowa_away'])} fans, vs {_n(r['hosts_other'])} for the same hosts' "
                f"other home games.")
    return ""


def _schools_in(text: str) -> list:
    t = " " + re.sub(r"[^a-z ]", " ", text.lower()) + " "
    found = []
    for alias in sorted(ALIASES, key=len, reverse=True):
        if f" {alias} " in t:
            t = t.replace(f" {alias} ", " ")  # so "michigan state" doesn't also count as "michigan"
            if ALIASES[alias] not in found:
                found.append(ALIASES[alias])
    return found


def _seasons_in(text: str, seasons) -> list:
    hits = [2000 + int(b) for _, b in re.findall(r"20(\d\d)\s*[-/]\s*(?:20)?(\d\d)", text)]
    return [s for s in hits if s in set(seasons)]


def _system_prompt(df: pd.DataFrame, lab, question: str) -> str:
    teams = _schools_in(question) or ["Purdue"]
    blocks = [_league_block(df, lab), _model_block()]
    blocks += [_season_block(df, s, lab) for s in _seasons_in(question, df.season.unique())[:2]]
    for team in teams[:3]:
        blocks.append(_school_block(df, team, lab))
        if _extra_notes(team):
            blocks.append(_extra_notes(team))
    facts = "\n\n".join(blocks)
    return f"""You are {BOT_NAME}, a helper inside a student dashboard about home attendance in Big Ten
women's basketball (Boiler Up Hammer Data Challenge 2026).

Rules:
- Use only the facts below, copied exactly as written (6,544 stays 6,544, never "about 6,500").
  All changes and rankings are already worked out: do not compute new ones.
- There is no 2020-21 data (COVID). Never mention 2020-21.
- For Purdue's rank say "#2 to #3 before COVID and #6 to #8 since".
- If asked why, say what the numbers show, then that the data can't prove the reason.
- If the facts don't cover the question, say so in one sentence and suggest something you can answer.
  Never invent numbers, players, coaches or events. Politely decline anything off topic.
- Under 110 words, plain English, no tables, no em dashes.

Facts (average fans per regular-season home game with reported attendance, neutral-site and
postseason games left out; 18 schools grouped by their 2025-26 conference, so UCLA, USC, Oregon and
Washington were in the Pac-12 before 2024-25; ranks 6 to 10 are often only a few hundred fans apart):

{facts}"""


# ---------- answers to the example buttons, written from the data (no AI call) ----------
def _example_answer(i: int, df: pd.DataFrame, lab) -> str:
    w, r = _wide(df, "avg_attendance"), _wide(df, "rank")
    league = w.mean()
    if i == 0:
        p, rk = w.loc["Purdue"], r.loc["Purdue"]
        pre = [s for s in w.columns if s < COVID_YEAR]
        post = [s for s in w.columns if s > COVID_YEAR]
        last_pre = pre[-1]
        passed = [t for t in r.index
                  if r.loc[t, LAST_YEAR] < rk[LAST_YEAR] and r.loc[t, BASE_YEAR] > rk[BASE_YEAR]]
        return (f"Purdue was {_rank_range(rk[pre])} every season from {lab(pre[0])} to {lab(last_pre)}. "
                f"The big drop happened across the COVID break: its average went from {_n(p[last_pre])} in "
                f"{lab(last_pre)} to {_n(p[LOW_YEAR])} in {lab(LOW_YEAR)} (down {_drop(p[LOW_YEAR], p[last_pre])}), "
                f"while the Big Ten average fell less ({_n(league[last_pre])} to {_n(league[LOW_YEAR])}). "
                f"Since then Purdue grew {_pct(p[LAST_YEAR], p[LOW_YEAR])[1:]} to {_n(p[LAST_YEAR])}, about the "
                f"same pace as the league ({_pct(league[LAST_YEAR], league[LOW_YEAR])[1:]}), so it never made "
                f"up the gap. {str(WORDS.get(len(passed), len(passed))).capitalize()} schools that drew less than Purdue in {lab(BASE_YEAR)} draw more now, "
                f"and its rank since COVID is {_rank_range(rk[post])}. The data can't say why. Purdue's "
                f"game-to-game numbers also got much more uneven after COVID, so a change in how crowds are "
                f"counted is possible too.")
    if i == 1:
        ch = (w[LAST_YEAR] - w[BASE_YEAR]).sort_values(ascending=False)
        pc = (w[LAST_YEAR] / w[BASE_YEAR] - 1).sort_values(ascending=False)
        a, b, c = ch.index[0], ch.index[1], pc.index[0]
        return (f"In raw fans it's {a}: from {_n(w.loc[a, BASE_YEAR])} per home game in {lab(BASE_YEAR)} to "
                f"{_n(w.loc[a, LAST_YEAR])} in {lab(LAST_YEAR)}, a gain of {_n(ch[a])}. {b} is next "
                f"({_signed(ch[b])}). In percent the leader is {c}, which went from {_n(w.loc[c, BASE_YEAR])} "
                f"to {_n(w.loc[c, LAST_YEAR])} ({_pct(w.loc[c, LAST_YEAR], w.loc[c, BASE_YEAR])}), mostly "
                f"because it started so low. Purdue went the other way, down {_n(abs(ch['Purdue']))} fans "
                f"({_pct(w.loc['Purdue', LAST_YEAR], w.loc['Purdue', BASE_YEAR])}).")
    io = w.loc["Iowa"]
    so = {x["season"]: x for x in NOTES["iowa_sellouts"]}
    rd = NOTES["iowa_road_2024"]
    s24, s26 = so[2024], so[LAST_YEAR]
    sold24 = (f"all {s24['games']} of its" if s24["sold_out"] == s24["games"]
              else f"{s24['sold_out']} of its {s24['games']}")
    return (f"Iowa was already rising: {_n(io[LOW_YEAR])} per home game in {lab(LOW_YEAR)} and "
            f"{_n(io[2023])} in {lab(2023)}. In {lab(2024)} it hit {_n(io[2024])}, and "
            f"{sold24} home games were listed as sold out. It has stayed "
            f"there since ({_n(io[2025])} in {lab(2025)}, {_n(io[LAST_YEAR])} in {lab(LAST_YEAR)} with "
            f"{s26['sold_out']} of {s26['games']} sold out), #1 in the Big Ten every season since "
            f"{lab(2023)}. So the flat line means a full arena, and the number can't really go higher. "
            f"Iowa also packed other gyms: in {lab(2024)} its {rd['games']} road games averaged "
            f"{_n(rd['iowa_away'])}, vs {_n(rd['hosts_other'])} for the same hosts' other games.")


# ---------- talking to Groq ----------
@st.cache_resource
def _daily_counter() -> dict:
    """One counter shared by all sessions on this server, reset each day."""
    return {"day": time.strftime("%Y-%m-%d"), "calls": 0}


@st.cache_resource
def _answer_cache() -> dict:
    """Same first question from different visitors -> one API call."""
    return {}


def _daily_quota_left() -> bool:
    c = _daily_counter()
    today = time.strftime("%Y-%m-%d")
    if c["day"] != today:
        c["day"], c["calls"] = today, 0
    return c["calls"] < MAX_CALLS_PER_DAY


class LLMError(Exception):
    def __init__(self, status: int, user_message: str, retry_after: float = 0):
        super().__init__(f"HTTP {status}")
        self.status, self.user_message, self.retry_after = status, user_message, retry_after


USER_MESSAGES = {
    401: "The AI service rejected the app's key. The dashboard owner needs to check it.",
    404: "The AI model name isn't available. The dashboard owner needs to update it.",
    413: "That request was too big for the AI service. Try a shorter question.",
}


def _payload(model: str, messages: list) -> dict:
    body = {"model": model, "messages": messages, "temperature": 0.1,
            "max_completion_tokens": MAX_ANSWER_TOKENS}
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"  # the facts are already worked out, so little thinking needed
    return body


def _clean(text: str) -> str:
    """House style: no em or en dashes in the answer."""
    text = text.replace(" \u2014 ", ", ").replace("\u2014", ", ")
    return text.replace(" \u2013 ", ", ")


def _post_once(model: str, messages: list) -> str:
    key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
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
        try:
            wait = float(resp.headers.get("retry-after", 0))
        except ValueError:
            wait = 0
        raise LLMError(resp.status_code, USER_MESSAGES.get(
            resp.status_code, "Sorry, the AI service returned an error. Please try again in a minute."), wait)
    choice = resp.json()["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    if not text:  # ran out of tokens while thinking
        print(f"[chatbot] empty answer, finish_reason={choice.get('finish_reason')}", file=sys.stderr, flush=True)
        raise LLMError(200, "Sorry, I lost my train of thought. Could you ask that a bit more simply?")
    return _clean(text)


def _ask_llm(messages: list) -> str:
    """Ask the main model. On a rate limit, wait briefly or switch to the second model."""
    model = str(st.secrets.get("GROQ_MODEL", DEFAULT_MODEL)).strip()
    tries = [model] + ([FALLBACK_MODEL] if model != FALLBACK_MODEL else [])
    wait = 0
    for m in tries:
        try:
            return _post_once(m, messages)
        except LLMError as e:
            if e.status != 429:
                raise
            wait = max(wait, e.retry_after)
            if 0 < e.retry_after <= SHORT_WAIT:
                time.sleep(e.retry_after)
                try:
                    return _post_once(m, messages)
                except LLMError as e2:
                    if e2.status != 429:
                        raise
                    wait = max(wait, e2.retry_after)
    secs = f"about {int(wait) + 1} seconds" if wait else "a minute"
    raise LLMError(429, f"A lot of people are asking right now. Please try again in {secs}.")


def _has_key() -> bool:
    try:
        return bool(st.secrets.get("GROQ_API_KEY"))
    except Exception:  # no secrets file at all
        return False


# ---------- the chat UI ----------
def render(df: pd.DataFrame, season_label, gold: str) -> None:
    """Draw the chat section. df must have team, season, avg_attendance, rank, wins, losses,
    arena, capacity and fill_rate."""
    st.session_state.setdefault("chat", [])
    st.session_state.setdefault("asked", 0)
    with st.container(border=True):  # inside a container the chat box stays inline, not pinned
        _render_inner(df, season_label)


def _render_inner(df: pd.DataFrame, season_label) -> None:
    if not _has_key():
        st.info(f"{BOT_NAME} is offline right now. The charts above still have every number.")
        return

    left = MAX_QUESTIONS_PER_SESSION - st.session_state.asked

    # example questions stay visible; each click shows its answer (these don't use up questions)
    st.caption("Try one of these:")
    picked = None
    for i, q in enumerate(EXAMPLES):  # stacked, so they fit a narrow column
        if st.button(q, width="stretch", key=f"ex_{i}"):
            picked = i

    history_box = st.container()
    with history_box:
        for m in st.session_state.chat:
            with st.chat_message(m["role"], avatar="🏀" if m["role"] == "assistant" else None):
                st.markdown(m["content"])
                if m.get("checked"):
                    st.caption("Written from the dashboard's data, no AI needed.")

    noun = "question" if left == 1 else "questions"
    typed = st.chat_input(f"Ask your own question ({left} {noun} left in this visit)",
                          max_chars=MAX_QUESTION_CHARS, disabled=left <= 0)
    if left <= 0:
        st.caption("You've used all your own questions for this visit. The examples above still work.")

    if picked is not None:
        st.session_state.chat += [
            {"role": "user", "content": EXAMPLES[picked]},
            {"role": "assistant", "content": _example_answer(picked, df, season_label), "checked": True}]
        st.rerun()
    if not typed:
        return

    with history_box:
        with st.chat_message("user"):
            st.markdown(typed)
        with st.chat_message("assistant", avatar="🏀"):
            with st.spinner("Checking the record book..."):
                answer, ok = _answer(typed, df, season_label)
    st.session_state.chat += [{"role": "user", "content": typed, "error": not ok},
                              {"role": "assistant", "content": answer, "error": not ok}]
    st.rerun()  # redraw so the counter and history are up to date


def _answer(question: str, df: pd.DataFrame, season_label) -> tuple:
    """Returns (text, ok). Only answers that worked use up a question."""
    # keep the last good exchange so follow-ups like "what about Iowa?" make sense
    good = [m for m in st.session_state.chat if not m.get("error")]
    history = [{"role": m["role"], "content": m["content"]} for m in good[-2:]]
    cache_key = question.strip().lower() if not history else None
    if cache_key and cache_key in _answer_cache():
        st.session_state.asked += 1
        return _answer_cache()[cache_key], True
    if not _daily_quota_left():
        return f"{BOT_NAME} has hit today's limit. Please come back tomorrow.", False
    # facts for the schools named now; a follow-up with no school keeps the last question's schools
    last_user = history[0]["content"] if history else ""
    focus = question if _schools_in(question) else f"{question} {' '.join(_schools_in(last_user))}"
    system = _system_prompt(df, season_label, focus)
    messages = [{"role": "system", "content": system}] + history + [{"role": "user", "content": question}]
    try:
        answer = _ask_llm(messages)
    except LLMError as e:
        return e.user_message, False
    except Exception as e:  # unexpected response shape
        print(f"[chatbot] unexpected error: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return "Sorry, something went wrong with the AI service. Please try again in a minute.", False
    _daily_counter()["calls"] += 1
    st.session_state.asked += 1
    if cache_key and len(_answer_cache()) < 500:
        _answer_cache()[cache_key] = answer
    return answer, True
