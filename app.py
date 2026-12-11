"""Purdue women's basketball crowds in the Big Ten, 2016-17 to 2025-26.

Boiler Up Hammer Data Challenge 2026 (student track).
Data: NCAA Women's Basketball dataset (ESPN via SportsDataverse), games + teams + team_box tables.
School locations are campus coordinates I added by hand (public information).
Run locally with:  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import chatbot

# ---------- settings ----------
HERE = Path(__file__).parent
DATA_FILE = HERE / "data" / "big_ten_attendance_by_season.csv"
NOTES = json.loads((HERE / "data" / "notes.json").read_text())
GROUPS = json.loads((HERE / "data" / "groups.json").read_text())    # from build_models.py
DRIVERS = json.loads((HERE / "data" / "drivers.json").read_text())  # from build_models.py
# Seasons each player was on the roster, as listed in the game_box table.
STARS_ON = {"Iowa": ("Caitlin Clark", [2021, 2022, 2023, 2024]),
            "USC": ("JuJu Watkins", [2024, 2025]),
            "Oregon": ("Sabrina Ionescu", [2017, 2018, 2019, 2020])}
DEFAULT_FOCUS = "Purdue"
DEFAULT_BASE = 2019    # 2018-19, last full season before COVID
DEFAULT_END = 2026     # 2025-26
COVID_SEASON = 2021    # 2020-21, almost no fans allowed, left out

GOLD = "#C28E0E"        # the one highlight color
GOLD_LIGHT = "#E8C77A"  # gold text on the dark hero only
INK = "#151515"
MUTED = "#6B6B6B"
FAINT = "#E6E6E6"       # every other school
BAND = "rgba(0,0,0,0.06)"
FONT = "Inter, Helvetica, Arial, sans-serif"

# Campus coordinates (lat, lon), entered by hand.
LOCATIONS = {
    "Illinois": (40.102, -88.227), "Indiana": (39.165, -86.526), "Iowa": (41.661, -91.530),
    "Maryland": (38.987, -76.943), "Michigan": (42.278, -83.738), "Michigan St": (42.725, -84.479),
    "Minnesota": (44.974, -93.228), "Nebraska": (40.820, -96.701), "Northwestern": (42.057, -87.675),
    "Ohio State": (40.007, -83.031), "Oregon": (44.045, -123.073), "Penn State": (40.798, -77.860),
    "Purdue": (40.424, -86.921), "Rutgers": (40.501, -74.447), "UCLA": (34.069, -118.445),
    "USC": (34.022, -118.285), "Washington": (47.655, -122.304), "Wisconsin": (43.077, -89.413),
}

st.set_page_config(page_title="Purdue's crowds in the Big Ten", layout="wide",
                   initial_sidebar_state="collapsed")


# Phones get simpler chart layouts (Plotly sizes are set in Python, so CSS alone can't fix them).
try:
    _ua = st.context.headers.get("User-Agent", "") or ""
except Exception:
    _ua = ""
IS_PHONE = any(k in _ua for k in ("iPhone", "Android", "Mobi"))

# ---------- helpers ----------
def season_label(season: int) -> str:
    """2019 -> '2018-19'."""
    return f"{season - 1}-{str(season)[-2:]}"


def minus(text: str) -> str:
    """Use a real minus sign in numbers."""
    return text.replace("-", "−")


def ordinal(n: int) -> str:
    n = int(n)
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def rank_range(values) -> str:
    lo, hi = int(min(values)), int(max(values))
    return f"#{lo}" if lo == hi else f"#{lo}–{hi}"


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    df = df[df.season != COVID_SEASON].copy()
    df["rank"] = df.groupby("season").avg_attendance.rank(ascending=False, method="min").astype(int)
    return df


df = load_data()
all_seasons = sorted(df.season.unique())
pre = [s for s in all_seasons if s < COVID_SEASON]
post = [s for s in all_seasons if s > COVID_SEASON]
wide_all = df.pivot(index="team", columns="season", values="avg_attendance")
median_all = df.pivot(index="team", columns="season", values="median_attendance")
ranks_all = df.pivot(index="team", columns="season", values="rank")
teams = sorted(wide_all.index)
n_teams = len(teams)
min_games = int(df.home_games.min())
t_labels = [season_label(s) for s in all_seasons]
gap = t_labels.index(season_label(COVID_SEASON + 1)) - 0.5
league_all = wide_all.mean()

# ---------- page style ----------
st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  html, body, [class*="css"], .stMarkdown, .stMarkdown p {{ font-family: {FONT}; }}
  header[data-testid="stHeader"], footer, #MainMenu, [data-testid="stToolbar"] {{ display: none; }}
  .block-container {{ max-width: 1180px; padding-top: 0; padding-bottom: 4rem; }}
  .st-key-hero {{ background: {INK}; border-radius: 0 0 22px 22px; padding: 44px 48px 28px;
                  margin: 0 -1rem 20px; }}
  .st-key-hero p, .st-key-hero label {{ color: #BDBDBD; }}
  .kicker {{ color: {GOLD_LIGHT}; font-size: 0.78rem; font-weight: 600;
             letter-spacing: 0.14em; text-transform: uppercase; }}
  .hero-h1 {{ font-family: {FONT}; font-size: 2.05rem; line-height: 1.1; font-weight: 800;
              color: #fff; margin: 14px 0 16px; letter-spacing: -0.02em; }}
  .hero-dek {{ color: #BDBDBD; font-size: 1.08rem; line-height: 1.55; }}
  .rankflip {{ display: flex; align-items: flex-end; gap: 22px; margin-top: 30px; }}
  .rankflip .num {{ font-size: 3rem; font-weight: 800; line-height: 0.9; letter-spacing: -0.03em;
                    white-space: nowrap; }}
  .rankflip .old {{ color: #8A8A8A; }}
  .rankflip .new {{ color: {GOLD_LIGHT}; }}
  .rankflip .arrow {{ color: #6F6F6F; font-size: 2rem; padding-bottom: 6px; }}
  .rankflip .cap {{ color: #9A9A9A; font-size: 0.82rem; margin-top: 8px; }}
  .map-key {{ color: #9A9A9A; font-size: 0.8rem; line-height: 1.6; }}
  .map-key .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%;
                   margin: 0 5px -1px 12px; }}
  .controls-label {{ color: {MUTED}; font-size: 0.78rem; font-weight: 600; letter-spacing: 0.1em;
                     text-transform: uppercase; margin: 6px 0 2px; }}
  .cards {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin: 18px 0 44px; }}
  .card {{ border: 1px solid #ECECEC; border-radius: 14px; padding: 20px 22px; background: #fff; }}
  .card .label {{ color: {MUTED}; font-size: 0.82rem; font-weight: 500; }}
  .card .value {{ color: {INK}; font-size: 1.9rem; font-weight: 700; margin-top: 6px;
                  letter-spacing: -0.01em; }}
  .card .value.gold {{ color: {GOLD}; }}
  .card .note {{ color: {MUTED}; font-size: 0.85rem; margin-top: 4px; }}
  .section-num {{ color: {GOLD}; font-weight: 700; font-size: 0.8rem; letter-spacing: 0.12em;
                  margin-top: 12px; }}
  .section-title {{ color: {INK}; font-size: 1.55rem; font-weight: 700; margin: 4px 0 4px;
                    letter-spacing: -0.01em; }}
  .section-dek {{ color: {MUTED}; font-size: 1rem; margin-bottom: 6px; max-width: 800px; }}
  .writeup {{ max-width: 760px; }}
  .writeup p {{ font-size: 1.04rem; line-height: 1.7; color: #2A2A2A; }}
  .method {{ background: #F7F6F2; border-radius: 14px; padding: 22px 24px; font-size: 0.9rem;
             color: #3A3A3A; line-height: 1.6; margin-bottom: 14px; }}
  .method b {{ color: {INK}; }}
  .obs {{ border: 1px solid #ECECEC; border-radius: 14px; padding: 22px 24px; height: 100%; }}
  .obs h4 {{ font-family: {FONT}; font-size: 1.05rem; font-weight: 700; color: {INK}; margin: 0 0 6px; }}
  .obs p {{ color: #3A3A3A; font-size: 0.93rem; line-height: 1.55; margin: 0 0 14px; }}
  .bar-row {{ display: grid; grid-template-columns: 150px 1fr 60px; align-items: center; gap: 10px;
              margin: 7px 0; font-size: 0.85rem; color: {MUTED}; }}
  .bar-track {{ background: #F3F3F3; border-radius: 4px; height: 14px; }}
  .bar-fill {{ height: 14px; border-radius: 4px; background: #9A9A9A; }}
  .bar-fill.gold {{ background: {GOLD}; }}
  .bar-val {{ color: {INK}; font-weight: 600; text-align: right; }}
  .sub-h {{ color: {INK}; font-size: 1.15rem; font-weight: 700; margin: 6px 0 8px; }}
  .method-cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 28px; margin-top: 10px; }}
  .foot {{ color: {MUTED}; font-size: 0.8rem; border-top: 1px solid #ECECEC;
           padding-top: 16px; margin-top: 40px; }}
  @media (max-width: 800px) {{
    .st-key-hero {{ padding: 28px 18px 18px; margin: 0 0 20px; border-radius: 0 0 16px 16px; }}
    .hero-h1 {{ font-size: 1.75rem; }} .rankflip .num {{ font-size: 2.4rem; }}
    .bar-row {{ grid-template-columns: 120px 1fr 52px; }}
    .cards {{ grid-template-columns: 1fr !important; }} .method-cols {{ grid-template-columns: 1fr; }}
  }}
</style>
""", unsafe_allow_html=True)


def base_layout(height: int) -> dict:
    return dict(
        height=height, plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family=FONT, color=INK, size=13),
        hoverlabel=dict(bgcolor="white", bordercolor="#DDD", font=dict(family=FONT, size=13)),
        showlegend=False,
    )


def section(num: str, title: str, dek: str) -> None:
    st.markdown(f"<div class='section-num'>{num}</div><div class='section-title'>{title}</div>"
                f"<div class='section-dek'>{dek}</div>", unsafe_allow_html=True)


# The hero is filled after the controls are read, but it sits above them on the page.
hero = st.container(key="hero")

# ---------- controls ----------
c1, c2 = st.columns([1, 2], gap="large")
with c1:
    st.markdown("<div class='controls-label'>School</div>", unsafe_allow_html=True)
    focus = st.selectbox("School", teams, index=teams.index(DEFAULT_FOCUS),
                         label_visibility="collapsed")
with c2:
    st.markdown("<div class='controls-label'>Compare seasons</div>", unsafe_allow_html=True)
    base, end = st.select_slider("Seasons", options=all_seasons, value=(DEFAULT_BASE, DEFAULT_END),
                                 format_func=season_label, label_visibility="collapsed")
if base == end:
    st.warning("Pick two different seasons to compare.")
    st.stop()

wide = wide_all[[s for s in all_seasons if base <= s <= end]]
league_avg = wide.mean()
f_base, f_end = wide.loc[focus, base], wide.loc[focus, end]
f_change = f_end / f_base - 1
l_change = league_avg[end] / league_avg[base] - 1
n_grew = int((wide[end] > wide[base]).sum())
is_default = focus == DEFAULT_FOCUS and base == DEFAULT_BASE and end == DEFAULT_END
pre_ranks, post_ranks = ranks_all.loc[focus, pre], ranks_all.loc[focus, post]

# ---------- hero: headline + map ----------
if focus == DEFAULT_FOCUS:
    headline = "Before COVID, Purdue was top three in Big Ten crowds every season. Since then, its best finish is 6th."
    dek = (f"The average Big Ten school now draws {league_avg[end]:,.0f} fans a game, up "
           f"{l_change:.0%} from {season_label(base)}. Purdue went the other way, from "
           f"{f_base:,.0f} to {f_end:,.0f}. The schools that took off had a national star or a team "
           "that kept winning. Since COVID, Purdue has had neither.")
else:
    headline = (f"{focus} ranked {rank_range(pre_ranks)} in Big Ten crowds before COVID "
                f"and {rank_range(post_ranks)} since.")
    dek = (f"Between {season_label(base)} and {season_label(end)}, the average Big Ten school went "
           f"{minus(f'{l_change:+.0%}')} in fans per game. {focus} went {minus(f'{f_change:+.0%}')}, "
           f"from {f_base:,.0f} to {f_end:,.0f}.")


def iowa_note() -> str:
    so = "; ".join(f"{s['sold_out']} of {s['games']} in {season_label(s['season'])}"
                   for s in NOTES["iowa_sellouts"])
    r = NOTES["iowa_road_2024"]
    return (f"<b>Iowa</b><br>Home games listed as sold out (14,998): {so}.<br>"
            f"On the road in 2023-24, Iowa's {r['games']} regular-season games averaged "
            f"{r['iowa_away']:,} fans,<br>about {r['iowa_away'] / r['hosts_other']:.1f}x what the same "
            f"hosts drew in their other home games ({r['hosts_other']:,}).")


def school_note(team: str, seasons_: list) -> str:
    vals = ", ".join(f"{wide_all.loc[team, s]:,.0f} in {season_label(s)}" for s in seasons_)
    return f"<b>{team}</b><br>Fans per home game: {vals}."


STARS = {  # observed facts only, no causes
    "Iowa": iowa_note(),
    "USC": school_note("USC", [2023, 2024, 2025]),
    "Illinois": school_note("Illinois", [2019, 2023, 2026]),
    "Purdue": (f"<b>Purdue</b><br>Rank: {', '.join('#' + str(int(r)) for r in pre_ranks)} "
               f"(2016-17 to 2019-20),<br>then {', '.join('#' + str(int(r)) for r in post_ranks)} "
               f"(2021-22 to 2025-26).<br>Fans per home game: {wide_all.loc['Purdue', 2019]:,.0f} in "
               f"2018-19, {wide_all.loc['Purdue', 2026]:,.0f} in 2025-26."),
}


def hero_map(season: int) -> go.Figure:
    d = pd.DataFrame({"team": teams})
    d["lat"] = d.team.map(lambda t: LOCATIONS[t][0])
    d["lon"] = d.team.map(lambda t: LOCATIONS[t][1])
    d["att"] = d.team.map(wide_all[season])
    d["grew"] = d.team.map(wide_all[end] > wide_all[base])
    d["rank"] = d.team.map(ranks_all[season])
    # LA has two schools on top of each other: nudge them apart
    d.loc[d.team == "UCLA", ["lat", "lon"]] = [34.9, -119.6]
    d.loc[d.team == "USC", ["lat", "lon"]] = [33.4, -117.4]
    d["size"] = (d.att ** 0.5) * 0.36
    fig = go.Figure()
    for grew, fill, line in [(True, "#8C8C8C", "#8C8C8C"), (False, "rgba(0,0,0,0)", "#8C8C8C")]:
        part = d[(d.grew == grew) & (d.team != focus)]
        fig.add_trace(go.Scattergeo(
            lat=part.lat, lon=part.lon, mode="markers", text=part.team,
            marker=dict(size=part["size"], color=fill, line=dict(color=line, width=1.5), opacity=0.65),
            customdata=part[["att", "rank"]].values,
            hovertemplate="<b>%{text}</b><br>%{customdata[0]:,.0f} fans a game (#%{customdata[1]})<extra></extra>",
        ))
    f = d[d.team == focus]
    fig.add_trace(go.Scattergeo(
        lat=f.lat, lon=f.lon, mode="markers+text", text=f.team, textposition="bottom center",
        textfont=dict(color=GOLD_LIGHT, size=13, family=FONT),
        marker=dict(size=f["size"], color=GOLD, line=dict(color="white", width=1.5)),
        customdata=f[["att", "rank"]].values,
        hovertemplate="<b>%{text}</b><br>%{customdata[0]:,.0f} fans a game (#%{customdata[1]})<extra></extra>",
    ))
    s = d[d.team.isin(STARS)].copy()
    s["note"] = s.team.map(STARS)
    fig.add_trace(go.Scattergeo(
        lat=s.lat, lon=s.lon, mode="markers", text=s.note,
        marker=dict(symbol="star", size=11, color="#FFFFFF", line=dict(color=INK, width=0.6)),
        hovertemplate="%{text}<extra></extra>",
    ))
    fig.update_geos(scope="usa", projection_type="albers usa", bgcolor="rgba(0,0,0,0)",
                    landcolor="#222222", subunitcolor="#333333", countrycolor="#333333",
                    showlakes=False, showcoastlines=False, projection_scale=1.12,
                    center=dict(lat=41, lon=-97))
    fig.update_layout(height=250 if IS_PHONE else 420, margin=dict(l=0, r=0, t=0, b=0),
                      paper_bgcolor="rgba(0,0,0,0)",
                      showlegend=False, font=dict(family=FONT),
                      hoverlabel=dict(bgcolor="white", font=dict(family=FONT, size=12.5, color=INK)))
    return fig


with hero:
    left_h, right_h = st.columns([4, 6], gap="large")
    with left_h:
        st.markdown(f"""
<div class="kicker">Big Ten women's basketball &nbsp;·&nbsp; Home crowds</div>
<div class="hero-h1">{headline}</div>
<div class="hero-dek">{dek}</div>
<div class="rankflip">
  <div><div class="num old">{rank_range(pre_ranks)}</div><div class="cap">Before COVID</div></div>
  <div class="arrow">&rarr;</div>
  <div><div class="num new">{rank_range(post_ranks)}</div><div class="cap">Since COVID</div></div>
</div>
<div class="cap" style="color:#8A8A8A;font-size:0.82rem;margin-top:10px">
  {focus}'s rank in average fans per home game, out of {n_teams} schools</div>
""", unsafe_allow_html=True)
    with right_h:
        map_season = st.segmented_control(
            "Map season", [base, end], default=end, format_func=season_label,
            label_visibility="collapsed", key="map_season") or end
        # the US map shape ships with the app (static/usa_110m.json), so it never depends on a CDN
        st.plotly_chart(hero_map(map_season), width="stretch",
                        config={"displayModeBar": False, "scrollZoom": False,
                                "topojsonURL": "app/static/"})
        st.markdown(f"""<div class="map-key">Circle size = fans per home game in {season_label(map_season)}.
<span class="dot" style="background:#8C8C8C"></span>more fans than {season_label(base)}
<span class="dot" style="border:1.5px solid #8C8C8C"></span>fewer
<span class="dot" style="background:{GOLD}"></span>{focus} &nbsp;&nbsp;&#9733; hover a star for notes</div>""",
                    unsafe_allow_html=True)

# ---------- stat cards ----------
st.markdown(f"""
<div class="cards">
  <div class="card"><div class="label">{focus}, fans per home game</div>
    <div class="value gold">{f_base:,.0f} &rarr; {f_end:,.0f}</div>
    <div class="note">{minus(f"{f_change:+.0%}")} since {season_label(base)}</div></div>
  <div class="card"><div class="label">Big Ten average, fans per home game</div>
    <div class="value">{league_avg[base]:,.0f} &rarr; {league_avg[end]:,.0f}</div>
    <div class="note">{minus(f"{l_change:+.0%}")} since {season_label(base)}</div></div>
  <div class="card"><div class="label">Schools with bigger crowds than in {season_label(base)}</div>
    <div class="value">{n_grew} of {n_teams}</div>
    <div class="note">{focus} is {"one of them" if f_end > f_base else f"one of the {n_teams - n_grew} that are not"}</div></div>
</div>
""", unsafe_allow_html=True)


last_pre, first_post = season_label(pre[-1]), season_label(post[0])


def split_series(values: pd.Series):
    """Solid line before and after COVID, with no line across the gap."""
    v = values.copy()
    v.index = t_labels
    before = v.where([lbl <= last_pre for lbl in t_labels])
    after = v.where([lbl >= first_post for lbl in t_labels])
    return before, after


def add_gap_link(f, values: pd.Series, color: str) -> None:
    """Thin dashed line across the skipped 2020-21 season."""
    f.add_trace(go.Scatter(x=[last_pre, first_post],
                           y=[values[pre[-1]], values[post[0]]], mode="lines",
                           line=dict(color=color, width=2, dash="dot"), hoverinfo="skip"))


def mark_selected(f) -> None:
    for s in (base, end):
        f.add_vline(x=season_label(s), line=dict(color="#9A9A9A", width=1, dash="dot"), opacity=0.7)


# ---------- chart 1: rank over time ----------
end_sorted = wide_all[end].sort_values(ascending=False)
mid_gap = end_sorted.iloc[5] - end_sorted.iloc[9]
section("01", f"{focus}'s rank, season by season",
        f"Rank among {n_teams} schools by average fans per home game (1 = biggest). In "
        f"{season_label(end)}, the schools ranked 6th to 10th were only {mid_gap:,.0f} fans apart, "
        "so a small change can move a school a few places.")
fig = go.Figure()
for team in teams:
    if team == focus:
        continue
    fig.add_trace(go.Scatter(
        x=t_labels, y=ranks_all.loc[team], mode="lines", line=dict(color=FAINT, width=1.3),
        customdata=wide_all.loc[team],
        hovertemplate=f"<b>{team}</b><br>%{{x}}: #%{{y}}, %{{customdata:,.0f}} fans<extra></extra>",
    ))
pr = ranks_all.loc[focus]
add_gap_link(fig, pr, GOLD)
for part in split_series(pr):
    fig.add_trace(go.Scatter(x=t_labels, y=part, mode="lines", line=dict(color=GOLD, width=4),
                             hoverinfo="skip", connectgaps=False))
fig.add_trace(go.Scatter(
    x=t_labels, y=pr, mode="markers+text",
    marker=dict(size=18 if IS_PHONE else 26, color=GOLD, line=dict(color="white", width=2)),
    text=[f"{r}" for r in pr], textfont=dict(color="white", size=10 if IS_PHONE else 12, family=FONT),
    textposition="middle center", customdata=wide_all.loc[focus],
    hovertemplate=f"<b>{focus}</b><br>%{{x}}: #%{{y}}<br>%{{customdata:,.0f}} fans a game<extra></extra>",
))
fig.add_vrect(x0=gap - 0.12, x1=gap + 0.12, fillcolor="#F4F4F4", line_width=0, layer="below")
fig.add_annotation(x=gap, y=n_teams + 0.9, text="2020-21 skipped (COVID)", showarrow=False,
                   font=dict(size=11, color=MUTED))
mark_selected(fig)
fig.update_layout(**base_layout(430), margin=dict(l=10, r=20, t=10, b=10))
fig.update_yaxes(range=[n_teams + 1.5, 0.3], tickvals=[1, 6, 12, 18],
                 ticktext=["#1", "#6", "#12", "#18"], showgrid=False, zeroline=False,
                 tickfont=dict(color=MUTED))
fig.update_xaxes(showgrid=False, tickfont=dict(color=MUTED))
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ---------- chart 2: attendance vs league ----------
ratio_base = wide_all.loc[focus, base] / league_all[base]
ratio_end = wide_all.loc[focus, end] / league_all[end]


def times_avg(r: float) -> str:
    return "about the average" if 0.95 <= r <= 1.05 else f"{r:.1f} times the average"


if focus == DEFAULT_FOCUS and base == DEFAULT_BASE and end == DEFAULT_END:
    title2 = (f"Purdue used to draw {ratio_base:.1f} times the average Big Ten crowd. "
              f"Now it draws {times_avg(ratio_end)}.")
else:
    title2 = (f"{focus} drew {times_avg(ratio_base)} in {season_label(base)} and "
              f"{times_avg(ratio_end)} in {season_label(end)}")
section("02", title2, "Average fans per regular-season home game. The gray band covers the middle "
        "half of Big Ten schools each season. Dotted gray lines mark the two seasons you picked.")
st.markdown(f"<div class='section-dek' style='font-size:0.88rem;font-style:italic'>Read across the COVID "
            "gap with care: Purdue's crowds were very steady from game to game before COVID and swing "
            "much more since. That could mean the way fans are counted changed.</div>",
            unsafe_allow_html=True)
q25, q75 = wide_all.quantile(0.25), wide_all.quantile(0.75)
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=t_labels, y=q75, mode="lines", line=dict(width=0), hoverinfo="skip"))
fig2.add_trace(go.Scatter(x=t_labels, y=q25, mode="lines", line=dict(width=0), fill="tonexty",
                          fillcolor=BAND, hoverinfo="skip"))
fig2.add_trace(go.Scatter(
    x=t_labels, y=league_all, mode="lines", line=dict(color=INK, width=2, dash="dot"),
    hovertemplate="<b>Big Ten average</b><br>%{x}: %{y:,.0f}<extra></extra>",
))
add_gap_link(fig2, wide_all.loc[focus], GOLD)
for part in split_series(wide_all.loc[focus]):
    fig2.add_trace(go.Scatter(x=t_labels, y=part, mode="lines", line=dict(color=GOLD, width=4),
                              hoverinfo="skip", connectgaps=False))
fig2.add_trace(go.Scatter(
    x=t_labels, y=wide_all.loc[focus], mode="markers",
    marker=dict(size=9, color=GOLD, line=dict(color="white", width=1.5)),
    customdata=median_all.loc[focus],
    hovertemplate=f"<b>{focus}</b><br>%{{x}}: %{{y:,.0f}} average<br>%{{customdata:,.0f}} median game<extra></extra>",
))
last_s = all_seasons[-1]
f_last = wide_all.loc[focus, last_s]
above = f_last >= league_all[last_s]
if IS_PHONE:  # no room for end labels on a phone: a small key on top instead
    fig2.add_annotation(x=0, y=1.08, xref="paper", yref="paper", xanchor="left", showarrow=False,
                        text=f"<span style='color:{GOLD}'><b>━ {focus}</b></span>   ┅ Big Ten average",
                        font=dict(size=12, color=INK))
else:
    fig2.add_annotation(x=t_labels[-1], y=f_last, text=f"<b>{focus}</b>", xanchor="left", xshift=12,
                        yshift=10 if above else -10, showarrow=False, font=dict(color=GOLD, size=14))
    fig2.add_annotation(x=t_labels[-1], y=league_all[last_s], text="Big Ten average", xanchor="left",
                        xshift=12, yshift=-10 if above else 10, showarrow=False, font=dict(color=INK, size=12))
if focus == DEFAULT_FOCUS:
    notes2 = [(2019, f"Peak: {wide_all.loc[focus, 2019]:,.0f}", -38),
              (2022, f"Low: {wide_all.loc[focus, 2022]:,.0f}", 40),
              (2024, (f"{wide_all.loc[focus, 2024]:,.0f}<br>(one Iowa game<br>drew 14,876)" if IS_PHONE else
                      f"{wide_all.loc[focus, 2024]:,.0f}, but one Iowa game drew 14,876.<br>"
                      f"Median game: {median_all.loc[focus, 2024]:,.0f}"), -46)]
else:
    hi_s, lo_s = wide_all.loc[focus].idxmax(), wide_all.loc[focus].idxmin()
    notes2 = [(hi_s, f"High: {wide_all.loc[focus, hi_s]:,.0f}", -38),
              (lo_s, f"Low: {wide_all.loc[focus, lo_s]:,.0f}", 40)]
for s, text, ay in notes2:
    fig2.add_annotation(x=season_label(s), y=wide_all.loc[focus, s], text=text, showarrow=True,
                        arrowhead=0, arrowcolor="#BBBBBB", ax=0, ay=ay,
                        font=dict(size=11.5, color=INK), align="center")
fig2.add_vrect(x0=gap - 0.12, x1=gap + 0.12, fillcolor="#F4F4F4", line_width=0, layer="below")
mark_selected(fig2)
fig2.update_layout(**base_layout(400 if IS_PHONE else 440),
                   margin=dict(l=10, r=10 if IS_PHONE else 120, t=60 if IS_PHONE else 40, b=10))
fig2.update_yaxes(rangemode="tozero", tickformat=",", gridcolor="#F0F0F0", zeroline=False,
                  tickfont=dict(color=MUTED))
fig2.update_xaxes(showgrid=False, tickfont=dict(color=MUTED))
st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})

# ---------- chart 3: every school ----------
section("03", "Where every school landed",
        f"Change in average fans per home game, {season_label(base)} to {season_label(end)}. "
        "Shown in fans, not percent, so small starting crowds don't look bigger than they are.")
d = wide[[base, end]].copy()
d["diff"] = d[end] - d[base]
d = d.sort_values("diff")
colors = [GOLD if t == focus else ("#BDBDBD" if v < 0 else "#8C8C8C") for t, v in d["diff"].items()]
fig3 = go.Figure(go.Bar(
    x=d["diff"], y=d.index, orientation="h", marker=dict(color=colors, cornerradius=4),
    text=[minus(f"{v:+,.0f}") for v in d["diff"]], textposition="outside",
    textfont=dict(size=11.5, color=MUTED), cliponaxis=False,
    customdata=d[[base, end]].values,
    hovertemplate="<b>%{y}</b><br>" + season_label(base) + ": %{customdata[0]:,.0f}<br>"
                  + season_label(end) + ": %{customdata[1]:,.0f}<extra></extra>",
))
fig3.add_vline(x=0, line=dict(color="#9A9A9A", width=1))
span = d["diff"].abs().max()
total_gain = d["diff"].sum()
two_share = (d.loc["Iowa", "diff"] + d.loc["USC", "diff"]) / total_gain if total_gain > 0 else None
if two_share is not None and 0 < two_share < 1 and not IS_PHONE:
    fig3.add_annotation(x=d["diff"].max(), y=d.index[3], xanchor="right", yanchor="middle", showarrow=False,
                        text=f"Iowa and USC alone: <b>{two_share:.0%}</b> of all the<br>extra fans the league added",
                        font=dict(size=12, color=INK), align="right")
fig3.update_layout(**base_layout(560), margin=dict(l=10, r=60, t=10, b=10), bargap=0.35)
fig3.update_xaxes(tickformat=",", gridcolor="#F0F0F0", zeroline=False, tickfont=dict(color=MUTED),
                  range=[min(d["diff"].min(), 0) - span * 0.18, max(d["diff"].max(), 0) + span * 0.14])
fig3.update_yaxes(tickvals=list(d.index),
                  ticktext=[f"<b>{t}</b>" if t == focus else t for t in d.index],
                  tickfont=dict(size=12.5, color=INK))
st.plotly_chart(fig3, width="stretch", config={"displayModeBar": False})
if two_share is not None and 0 < two_share < 1 and IS_PHONE:  # no empty corner on a phone
    st.caption(f"Iowa and USC alone: {two_share:.0%} of all the extra fans the league added.")

# ---------- explorer (shown in a fold near the end) ----------
def explorer() -> None:
    METRICS = {
        "Average fans": ("avg_attendance", "{:,.0f}", False),
        "Median game": ("median_attendance", "{:,.0f}", False),
        "Arena fill rate": ("fill_rate", "{:.0%}", False),
        "Attendance rank": ("rank", "#{:.0f}", True),
        "Win %": ("win_pct", "{:.0%}", False),
    }
    st.markdown("<div class='section-dek'>Every school and season in one grid. Darker means more "
                "(or a better rank). Pick a measure:</div>", unsafe_allow_html=True)
    metric = st.segmented_control("Measure", list(METRICS), default="Average fans",
                                  label_visibility="collapsed", key="metric") or "Average fans"
    col, fmt, reverse = METRICS[metric]
    grid = df.pivot(index="team", columns="season", values=col)
    order = wide_all[end].sort_values().index  # biggest crowds at the top
    grid = grid.loc[order]
    z = -grid.values if reverse else grid.values
    fig4 = go.Figure(go.Heatmap(
        z=z, x=t_labels, y=list(grid.index), text=[[fmt.format(v) for v in row] for row in grid.values],
        texttemplate="%{text}", textfont=dict(size=11),
        colorscale=[[0, "#F4F4F4"], [1, "#4A4A4A"]], showscale=False, xgap=2, ygap=2,
        hovertemplate="<b>%{y}</b> %{x}<br>" + metric + ": %{text}<extra></extra>",
    ))
    fig4.update_layout(**base_layout(620), margin=dict(l=10, r=10, t=10, b=10))
    fig4.update_yaxes(tickvals=list(grid.index),
                      ticktext=[f"<b>{t}</b>" if t == focus else t for t in grid.index],
                      tickfont=dict(size=12.5, color=INK))
    fig4.update_xaxes(side="top", tickfont=dict(color=MUTED))
    # outline the focus school's row in gold
    fy = list(grid.index).index(focus)
    fig4.add_shape(type="rect", x0=-0.5, x1=len(t_labels) - 0.5, y0=fy - 0.5, y1=fy + 0.5,
                   line=dict(color=GOLD, width=2.5))
    st.plotly_chart(fig4, width="stretch", config={"displayModeBar": False})
    st.caption("On a phone, turn it sideways to see every season.")
    if metric == "Arena fill rate":
        st.caption("Fill rate = average fans / the largest listed capacity of the school's main arena. "
                   "Capacity is approximate: two Purdue games were listed at 14,876, a bit over Mackey's 14,804.")


# ---------- chart 4: k-means groups of growth paths ----------
# Each panel is its own chart inside st.columns, so on a phone the panels stack instead of squeezing.
GROUP_ORDER = ["Took off", "Kept pace", "Fell behind"]
gs = pd.DataFrame(GROUPS["schools"]).set_index("team")
post_labels = [season_label(s) for s in post]
focus_group = gs.loc[focus, "group"]
section("04", "Three paths out of COVID",
        "I asked a k-means model to sort the 18 schools by the shape of their crowds since 2021-22. "
        "Each line is a school's crowd compared with the league average, divided by the same number "
        "before COVID, so 1.0 means it sits where it used to. Win % and star players were not part of "
        f"the input. {focus} lands in \"{focus_group}\".")


def panel_head(title: str, sub: str) -> None:
    st.markdown(f"<div style='text-align:center;font-size:1rem;color:{INK};margin-bottom:-6px'><b>{title}</b>"
                f" <span style='color:{MUTED}'>{sub}</span></div>", unsafe_allow_html=True)


def panel_foot(text: str, gold: bool = False) -> None:
    st.markdown(f"<div style='font-size:0.85rem;color:{GOLD if gold else INK};margin:-14px 0 18px 8px'>"
                f"{text}</div>", unsafe_allow_html=True)


def group_panel(g: str) -> go.Figure:
    members = gs[gs.group == g]
    # spread the end labels so close lines don't print on top of each other
    ends = sorted((np.log10(r["path"][-1]), t) for t, r in members.iterrows())
    label_y, last = {}, -9.0
    for y_, t in ends:
        last = max(y_, last + 0.05)
        label_y[t] = last
    f = go.Figure()
    for team, row in sorted(members.iterrows(), key=lambda r: r[0] == focus):  # focus drawn last
        is_f = team == focus
        f.add_trace(go.Scatter(
            x=post_labels, y=row["path"], mode="lines",
            line=dict(color=GOLD if is_f else "#9A9A9A", width=4 if is_f else 1.6),
            hovertemplate=f"<b>{team}</b><br>%{{x}}: %{{y:.2f}}x its old place<extra></extra>"))
        if g != "Kept pace" or is_f:  # label every line except in the crowded middle panel
            f.add_annotation(x=post_labels[-1], y=label_y[team], text=team, xanchor="left", xshift=6,
                             showarrow=False, font=dict(size=11.5, color=GOLD if is_f else MUTED))
    f.add_hline(y=0, line=dict(color="#C8C8C8", width=1, dash="dot"))  # log axis: log10(1) = 0
    f.update_layout(**base_layout(330), margin=dict(l=10, r=80, t=10, b=10))
    f.update_yaxes(type="log", tickvals=[0.5, 1, 2, 4], ticktext=["0.5x", "1x", "2x", "4x"],
                   range=[np.log10(0.4), np.log10(5)], gridcolor="#F0F0F0", tickfont=dict(color=MUTED))
    f.update_xaxes(showgrid=False, tickfont=dict(color=MUTED, size=10.5),
                   tickvals=[post_labels[0], post_labels[-1]])
    return f


for g, col_ in zip(GROUP_ORDER, st.columns(3, gap="small")):
    with col_:
        panel_head(g, f"({(gs.group == g).sum()} schools)")
        st.plotly_chart(group_panel(g), width="stretch", config={"displayModeBar": False}, key=f"grp_{g}")
        panel_foot(f"Median win %, 2022-23 to 2025-26: <b>{gs[gs.group == g].win_since_2023.median():.0%}</b>")
st.caption("The groups line up with winning: every school that took off won at least "
           f"{gs[gs.group == 'Took off'].win_since_2023.min():.0%} of its games since 2022-23. Winning was not "
           "enough on its own, though. Michigan State won "
           f"{gs.loc['Michigan St', 'win_since_2023']:.0%} and still fell behind.")

# ---------- chart 5: the two engines ----------
section("05", "Two ways the boom happened",
        "Fans per home game for six schools, on the same scale. Shaded seasons had a player the whole "
        "country was watching. The dotted line is the Big Ten average.")
PANELS = [("Iowa", "A national star"), ("USC", "A national star"), ("Oregon", "A national star"),
          ("Illinois", "Winning"), ("Indiana", "Winning"), ("Purdue", "Neither")]


def panel_note(team: str) -> str:
    w = gs.loc[team, "win_since_2023"]
    if team == "Iowa":
        return f"Still {wide_all.loc[team, 2026]:,.0f} a game after Clark left"
    if team == "USC":
        return f"{wide_all.loc[team, 2025]:,.0f}, then {wide_all.loc[team, 2026]:,.0f} when Watkins didn't play"
    if team == "Oregon":
        return (f"From {wide_all.loc[team, 2020]:,.0f} in her last season to "
                f"{wide_all.loc[team, 2026]:,.0f} in 2025-26")
    if team == "Purdue":
        return f"Won {w:.0%} since 2022-23; best scorer 217th or lower"
    return f"Won {w:.0%} of games since 2022-23"


xpos = list(range(len(t_labels)))


def engine_panel(team: str) -> go.Figure:
    f = go.Figure()
    if team in STARS_ON:
        name, seasons_on = STARS_ON[team]
        idx = [t_labels.index(season_label(s)) for s in seasons_on if season_label(s) in t_labels]
        f.add_vrect(x0=min(idx) - 0.45, x1=max(idx) + 0.45, fillcolor="#EDEDED", line_width=0, layer="below")
        f.add_annotation(x=(min(idx) + max(idx)) / 2, y=15900, text=name, showarrow=False,
                         font=dict(size=11, color=MUTED))
    f.add_trace(go.Scatter(x=xpos, y=league_all.values, mode="lines",
                           line=dict(color="#BDBDBD", width=1.3, dash="dot"), hoverinfo="skip"))
    is_p = team == "Purdue"
    f.add_trace(go.Scatter(
        x=xpos, y=wide_all.loc[team].values, mode="lines+markers",
        line=dict(color=GOLD if is_p else "#4A4A4A", width=3 if is_p else 2.2),
        marker=dict(size=5, color=GOLD if is_p else "#4A4A4A"), customdata=t_labels,
        hovertemplate=f"<b>{team}</b><br>%{{customdata}}: %{{y:,.0f}} fans<extra></extra>"))
    f.update_layout(**base_layout(250), margin=dict(l=10, r=10, t=10, b=10))
    f.update_yaxes(range=[0, 16800], tickvals=[0, 5000, 10000, 15000], tickformat=",",
                   gridcolor="#F0F0F0", tickfont=dict(color=MUTED))
    f.update_xaxes(tickvals=[0, len(t_labels) - 1], ticktext=[t_labels[0], t_labels[-1]],
                   range=[-0.6, len(t_labels) - 0.4], showgrid=False, tickfont=dict(color=MUTED, size=10.5))
    return f


for row_ in (PANELS[:3], PANELS[3:]):
    for (team, kind), col_ in zip(row_, st.columns(3, gap="small")):
        with col_:
            panel_head(team, kind)
            st.plotly_chart(engine_panel(team), width="stretch", config={"displayModeBar": False},
                            key=f"eng_{team}")
            panel_foot(panel_note(team), gold=team == "Purdue")


# ---------- chart 6: what fills a night ----------
SHORT = {"School's usual crowd (last season's average)": "School's usual crowd",
         "Opponent has a top-25 scorer": "Opponent's top-25 scorer"}
dr = DRIVERS
section("06", "What fills an arena on a given night",
        f"A random forest learned from {dr['train_games']} Big Ten home games in 2023-24 and 2024-25 and was "
        f"then tested on the {dr['test_games']} games of 2025-26 it had never seen. It explained "
        f"{dr['r2_holdout']:.0%} of the differences between games, against {dr['r2_baseline']:.0%} for last "
        "season's average alone.")
m1, m2 = st.columns([5, 6], gap="large")
with m1:
    st.markdown("<div class='sub-h'>What the model leaned on</div>", unsafe_allow_html=True)
    imp = pd.DataFrame(dr["importance"])
    imp["feature"] = imp.feature.replace(SHORT)
    top = imp.head(4).copy()
    top.loc[len(top)] = ["Everything else", imp.share.iloc[4:].sum()]
    top = top.iloc[::-1]
    fig7 = go.Figure(go.Bar(x=top.share, y=top.feature, orientation="h",
                            marker=dict(color="#8C8C8C", cornerradius=4),
                            text=[f"{v:.0%}" for v in top.share], textposition="outside", cliponaxis=False,
                            textfont=dict(size=11.5, color=MUTED), hoverinfo="skip"))
    fig7.update_layout(**base_layout(300), margin=dict(l=10, r=40, t=10, b=10), bargap=0.4)
    fig7.update_xaxes(visible=False, range=[0, 1.05])
    fig7.update_yaxes(tickfont=dict(size=12, color=INK))
    st.plotly_chart(fig7, width="stretch", config={"displayModeBar": False})
    st.caption("Share of the model's accuracy that disappears when each input is scrambled (2025-26 games). "
               "Who you are matters most: big programs stay big. In-state rival games are rare "
               f"({dr['rival_games']} in three seasons), so the forest mostly ignores them. Some inputs also "
               "overlap (a ranked opponent often has a top scorer), and the forest credits only one of them.")
with m2:
    st.markdown("<div class='sub-h'>How much each one adds, before and since COVID</div>",
                unsafe_allow_html=True)
    eb = pd.DataFrame(dr["eras"]["before"]["effects"]).set_index("feature")
    es = pd.DataFrame(dr["eras"]["since"]["effects"]).set_index("feature")
    eb, es = eb.rename(index=SHORT), es.rename(index=SHORT)
    order8 = es.effect.sort_values().index
    fig8 = go.Figure()
    for f in order8:
        fig8.add_trace(go.Scatter(x=[eb.loc[f, "effect"], es.loc[f, "effect"]], y=[f, f], mode="lines",
                                  line=dict(color="#D6D6D6", width=3), hoverinfo="skip", showlegend=False))
    for era, e, sym, col in [("Before COVID", eb, "circle-open", "#8C8C8C"), ("Since COVID", es, "circle", INK)]:
        e = e.loc[order8]
        fig8.add_trace(go.Scatter(
            x=e.effect, y=e.index, mode="markers", name=era,
            marker=dict(symbol=sym, size=12, color=col, line=dict(width=2, color=col)),
            error_x=dict(type="data", symmetric=False, array=(e.hi - e.effect).values, arrayminus=(e.effect - e.lo).values,
                         color="#BDBDBD", thickness=1, width=0),
            customdata=np.c_[e.lo, e.hi],
            hovertemplate=f"<b>%{{y}}</b><br>{era}: %{{x:+.0%}}<br>90% range %{{customdata[0]:+.0%}} to "
                          "%{customdata[1]:+.0%}<extra></extra>"))
    for f in order8:
        fig8.add_annotation(x=es.loc[f, "hi"], y=f, text=f"<b>{es.loc[f, 'effect']:+.0%}</b>", xanchor="left",
                            xshift=8, showarrow=False, font=dict(size=12, color=INK))
    fig8.update_layout(**base_layout(330), margin=dict(l=10, r=50, t=40, b=10))
    fig8.update_layout(showlegend=True, legend=dict(orientation="h", y=1.08, yanchor="bottom", x=0,
                                                    font=dict(size=12, color=MUTED)))
    fig8.update_xaxes(tickformat="+.0%", range=[0, 0.75], gridcolor="#F0F0F0", zeroline=False, tickangle=0,
                      tickvals=[0, 0.25, 0.5],
                      tickfont=dict(color=MUTED))
    fig8.update_yaxes(tickfont=dict(size=12, color=INK))
    st.plotly_chart(fig8, width="stretch", config={"displayModeBar": False})
    st.caption(f"Compared with other games at the same school in the same season ({dr['eras']['before']['games']:,} "
               f"games before COVID, {dr['eras']['since']['games']:,} since). Gray lines are 90% ranges. "
               "A ranked opponent added about "
               f"{next(e['effect'] for e in dr['effects'] if e['feature'] == 'Ranked opponent'):.0%} "
               "from 2023-24 on, when ranks start in the data.")


# ---------- where Purdue stands now (always Purdue, whatever the picker says) ----------
P = "Purdue"
p_now, p_peak = wide_all.loc[P, last_s], wide_all.loc[P, DEFAULT_BASE]
p_low_s = wide_all.loc[P, post].idxmin()
p_low = wide_all.loc[P, p_low_s]
p_rank = int(ranks_all.loc[P, last_s])
p_med_rank = int(df[df.season == last_s].median_attendance.rank(ascending=False, method="min")
                 [df[df.season == last_s].team == P].iloc[0])
fill_now = df[(df.team == P) & (df.season == last_s)].fill_rate.iloc[0]
fill_peak = df[(df.team == P) & (df.season == DEFAULT_BASE)].fill_rate.iloc[0]
cap = int(df[df.team == P].capacity.iloc[0])
gap_avg = p_now - league_all[last_s]
ww = {(r["era"], r["day"]): r["median"] for r in NOTES["purdue_weekday_weekend"]}
iu = NOTES["purdue_indiana"]

section("07", "Where Purdue stands now", f"A quick look at {season_label(last_s)}.")
st.markdown(f"""
<div class="cards" style="grid-template-columns: repeat(4, 1fr); margin-bottom: 18px">
  <div class="card"><div class="label">Big Ten attendance rank since COVID</div>
    <div class="value gold">{rank_range(ranks_all.loc[P, post])} of {n_teams}</div>
    <div class="note">{ordinal(p_rank)} in {season_label(last_s)} ({ordinal(p_med_rank)} by median game).
    {rank_range(ranks_all.loc[P, pre])} before COVID.</div></div>
  <div class="card"><div class="label">Since the {season_label(p_low_s)} low</div>
    <div class="value">{minus(f"{p_now / p_low - 1:+.0%}")}</div>
    <div class="note">{p_low:,.0f} &rarr; {p_now:,.0f} fans a game. The Big Ten average rose
    {league_all[last_s] / league_all[p_low_s] - 1:.0%} over the same years.</div></div>
  <div class="card"><div class="label">Mackey Arena filled</div>
    <div class="value">about {fill_now:.0%}</div>
    <div class="note">of {cap:,} seats, down from {fill_peak:.0%} in {season_label(DEFAULT_BASE)}</div></div>
  <div class="card"><div class="label">Gap to the Big Ten average</div>
    <div class="value">{minus(f"{gap_avg:+,.0f}")}</div>
    <div class="note">and {p_peak - p_now:,.0f} below its {season_label(DEFAULT_BASE)} level</div></div>
</div>
""", unsafe_allow_html=True)


def bars(rows, top) -> str:
    out = ""
    for label, value, gold in rows:
        out += (f"<div class='bar-row'><div>{label}</div><div class='bar-track'>"
                f"<div class='bar-fill{' gold' if gold else ''}' style='width:{value / top:.0%}'></div></div>"
                f"<div class='bar-val'>{value:,.0f}</div></div>")
    return out


o1, o2 = st.columns(2, gap="medium")
with o1:
    top = max(ww.values())
    st.markdown(f"""<div class="obs"><h4>Weeknight crowds dropped the most</h4>
<p>Before COVID, Purdue drew about the same on weeknights as on weekends. Since COVID, the median
weeknight game has about {ww[("since", "weekend")] - ww[("since", "weekday")]:,.0f} fewer fans than
the median weekend game.</p>
{bars([("Before COVID, weekend", ww[("before", "weekend")], False),
       ("Before COVID, weeknight", ww[("before", "weekday")], False),
       ("Since COVID, weekend", ww[("since", "weekend")], False),
       ("Since COVID, weeknight", ww[("since", "weekday")], True)], top)}
<p style="margin:10px 0 0;font-size:0.8rem;color:{MUTED}">Median home game, regular season.
Before = 2016-17 to 2019-20, since = 2021-22 to 2025-26.</p></div>""", unsafe_allow_html=True)
with o2:
    worst_iu = max(iu["ranks_among_home_games"])
    st.markdown(f"""<div class="obs"><h4>Indiana still brings the biggest crowds</h4>
<p>{iu["indiana_games"]} of Purdue's {worst_iu} biggest home crowds since 2021-22 came against the
Hoosiers. Those games averaged {iu["indiana_avg"]:,} fans, almost
{iu["indiana_avg"] / iu["other_median"]:.0f} times the median of Purdue's other home games.</p>
{bars([("Indiana games (avg)", iu["indiana_avg"], True),
       ("Other home games (median)", iu["other_median"], False)], iu["indiana_avg"])}
<p style="margin:10px 0 0;font-size:0.8rem;color:{MUTED}">2021-22 to 2025-26, one Indiana home game
per season. The Indiana game was the biggest home crowd in {iu["seasons_biggest"]} of those
{iu["seasons"]} seasons; the other was the 2023-24 Iowa game.</p></div>""",
                unsafe_allow_html=True)

# ---------- write-up, then the chatbot below it ----------
section("08", "What I found, and what you can ask",
        "My take on the Purdue story (default view, 2018-19 vs 2025-26), then an AI helper "
        "that answers from the same numbers.")
st.markdown("<div class='sub-h'>What I found</div>", unsafe_allow_html=True)
paras = [p.strip() for p in (HERE / "writeup.md").read_text().split("\n\n") if p.strip()]
st.markdown("<div class='writeup'>" + "".join(f"<p>{p}</p>" for p in paras) + "</div>",
            unsafe_allow_html=True)
st.markdown(f"<div class='sub-h' style='margin-top:28px'>Ask the {chatbot.BOT_NAME}</div>"
            "<div class='section-dek' style='font-size:0.9rem'>Powered by Groq. It only uses "
            "the dashboard's data and can still make mistakes, so check the charts for anything "
            "important.</div>", unsafe_allow_html=True)
chatbot.render(df, season_label, GOLD)

with st.expander("Explore every school and season"):
    explorer()

# ---------- method (full width, below) ----------
st.markdown(f"""
<div class="method" style="margin-top:28px">
<b>How the numbers were made</b>
<div class="method-cols">
<div>Each value is the average of a school's regular-season home games with reported attendance.
Neutral-site and postseason games are left out, and so is 2020-21, when most games had no fans.<br><br>
Across the Big Ten, 96 to 99% of regular-season home games list attendance in every season used.
A few school-seasons are lower (UCLA had 8 of 12 in 2021-22). Every school has at least {min_games}
games with attendance per season.</div>
<div>Schools are grouped by their 2025-26 conference, so UCLA, USC, Oregon and Washington include
their Pac-12 years. Ranks 6 to 10 are often close, so read ranks together with the fan counts.<br><br>
Purdue's game-to-game numbers were very steady before COVID and much more uneven after. That
could mean the way fans are counted changed (for example tickets sold vs. tickets scanned).
I couldn't confirm this, so treat the before-and-after gap with some care.
One game (Michigan State vs Michigan, Feb 24, 2019) is listed with 111,368 fans; that typo is dropped.</div>
</div>
<div class="method-cols" style="margin-top:18px">
<div><b>The groups (section 04).</b> For each school and season I divided its crowd by the Big Ten average,
then by the same number for that school before COVID, so 1.0 means "same place as before". k-means sorted
the five post-COVID values into {GROUPS["k"]} groups. Two groups scored a bit better on the silhouette check
({GROUPS["silhouette"]["2"]} vs {GROUPS["silhouette"]["3"]}), but they only split the four boom schools from
everyone else, so I used three. Win % and star players were not part of the input.</div>
<div><b>Game-day factors (section 06).</b> The random forest uses {len(DRIVERS["importance"])} inputs per game.
It was trained on 2023-24 and 2024-25 and tested on 2025-26 (AP ranks only exist from 2023-24 on), and is
off by about {DRIVERS["mae_fans"]:,} fans a game on average. The effect sizes come from a regression that only
compares games inside the same school-season, with a 90% range from 300 bootstrap samples of school-seasons.
These are patterns, not proof of cause.</div>
</div></div>
""", unsafe_allow_html=True)
st.download_button("Download the data (CSV)", DATA_FILE.read_bytes(),
                   file_name=DATA_FILE.name, mime="text/csv")

st.markdown("<div class='foot'>Source: NCAA Women's Basketball dataset (ESPN via SportsDataverse), "
            "provided for the Boiler Up Hammer Data Challenge 2026. School locations added by hand. "
            "Built with Streamlit, Plotly and the Groq API.</div>", unsafe_allow_html=True)
