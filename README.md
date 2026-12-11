# Purdue's crowds in the Big Ten

A Streamlit dashboard on Big Ten women's basketball home attendance, 2016-17 to 2025-26: before COVID, Purdue was top three every season, and since then its best finish is 6th. My entry for the Boiler Up Hammer Data Challenge 2026 (student track).

## What's in the app

- A map of all 18 Big Ten schools, sized by fans per home game (2018-19 or 2025-26)
- Purdue's attendance rank by season, and its crowds against the Big Ten average
- The change for every school, and three model-based sections: k-means groups of how each school's crowds moved after COVID, six small charts on the two ways the boom happened (a national star or a winning team), and what fills an arena on a given night (a random forest plus a same-school comparison, before vs since COVID)
- A short "Where Purdue stands now" summary, and a fold with a grid to explore five measures
- My write-up next to the "WBB Record Expert", a chatbot (running on Groq) that answers only from the dashboard's own table

## Files

- `app.py`: the dashboard
- `chatbot.py`: the chatbot section
- `writeup.md`: the text under "What I found"
- `data/big_ten_attendance_by_season.csv`: one row per school and season (mean and median attendance, fill rate, coverage, win-loss)
- `data/notes.json`: numbers used in the map notes and the Purdue summary
- `data/groups.json`, `data/drivers.json`: k-means groups and game-day model results, made by `build_models.py`
- `static/usa_110m.json`: US map shape (from the MIT-licensed `sane-topojson` package that Plotly uses), shipped with the app so the map never depends on a CDN
- `.streamlit/config.toml`: theme, and static file serving for the map
- `.streamlit/secrets.toml.example`: template for the API key (no real key)
- `build_data.py`: rebuilds the two data files from the challenge's `games`, `teams` and `team_box` parquet files. Not needed to run the app; it needs `duckdb` (`pip install duckdb`).
- `build_models.py`: rebuilds `groups.json` and `drivers.json` (run after `build_data.py`). Also not needed to run the app; it needs `duckdb` and `scikit-learn`.

## Run it locally

```
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then paste your Groq key
streamlit run app.py
```

Without a key the chatbot shows an "offline" note and everything else still works.

## Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repo (the files above, at the repo root).
2. On share.streamlit.io, choose Create app, pick the repo and branch, and set the main file to `app.py`.
3. Under Advanced settings, choose Python 3.13 (3.12 also works).
4. In Secrets, paste:
   ```
   GROQ_API_KEY = "gsk_..."
   ```
   Optional: `GROQ_MODEL = "..."` to use a different model from console.groq.com/docs/models (default: `openai/gpt-oss-120b`).
5. Deploy. The `*.streamlit.app` link opens without a login.

The chatbot is limited to 8 questions per visit, 300 per day for the whole app, and 450 tokens per answer. Groq's own rate limits also apply to your key.

## Data notes

NCAA Women's Basketball dataset (ESPN via SportsDataverse), provided for the challenge. Values are averages of regular-season home games with reported attendance; neutral-site and postseason games and 2020-21 are left out. Schools are grouped by their 2025-26 conference. One game (Michigan State vs Michigan, Feb 24, 2019) is listed with 111,368 fans, a typo, so it is dropped. School map locations are campus coordinates added by hand.
