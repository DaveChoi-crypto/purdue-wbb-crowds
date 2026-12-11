"""Build the two model files the app reads (k-means groups and game-day drivers).

Run after build_data.py, pointing at the same data folder:
    python build_models.py /path/to/data/folder
Needs duckdb and scikit-learn (the app itself does not).
Output:
    data/groups.json   k-means groups of school growth paths
    data/drivers.json  random forest fit + importance, and within-school effects of game-day factors
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, silhouette_score

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
out_dir = Path(__file__).parent / "data"
att = pd.read_csv(out_dir / "big_ten_attendance_by_season.csv")
att = att[att.season != 2021]
PRE = [2017, 2018, 2019, 2020]
POST = [2022, 2023, 2024, 2025, 2026]

# ---------- 1. k-means on growth paths ----------
# Each school's crowd as a share of the Big Ten average, divided by its own pre-COVID share.
# 1.0 = same place relative to the league as before COVID. Size is taken out on purpose,
# so the groups are about direction, not about who is big.
wide = att.pivot(index="team", columns="season", values="avg_attendance")
rel = np.log(wide.div(wide.mean(), axis=1))
path = rel.sub(rel[PRE].mean(axis=1), axis=0)
X = path[POST].values
scores = {k: silhouette_score(X, KMeans(k, n_init=100, random_state=0).fit(X).labels_) for k in range(2, 6)}
km = KMeans(3, n_init=100, random_state=0).fit(X)
# name the groups by their 2025-26 level, highest first
order = np.argsort(-km.cluster_centers_[:, -1])
names = dict(zip(order, ["Took off", "Kept pace", "Fell behind"]))
win = att.pivot(index="team", columns="season", values="win_pct")
groups = {
    "k": 3,
    "silhouette": {str(k): round(v, 2) for k, v in scores.items()},
    "schools": [
        {"team": t, "group": names[g], "path": [round(float(np.exp(v)), 3) for v in path.loc[t, POST]],
         "now": round(float(np.exp(path.loc[t, 2026])), 2),
         "win_since_2023": round(float(win.loc[t, [2023, 2024, 2025, 2026]].mean()), 3)}
        for t, g in zip(path.index, km.labels_)
    ],
}

# ---------- 2. game-level data, 2023-24 to 2025-26 (the seasons with AP ranks) ----------
# quote the paths for SQL (the challenge folder name has an apostrophe in it)
G, T, B = ("'" + str(src / n).replace("'", "''") + "'" for n in ("games.parquet", "teams.parquet", "game_box.parquet"))
con = duckdb.connect()
con.sql(f"create view g as select * from {G}")
con.sql(f"create view t as select team_id::int tid, short_name, display_name, conference_short_name conf from {T}")
# a team's best scorer by national points-per-game rank (all D1 players with 15+ games)
con.sql(f"""create table star as
    with p as (
        select season, team_id::int tid, athlete_id, sum(points) pts, count(*) filter (where minutes > 0) gp
        from {B} where season_type = 2 and season >= 2017 group by all),
    r as (select p.*, rank() over (partition by season order by pts / gp desc) nr
          from p join t using (tid) where gp >= 15)
    select season, tid, min(nr) best_nr from r group by all""")
con.sql("create table st as select home_id::int tid, mode(venue_address_state) state from g "
        "where not neutral_site and season >= 2017 group by 1")
con.sql("""create table wins as select tid, season, avg(w) win_pct from (
    select home_id::int tid, season, home_winner::int w from g where season_type = 2 and status_type_completed
    union all
    select away_id::int, season, away_winner::int from g where season_type = 2 and status_type_completed)
    group by all""")
games = con.sql("""
    select g.season, th.short_name home, g.away_display_name opp, ta.conf opp_conf, g.attendance,
           g.conference_competition conf_game, dayofweek(g.game_date::date) in (0, 6) weekend,
           month(g.game_date::date) mon,
           coalesce(g.away_current_rank between 1 and 25, false) opp_ranked,
           coalesce(g.home_current_rank between 1 and 25, false) home_ranked,
           coalesce(sa.best_nr <= 25, false) opp_star, coalesce(sh.best_nr <= 25, false) home_star,
           coalesce(sth.state = sta.state, false) same_state, wh.win_pct home_win, wa.win_pct opp_win
    from g join t th on g.home_id = th.tid
    left join t ta on g.away_id = ta.tid
    left join star sa on sa.tid = g.away_id and sa.season = g.season
    left join star sh on sh.tid = g.home_id and sh.season = g.season
    left join st sth on sth.tid = g.home_id
    left join st sta on sta.tid = g.away_id
    left join wins wh on wh.tid = g.home_id and wh.season = g.season
    left join wins wa on wa.tid = g.away_id and wa.season = g.season
    where th.conf = 'Big Ten' and g.season_type = 2 and not g.neutral_site and g.season between 2024 and 2026
      and g.attendance > 0 and g.attendance < 25000
""").df()
# in-state rival = same-state opponent from a power conference (e.g. Purdue vs Indiana or Notre Dame,
# Iowa vs Iowa State). Fresno State is listed in the new Pac-12 but is not a rival of USC.
power = {"Big Ten", "SEC", "ACC", "Big 12", "Big East", "Pac-12"}
games["rival"] = games.same_state & games.opp_conf.isin(power) & (games.opp != "Fresno State Bulldogs")
prev = att[["team", "season", "avg_attendance"]].assign(season=lambda d: d.season + 1)
games = games.merge(prev.rename(columns={"team": "home", "avg_attendance": "home_prev_avg"}), on=["home", "season"])
games["opp_win"] = games.opp_win.fillna(games.opp_win.median())

LABELS = {
    "home_prev_avg": "School's usual crowd (last season's average)",
    "home_win": "Home team's win %",
    "weekend": "Weekend game",
    "conf_game": "Conference game",
    "opp_win": "Opponent's win %",
    "opp_ranked": "Ranked opponent",
    "mon": "Month",
    "home_ranked": "Home team ranked",
    "rival": "In-state rival",
    "opp_star": "Opponent has a top-25 scorer",
    "home_star": "Home team has a top-25 scorer",
}
F = list(LABELS)
Xg = games[F].astype(float)
y = np.log(games.attendance)
train, test = games.season < 2026, games.season == 2026
rf = RandomForestRegressor(500, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=-1)
rf.fit(Xg[train], y[train])
pred = rf.predict(Xg[test])
base = RandomForestRegressor(500, min_samples_leaf=5, random_state=0).fit(Xg.loc[train, ["home_prev_avg"]], y[train])
pi = permutation_importance(rf, Xg[test], y[test], n_repeats=30, random_state=0)
imp = pd.Series(np.clip(pi.importances_mean, 0, None), F)
imp = imp / imp.sum()

# within-school effects: compare games inside the same school-season (fixed effects), with a
# bootstrap over school-seasons for a 90% range
EF = ["rival", "weekend", "conf_game", "opp_ranked", "opp_star"]
d = games.assign(y=y, ts=games.home + games.season.astype(str))


def within(d):
    z = d[EF + ["opp_win", "y"]].astype(float)
    z = z - z.groupby(d.ts).transform("mean")
    b, *_ = np.linalg.lstsq(z[EF + ["opp_win"]].values, z.y.values, rcond=None)
    return pd.Series(b[:len(EF)], EF)


b = within(d)
rng = np.random.default_rng(0)
keys = d.ts.unique()
boot = pd.DataFrame([
    within(pd.concat([d[d.ts == k].assign(ts=f"{k}_{j}") for j, k in enumerate(rng.choice(keys, len(keys)))]))
    for _ in range(300)])
ts_share = 1 - ((d.y - d.y.groupby(d.ts).transform("mean")) ** 2).sum() / ((d.y - d.y.mean()) ** 2).sum()

drivers = {
    "games": int(len(games)), "train_games": int(train.sum()), "test_games": int(test.sum()),
    "rival_games": int(games.rival.sum()),
    "r2_holdout": round(r2_score(y[test], pred), 2),
    "r2_baseline": round(r2_score(y[test], base.predict(Xg.loc[test, ["home_prev_avg"]])), 2),
    "mae_fans": int(round(mean_absolute_error(np.exp(y[test]), np.exp(pred)), -1)),
    "importance": [{"feature": LABELS[f], "share": round(float(v), 3)} for f, v in imp.sort_values(ascending=False).items()],
    "school_season_share": round(float(ts_share), 2),
    "effects": [{"feature": LABELS[f], "effect": round(float(np.exp(b[f]) - 1), 3),
                 "lo": round(float(np.exp(boot[f].quantile(0.05)) - 1), 3),
                 "hi": round(float(np.exp(boot[f].quantile(0.95)) - 1), 3)} for f in EF],
}
# ---------- 3. the same within-school comparison, before vs after COVID ----------
# Only factors that exist in both eras (AP ranks start in 2023-24, so ranked opponent is left out here).
era_games = con.sql("""
    select g.season, th.short_name home, g.away_display_name opp, ta.conf opp_conf, g.attendance,
           g.conference_competition conf_game, dayofweek(g.game_date::date) in (0, 6) weekend,
           coalesce(sa.best_nr <= 25, false) opp_star, coalesce(sth.state = sta.state, false) same_state
    from g join t th on g.home_id = th.tid
    left join t ta on g.away_id = ta.tid
    left join star sa on sa.tid = g.away_id and sa.season = g.season
    left join st sth on sth.tid = g.home_id
    left join st sta on sta.tid = g.away_id
    where th.conf = 'Big Ten' and g.season_type = 2 and not g.neutral_site and g.season between 2017 and 2026
      and g.season <> 2021 and g.attendance > 0 and g.attendance < 25000
""").df()
era_games["rival"] = era_games.same_state & era_games.opp_conf.isin(power) & (era_games.opp != "Fresno State Bulldogs")
ERA_F = ["rival", "weekend", "conf_game", "opp_star"]


def within_era(d):
    z = d[ERA_F + ["y"]].astype(float)
    z = z - z.groupby(d.ts).transform("mean")
    b, *_ = np.linalg.lstsq(z[ERA_F].values, z.y.values, rcond=None)
    return pd.Series(b, ERA_F)


eras = {}
for era, mask in [("before", era_games.season < 2021), ("since", era_games.season > 2021)]:
    e = era_games[mask].assign(y=lambda x: np.log(x.attendance))
    e["ts"] = e.home + e.season.astype(str)
    be = within_era(e)
    keys = e.ts.unique()
    bb = pd.DataFrame([
        within_era(pd.concat([e[e.ts == k].assign(ts=f"{k}_{j}") for j, k in enumerate(rng.choice(keys, len(keys)))]))
        for _ in range(300)])
    eras[era] = {"games": int(len(e)),
                 "effects": [{"feature": LABELS[f], "effect": round(float(np.exp(be[f]) - 1), 3),
                              "lo": round(float(np.exp(bb[f].quantile(0.05)) - 1), 3),
                              "hi": round(float(np.exp(bb[f].quantile(0.95)) - 1), 3)} for f in ERA_F]}
drivers["eras"] = eras

(out_dir / "groups.json").write_text(json.dumps(groups, indent=2))
(out_dir / "drivers.json").write_text(json.dumps(drivers, indent=2))
print(json.dumps(groups["silhouette"]), {s["team"]: s["group"] for s in groups["schools"]})
print(json.dumps({k: v for k, v in drivers.items() if k != "importance"}, indent=1))
print(drivers["importance"])
