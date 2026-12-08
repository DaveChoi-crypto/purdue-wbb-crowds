"""Build the small data files the app reads.

Run once, pointing at the folder that holds games.parquet, teams.parquet and team_box.parquet:
    python build_data.py /path/to/data/folder
Output:
    data/big_ten_attendance_by_season.csv  one row per school and season
    data/notes.json                        numbers used in the map notes
"""
import json
import sys
from pathlib import Path

import duckdb

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
out_dir = Path(__file__).parent / "data"
G, T, B = (f"'{src / n}'" for n in ("games.parquet", "teams.parquet", "team_box.parquet"))

# Regular-season (season_type = 2), non-neutral home games with reported attendance.
# Schools are grouped by their 2025-26 conference, so schools that joined later
# (UCLA, USC, Oregon, Washington) still show their earlier seasons.
# No Big Ten home arena seats more than about 19,000, so anything above 25,000 is a
# data entry error (one game: MSU vs Michigan, 2019-02-24, listed as 111,368).
HOME = f"""
    from {G} g join {T} t on g.home_id = t.team_id
    where t.conference_short_name = 'Big Ten' and not g.neutral_site and g.season_type = 2
      and g.season between 2017 and 2026
"""

df = duckdb.sql(f"""
    with base as (select t.short_name as team, g.season, g.attendance, g.venue_full_name, g.venue_capacity {HOME}),
    -- arena capacity: the largest listed capacity at each school's main home venue
    venue as (
        select team, venue_full_name as arena, max(venue_capacity) as capacity, count(*) as n
        from base group by team, venue_full_name
        qualify row_number() over (partition by team order by n desc) = 1),
    att as (
        select team, season,
               round(avg(attendance)) as avg_attendance,
               round(median(attendance)) as median_attendance,
               count(*) as home_games,
               max(attendance) as max_attendance
        from base where attendance > 0 and attendance < 25000 group by all),
    cov as (
        select team, season, avg((attendance > 0)::int) as coverage from base group by all),
    rec as (
        select t.short_name as team, b.season,
               sum(b.team_winner::int) as wins, sum((not b.team_winner)::int) as losses
        from {B} b join {T} t on b.team_id = t.team_id
        where t.conference_short_name = 'Big Ten' and b.season between 2017 and 2026
        group by all)
    select att.*, venue.arena, venue.capacity,
           round(att.avg_attendance / venue.capacity, 3) as fill_rate,
           round(cov.coverage, 3) as coverage,
           rec.wins, rec.losses, round(rec.wins / (rec.wins + rec.losses), 3) as win_pct
    from att
    join venue using (team)
    join cov using (team, season)
    left join rec using (team, season)
    order by team, season
""").df()
df.to_csv(out_dir / "big_ten_attendance_by_season.csv", index=False)
print(f"wrote {len(df)} rows")

# Iowa on the road in 2023-24: Iowa's regular-season away games vs. what the same hosts
# drew in their other home games that season.
road = duckdb.sql(f"""
    with iw as (select home_id, attendance from {G}
                where away_display_name = 'Iowa Hawkeyes' and not neutral_site and season_type = 2
                  and attendance > 0 and season = 2024),
         h as (select home_id, avg(attendance) a from {G}
               where season = 2024 and not neutral_site and season_type = 2 and attendance > 0
                 and away_display_name <> 'Iowa Hawkeyes' group by 1)
    select count(*) n, avg(iw.attendance) iowa_away, avg(h.a) hosts_other
    from iw join h using (home_id)
""").fetchall()[0]
sellouts = duckdb.sql(f"""
    select season, count(*) filter (where attendance >= 14998) sold_out, count(*) games
    {HOME} and t.short_name = 'Iowa' and g.attendance > 0
      and g.season >= 2024 group by 1 order by 1
""").fetchall()
# Purdue home-game patterns (regular season, attendance listed), before vs after COVID.
PH = f"""from {G} where home_display_name = 'Purdue Boilermakers' and season_type = 2
         and not neutral_site and attendance > 0 and attendance < 25000"""
week = duckdb.sql(f"""
    select case when season < 2021 then 'before' else 'since' end era,
           case when dayname(game_date) in ('Saturday', 'Sunday') then 'weekend' else 'weekday' end day_type,
           count(*) n, median(attendance) med
    {PH} and season between 2017 and 2026 and season <> 2021 group by all
""").fetchall()
rival = duckdb.sql(f"""
    select avg(attendance) filter (where away_display_name = 'Indiana Hoosiers'),
           count(*) filter (where away_display_name = 'Indiana Hoosiers'),
           median(attendance) filter (where away_display_name <> 'Indiana Hoosiers')
    {PH} and season >= 2022
""").fetchall()[0]
top = duckdb.sql(f"""
    select count(*) from (
        select season, arg_max(away_display_name, attendance) top_opp {PH} and season >= 2022 group by 1)
    where top_opp = 'Indiana Hoosiers'
""").fetchall()[0][0]

# Where the Indiana games rank among all Purdue home crowds since 2021-22 (1 = biggest).
iu_ranks = [r[0] for r in duckdb.sql(f"""
    select rk from (select away_display_name opp, rank() over (order by attendance desc) rk
                    {PH} and season >= 2022) where opp = 'Indiana Hoosiers' order by rk
""").fetchall()]

notes = {
    "purdue_weekday_weekend": [{"era": e, "day": d, "games": n, "median": round(m)} for e, d, n, m in week],
    "purdue_indiana": {"indiana_avg": round(rival[0]), "indiana_games": rival[1],
                       "other_median": round(rival[2]), "seasons_biggest": top, "seasons": 5,
                       "ranks_among_home_games": iu_ranks},
    "iowa_road_2024": {"games": road[0], "iowa_away": round(road[1]), "hosts_other": round(road[2])},
    "iowa_sellouts": [{"season": s, "sold_out": so, "games": n} for s, so, n in sellouts],
}
(out_dir / "notes.json").write_text(json.dumps(notes, indent=2))
print(json.dumps(notes))
