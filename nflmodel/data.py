"""Download nflverse data and reduce it to small tables:

raw/schedules.parquet   one row per game (scores, lines, listed starting QBs, weather, ...)
raw/team_games.parquet  one row per team per game: EPA / success rate on offense
raw/qb_games.parquet    one row per passer per game: dropbacks and total QB EPA
raw/injuries.parquet    weekly injury reports (2009+): player, position, game status
raw/starters.parquet    starters from weekly depth charts: (season, week, team, gsis_id)
"""
import nflreadpy as nfl
import polars as pl
from .paths import RAW

PBP_COLS = ["game_id", "season", "posteam", "defteam", "epa", "success", "pass", "rush",
            "qb_dropback", "qb_epa", "passer_id"]
NEW_DEPTH_FORMAT = 2025  # nflverse switched to daily ESPN depth-chart snapshots in 2025


def _retry(fn, *args, tries=4):
    """nflverse downloads occasionally fail on a flaky connection; retry with a short backoff."""
    import time
    for i in range(tries):
        try:
            return fn(*args)
        except (ConnectionError, OSError) as e:
            if i == tries - 1:
                raise
            print(f"  download failed ({e.__class__.__name__}), retrying...", flush=True)
            time.sleep(3 * (i + 1))


def _pbp_tables(season):
    p = _retry(nfl.load_pbp, [season]).select(PBP_COLS)
    p = p.filter(pl.col("posteam").is_not_null() & pl.col("epa").is_not_null()
                 & ((pl.col("pass") == 1) | (pl.col("rush") == 1)))
    team = p.group_by(["game_id", "season", "posteam", "defteam"]).agg(
        pl.len().alias("plays"),
        pl.col("epa").mean().alias("epa"),
        pl.col("success").mean().alias("sr"),
        pl.col("epa").filter(pl.col("pass") == 1).mean().alias("pass_epa"),
        pl.col("epa").filter(pl.col("rush") == 1).mean().alias("rush_epa"),
    )
    qb = (p.filter((pl.col("qb_dropback") == 1) & pl.col("passer_id").is_not_null())
           .group_by(["game_id", "season", "posteam", "passer_id"])
           .agg(pl.len().alias("dropbacks"), pl.col("qb_epa").sum().alias("epa_sum")))
    return team, qb


def _starters(season, sched):
    """Starters (depth rank 1, offense + defense) that were known before each game week."""
    d = _retry(nfl.load_depth_charts, [season])
    if season < NEW_DEPTH_FORMAT:
        d = d.filter((pl.col("depth_team") == "1") & pl.col("formation").is_in(["Offense", "Defense"])
                     & pl.col("gsis_id").is_not_null())
        return (d.select(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32),
                         pl.col("club_code").alias("team"), "gsis_id").unique())
    # new format: daily snapshots; use the last snapshot strictly before each team's game date
    d = (d.filter((pl.col("pos_rank") == 1) & (pl.col("pos_grp") != "Special Teams") & pl.col("gsis_id").is_not_null())
          .with_columns(pl.col("dt").str.slice(0, 10).str.to_date().alias("date"))
          .select("team", "date", "gsis_id").unique())
    games = (sched.filter(pl.col("season") == season)
             .select("season", "week", pl.col("gameday").str.to_date().alias("gameday"), "home_team", "away_team"))
    games = pl.concat([games.select("season", "week", "gameday", pl.col("home_team").alias("team")),
                       games.select("season", "week", "gameday", pl.col("away_team").alias("team"))])
    snaps = d.select("team", "date").unique().sort("date")
    picked = (games.sort("gameday")
              .join_asof(snaps.rename({"date": "snap_date"}), left_on="gameday", right_on="snap_date",
                         by="team", strategy="backward", allow_exact_matches=False)
              .filter(pl.col("snap_date").is_not_null()))
    out = picked.join(d.rename({"date": "snap_date"}), on=["team", "snap_date"])
    return out.select(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "team", "gsis_id").unique()


def _injuries(seasons):
    inj = _retry(nfl.load_injuries, seasons)
    return inj.select(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "game_type", "team",
                      "gsis_id", "position", "report_status").filter(pl.col("team").is_not_null())


def download(first_season=2005, last_season=2026):
    sched = _retry(nfl.load_schedules).filter(pl.col("season") >= first_season)
    sched.write_parquet(RAW / "schedules.parquet")
    teams, qbs, starters = [], [], []
    for y in range(first_season, last_season + 1):
        t, q = _pbp_tables(y)
        teams.append(t)
        qbs.append(q)
        starters.append(_starters(y, sched))
        print(f"  {y}: {t.height} team-games, {q.height} QB-games, {starters[-1].height} starter rows", flush=True)
    pl.concat(teams).write_parquet(RAW / "team_games.parquet")
    pl.concat(qbs).write_parquet(RAW / "qb_games.parquet")
    pl.concat(starters).write_parquet(RAW / "starters.parquet")
    _injuries(list(range(max(first_season, 2009), last_season + 1))).write_parquet(RAW / "injuries.parquet")


def refresh_current_season():
    """Re-download the schedule plus only the latest season's play-by-play, depth charts and
    injury reports. Much faster than download(); run it weekly."""
    sched = _retry(nfl.load_schedules)
    first = pl.read_parquet(RAW / "schedules.parquet")["season"].min()
    sched = sched.filter(pl.col("season") >= first)
    sched.write_parquet(RAW / "schedules.parquet")
    season = int(sched["season"].max())
    t, q = _pbp_tables(season)
    for name, new in (("team_games", t), ("qb_games", q), ("starters", _starters(season, sched)),
                      ("injuries", _injuries([season]))):
        old = pl.read_parquet(RAW / f"{name}.parquet").filter(pl.col("season") != season)
        pl.concat([old, new.select(old.columns).cast(old.schema)]).write_parquet(RAW / f"{name}.parquet")
    print(f"  refreshed {season}: {t.height} team-games", flush=True)
    return season
