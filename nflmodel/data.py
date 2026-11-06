"""Download nflverse schedules and play-by-play, aggregate to one row per team per game."""
import nflreadpy as nfl
import polars as pl
from .paths import RAW

PBP_COLS = ["game_id", "season", "posteam", "defteam", "epa", "success", "pass", "rush"]


def _team_games(season):
    p = nfl.load_pbp([season]).select(PBP_COLS)
    p = p.filter(pl.col("posteam").is_not_null() & pl.col("epa").is_not_null()
                 & ((pl.col("pass") == 1) | (pl.col("rush") == 1)))
    return p.group_by(["game_id", "season", "posteam", "defteam"]).agg(
        pl.len().alias("plays"),
        pl.col("epa").mean().alias("epa"),
        pl.col("success").mean().alias("sr"),
        pl.col("epa").filter(pl.col("pass") == 1).mean().alias("pass_epa"),
        pl.col("epa").filter(pl.col("rush") == 1).mean().alias("rush_epa"),
    )


def download(first_season=2005, last_season=2026):
    sched = nfl.load_schedules().filter(pl.col("season") >= first_season)
    sched.write_parquet(RAW / "schedules.parquet")
    parts = []
    for y in range(first_season, last_season + 1):
        g = _team_games(y)
        parts.append(g)
        print(f"  {y}: {g.height} team-games", flush=True)
    pl.concat(parts).write_parquet(RAW / "team_games.parquet")


def refresh_current_season():
    """Re-download the schedule (new scores, lines, listed QBs) and only the latest season's
    play-by-play. Much faster than download(); run it weekly."""
    sched = nfl.load_schedules()
    first = pl.read_parquet(RAW / "schedules.parquet")["season"].min()
    sched = sched.filter(pl.col("season") >= first)
    sched.write_parquet(RAW / "schedules.parquet")
    season = int(sched["season"].max())
    old = pl.read_parquet(RAW / "team_games.parquet").filter(pl.col("season") != season)
    new = _team_games(season)
    pl.concat([old, new.select(old.columns)]).write_parquet(RAW / "team_games.parquet")
    print(f"  refreshed {season}: {new.height} team-games", flush=True)
    return season
